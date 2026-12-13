"""Point-in-time, single-coin calm-to-shock detection, not an order signal."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ID = "calm_then_shock_v1"
REQUIRE = (
    "symbol", "timestamp", "available_at", "usable", "open", "high", "low", "close",
    "volume", "quote_volume", "trade_count",
)
MINUTE = pd.Timedelta(minutes=1)
FIVE = 5 * MINUTE


def _times(column: pd.Series) -> pd.DatetimeIndex:
    values = [pd.Timestamp(x) for x in column]
    if any(pd.isna(t) or t.tz is None for t in values):
        raise ValueError("Input timestamps must carry an explicit time zone")
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True))


@dataclass(frozen=True)
class _Prepared:
    symbol: str
    as_of: pd.Timestamp
    candle: pd.DataFrame
    unusable: int


def _prepare(minutes: pd.DataFrame, as_of: str | pd.Timestamp) -> _Prepared:
    as_of = pd.Timestamp(as_of)
    if pd.isna(as_of) or as_of.tz is None:
        raise ValueError("as-of needs an explicit time zone")
    as_of = as_of.tz_convert("UTC")
    missing = set(REQUIRE).difference(minutes.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if minutes.empty or minutes.symbol.isna().any() or minutes.symbol.nunique() != 1:
        raise ValueError("Replay requires data for exactly one nonempty symbol")
    symbol = minutes.symbol.iloc[0]
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Invalid input symbol")
    idx = _times(minutes.timestamp)
    seen = _times(minutes.available_at)
    if idx.has_duplicates or not (idx == idx.floor("min")).all():
        raise ValueError("Replay needs unique, exactly minute-aligned UTC opens")
    if (seen < idx + MINUTE).any() or not (seen == seen.floor("ms")).all():
        raise ValueError("Receipts must be millisecond-aligned and no earlier than the minute close")
    if not minutes.usable.map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("usable requires explicit true/false on every row")
    known = seen <= as_of
    p = minutes.loc[known, list(REQUIRE[4:])].apply(pd.to_numeric, errors="coerce")
    p.index = idx[known]
    seen = seen[known]
    usable = minutes.usable.to_numpy(dtype=bool)[known]
    good = (
        np.isfinite(p).all(axis=1) & p.gt(0).all(axis=1)
        & p.trade_count.eq(p.trade_count.round())
        & p.high.ge(p[["open", "close", "low"]].max(axis=1))
        & p.low.le(p[["open", "close"]].min(axis=1)) & usable
    )
    if not p.empty and p.index.max() - p.index.min() > pd.Timedelta(days=2000):
        raise ValueError("Replay range exceeds 2000 days; use bounded input slices")
    candle = p[["open", "high", "low", "close"]].where(good)
    candle["receipt_ms"] = pd.Series(seen.as_unit("ms").asi8, index=p.index).where(good)
    return _Prepared(symbol, as_of, candle, int((~good).sum()))


def replay(minutes: pd.DataFrame, as_of: str | pd.Timestamp) -> dict:
    """Replay when each completed UTC 5m shock could be seen using only known input."""
    return _replay_prepared(_prepare(minutes, as_of))


def _replay_prepared(prepared: _Prepared) -> dict:
    candle = prepared.candle
    symbol = prepared.symbol
    result = {
        "factor_id": ID, "scope": "single_coin", "status": "exploratory",
        "symbol": symbol, "as_of": prepared.as_of.isoformat(), "research_only": True,
        "minute_rows_as_of": len(candle), "unusable_minute_rows": prepared.unusable,
        "full_windows": 0, "late_windows": 0, "events": [],
        "window_coverage": dict.fromkeys(("expected", "incomplete", "complete_but_late", "ready"), 0),
        "decision_funnel": dict.fromkeys(("no_range_break", "unclassified_range",
                                         "cooldown", "formed_down", "formed_up"), 0),
    }
    if candle.empty:
        return result
    b = candle.resample("5min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "receipt_ms": "max"},
    )
    b = b.where(candle.close.resample("5min").count().eq(5), axis=0)
    known_ms = b.receipt_ms.rolling(25).max()
    end_ms = pd.Series((b.index + FIVE).as_unit("ms").asi8, index=b.index)
    on_time = known_ms.lt(end_ms + 60_000)
    result["full_windows"] = int(known_ms.notna().sum())
    result["late_windows"] = int((known_ms.notna() & ~on_time).sum())
    # Count only 125-minute opportunities entirely within the span delimited
    # by the first and last visible rows, excluding partial edges.
    in_span = ((b.index >= candle.index.min().ceil("5min") + 24 * FIVE)
               & (b.index + FIVE <= candle.index.max() + MINUTE))
    result["window_coverage"] = {
        "expected": int(in_span.sum()),
        "incomplete": int((in_span & known_ms.isna()).sum()),
        "complete_but_late": int((in_span & known_ms.notna() & ~on_time).sum()),
        "ready": int((in_span & on_time).sum()),
    }
    hi = b.high.shift().rolling(24).max()
    lo = b.low.shift().rolling(24).min()
    width = hi / lo - 1
    drift = (b.close.shift() / b.open.shift(24) - 1).abs()
    move = np.log(b.close / b.open)
    rms = move.shift().pow(2).rolling(24).mean().pow(.5)
    sign = np.sign(move)
    barrier = hi.where(sign.gt(0), lo)
    beyond = sign * np.log(b.close / barrier)
    pulse = on_time & move.abs().ge(.005) & b.open.between(lo, hi) & beyond.ge(.001)
    calm = pulse & width.le(.008) & drift.le(.0025) & move.abs().ge(4 * rms)
    control = pulse & (width.ge(.012) | drift.ge(.004))
    funnel = result["decision_funnel"]
    funnel["no_range_break"] = int((in_span & on_time & ~pulse).sum())
    funnel["unclassified_range"] = int((pulse & ~(calm | control)).sum())
    last: dict[str, pd.Timestamp] = {}
    for start in b.index[calm | control]:
        direction = "up" if sign.at[start] > 0 else "down"
        if direction in last and start - last[direction] < 70 * MINUTE:
            funnel["cooldown"] += 1
            continue
        last[direction] = start
        funnel[f"formed_{direction}"] += 1
        decision = pd.to_datetime(int(max(known_ms.at[start], end_ms.at[start])), unit="ms", utc=True)
        start_value = start.isoformat()
        result["events"].append({
            "event_id": f"{ID}:{symbol}:{start_value}",
            "shock_started_at": start_value, "detected_at": decision.isoformat(),
            "arm": "calm" if calm.at[start] else "non_calm_control",
            "direction": direction, "range_low": float(lo.at[start]),
            "range_high": float(hi.at[start]), "width_bps": float(width.at[start] * 1e4),
            "abs_drift_bps": float(drift.at[start] * 1e4),
            "shock_bps_signed": float(move.at[start] * 1e4),
            "break_bps": float(beyond.at[start] * 1e4),
        })
    return result
