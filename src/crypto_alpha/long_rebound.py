"""Single-symbol long-only reversal-path diagnostics. No trading orders."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from crypto_alpha.single_coin_shock import MINUTE, _prepare, _Prepared, _replay_prepared

HOLD = 30
FEES = (10, 30)


def _path(window: pd.DataFrame, entry: pd.Timestamp, event: dict, shock: pd.DataFrame) -> dict:
    trade = window.loc[entry:entry + (HOLD - 1) * MINUTE]
    px0 = float(trade.open.iloc[0])
    px1 = float(window.open.iloc[-1])
    closes = trade.close
    hits = closes[closes / px0 - 1 >= 0.001]
    first = hits.index[0] if not hits.empty else None
    shock_low, shock_close = float(shock.low.min()), float(shock.close.iloc[-1])
    price_ratio = px1 / px0
    signed = 10_000 * (price_ratio - 1)
    low = min(float(trade.low.min()), px1, px0)
    high = max(float(trade.high.max()), px1, px0)
    after_hit = trade.loc[trade.index > first] if first is not None else None
    band = event["range_low"]
    recovered = closes[closes.ge(band)]
    return {
        "entry_open_proxy": px0, "exit_open_proxy": px1,
        "price_bps": signed,
        "net_proxy_by_one_way_bps": {str(f): signed - f * (1 + price_ratio) for f in FEES},
        "mfe_bps": 10_000 * (high / px0 - 1),
        "mae_bps_signed": 10_000 * (low / px0 - 1),
        "first_10bp_close_minutes": None if first is None else int((first - entry) / MINUTE + 1),
        "first_prior_range_close_minutes": (None if recovered.empty else
                                          int((recovered.index[0] - entry) / MINUTE + 1)),
        "close_minutes_above_entry": int(closes.gt(px0).sum()),
        "shock_to_range_recovery_ratio_best_close": (float(closes.max()) - shock_close)
        / (band - shock_close),
        "post_entry_low_below_shock_low": bool(low < shock_low),
        "downside_beyond_shock_low_bps_signed": min(0.0, 10_000 * (low / shock_low - 1)),
        "retest_shock_low_after_10bp_close": (
            None if after_hit is None or after_hit.empty else bool(after_hit.low.le(shock_low).any())
        ),
    }


def long_rebound_study(minutes: pd.DataFrame, as_of: str | pd.Timestamp) -> dict:
    """Keep all formed downsides; never retrospectively substitute missing executions."""
    return _long_rebound_prepared(_prepare(minutes, as_of))


def _long_rebound_prepared(data: _Prepared) -> dict:
    replay = _replay_prepared(data)
    output = []
    for event in replay["events"]:
        if event["direction"] != "down":
            continue
        start = pd.Timestamp(event["shock_started_at"])
        entry, exit_ = start + 6 * MINUTE, start + (6 + HOLD) * MINUTE
        decision = pd.Timestamp(event["detected_at"])
        if decision >= entry:
            raise RuntimeError("Long observation is not knowable before entry")
        arm = "long_calm_break" if event["arm"] == "calm" else "long_non_calm_control"
        row = {
            **event, "research_arm": arm, "scheduled_entry_at": entry.isoformat(),
            "scheduled_exit_at": exit_.isoformat(), "status": "awaiting_entry_clock",
            "price_path": None, "outcome_receipt_at": None,
        }
        output.append(row)
        if data.as_of < entry + MINUTE:
            continue
        window = data.candle.reindex(pd.date_range(entry - MINUTE, exit_, freq="min"))
        if window.loc[[entry - MINUTE, entry], "open"].isna().any():
            row["status"] = "entry_proxy_unavailable"
        elif data.as_of < exit_ + MINUTE:
            row["status"] = "awaiting_exit_clock"
        elif pd.isna(window.open.at[exit_]):
            row["status"] = "exit_proxy_unavailable"
        elif window.open.isna().any():
            row["status"] = "price_path_incomplete"
        else:
            shock = data.candle.loc[data.candle.index.isin(pd.date_range(
                start, periods=5, freq="min",
            ))].sort_index()
            if len(shock) != 5 or shock.open.isna().any():
                raise RuntimeError("Formed event lacked its own source bars")
            final_receipt = pd.to_datetime(int(window.receipt_ms.max()), unit="ms", utc=True)
            row["price_path"] = _path(window, entry, event, shock)
            row["status"] = "observed_price_proxy"
            row["outcome_receipt_at"] = final_receipt.isoformat()
    summary = Counter((x["research_arm"], x["status"]) for x in output)
    return {
        **replay, "study": "single_coin_long_rebound_path_v1", "holding_minutes": HOLD,
        "one_way_cost_assumptions_bps": list(FEES),
        "execution_claim": False, "when_no_event": "no_position_modeled",
        "events": output, "status_counts": [
            {"arm": a, "status": s, "count": n} for (a, s), n in sorted(summary.items())
        ],
    }
