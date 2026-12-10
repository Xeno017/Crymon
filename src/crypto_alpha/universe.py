"""Causal universe evidence. Archived activity alone never proves tradability."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _latest_status_evidence(status_evidence, decision):
    required = {"symbol", "observed_at", "status"}
    if not required.issubset(status_evidence.columns):
        raise ValueError("Missing status evidence fields")
    observed = status_evidence.loc[:, ["symbol", "observed_at", "status"]].copy()
    timestamps = observed.observed_at.map(pd.Timestamp)
    if any(pd.isna(t) or t.tzinfo is None for t in timestamps):
        raise ValueError("Status observations must have explicit timezones")
    observed["observed_at"] = pd.to_datetime(timestamps, utc=True)
    observed = observed.loc[observed.observed_at <= decision].copy()
    latest = observed.groupby("symbol").observed_at.transform("max")
    observed = observed.loc[observed.observed_at.eq(latest)].copy()
    conflicts = observed.groupby("symbol").status.transform("nunique", dropna=False).gt(1)
    observed["status"] = observed.status.astype(object)
    observed.loc[conflicts, "status"] = "CONFLICTING"
    return observed.drop_duplicates("symbol").set_index("symbol").to_dict("index")


def daily_universe(bars, decision_time, symbols, status_evidence=None,
                   lookback_hours=168, top=40, max_status_age_hours=24):
    """Return one row per instrument using only completed pre-decision bars.

    bars: symbol, timestamp (hour open UTC), close, quote_volume. A bar is
    observable one hour after its timestamp. status_evidence: symbol,
    observed_at, status; only a contemporaneous TRADING record can authorize
    trading. Its observation time must have an explicit timezone. Conflicting
    records at the latest observation time cannot authorize trading.
    Historical archive existence is merely a data candidate.
    """
    decision = pd.Timestamp(decision_time)
    if decision.tzinfo is None or lookback_hours < 1 or top < 1 or max_status_age_hours <= 0:
        raise ValueError("UTC-aware decision and positive window/top required")
    decision = decision.tz_convert("UTC")
    grid = pd.date_range(end=decision - pd.Timedelta(hours=1),
                         periods=lookback_hours, freq="h")
    required = {"symbol", "timestamp", "close", "quote_volume"}
    if not required.issubset(bars.columns):
        raise ValueError("Missing bar fields")
    history = bars.copy()
    history["timestamp"] = pd.to_datetime(history.timestamp, utc=True)
    history = history.loc[history.timestamp.isin(grid)]
    if history.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate historical bars")
    evidence = (
        _latest_status_evidence(status_evidence, decision) if status_evidence is not None else {}
    )
    rows = []
    for symbol in sorted(set(symbols)):
        sample = history.loc[history.symbol == symbol].set_index("timestamp").reindex(grid)
        complete = bool(len(sample) == lookback_hours and
                        np.isfinite(sample[["close", "quote_volume"]].to_numpy(dtype=float)).all() and
                        (sample.close > 0).all() and (sample.quote_volume > 0).all())
        avg_quote = float(sample.quote_volume.mean()) if complete else np.nan
        record = evidence.get(symbol)
        status = record["status"] if record else "UNVERIFIED"
        observed_at = record["observed_at"] if record else pd.NaT
        rows.append({"symbol": symbol, "decision_time": decision,
                     "window_complete": complete, "mean_hourly_quote_volume": avg_quote,
                     "status": status, "status_observed_at": observed_at})
    result = pd.DataFrame(rows, columns=[
        "symbol", "decision_time", "window_complete", "mean_hourly_quote_volume",
        "status", "status_observed_at",
    ]).astype({"window_complete": bool, "mean_hourly_quote_volume": float})
    result["data_candidate"] = result.window_complete
    status_age = ((decision - pd.to_datetime(result.status_observed_at, utc=True)) /
                  pd.Timedelta(hours=1))
    result["status_age_hours"] = status_age
    result["status_verified_trading"] = (result.status.eq("TRADING") &
                                          status_age.between(0, max_status_age_hours))
    pool = result.loc[result.data_candidate & result.status_verified_trading].sort_values(
        ["mean_hourly_quote_volume", "symbol"], ascending=[False, True])
    result["eligible"] = result.symbol.isin(pool.head(top).symbol)
    result["reason"] = np.select(
        [~result.window_complete, result.status.eq("TRADING") &
         ~status_age.between(0, max_status_age_hours),
         result.status.eq("CONFLICTING"), ~result.status_verified_trading, ~result.eligible],
        ["incomplete_or_inactive_history", "trading_status_stale",
         "trading_status_conflicting", "trading_status_unverified", "below_liquidity_rank"],
        default="eligible")
    return result
