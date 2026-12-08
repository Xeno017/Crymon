"""Causal universe evidence. Archived activity alone never proves tradability."""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_universe(bars, decision_time, symbols, status_evidence=None,
                   lookback_hours=168, top=40, max_status_age_hours=24):
    """Return one row per instrument using only completed pre-decision bars.

    bars: symbol, timestamp (hour open UTC), close, quote_volume. A bar is
    observable one hour after its timestamp. status_evidence: symbol,
    observed_at, status; only a contemporaneous TRADING record can authorize
    trading. Historical archive existence is merely a data candidate.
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
    evidence = {}
    if status_evidence is not None:
        if not {"symbol", "observed_at", "status"}.issubset(status_evidence.columns):
            raise ValueError("Missing status evidence fields")
        observed = status_evidence.copy()
        observed["observed_at"] = pd.to_datetime(observed.observed_at, utc=True)
        observed = observed.loc[observed.observed_at <= decision].sort_values("observed_at")
        evidence = observed.drop_duplicates("symbol", keep="last").set_index("symbol").to_dict("index")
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
    result = pd.DataFrame(rows)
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
         ~result.status_verified_trading, ~result.eligible],
        ["incomplete_or_inactive_history", "trading_status_stale",
         "trading_status_unverified", "below_liquidity_rank"],
        default="eligible")
    return result
