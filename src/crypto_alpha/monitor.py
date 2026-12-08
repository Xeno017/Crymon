"""Receipt-time gated funding signal calculation for prospective paper monitoring."""
from __future__ import annotations

import numpy as np
import pandas as pd


def funding_signal_snapshot(events, bars, decision_time, symbols, min_assets=10):
    """Return a signal/weight snapshot or an explicit abstention.

    events: symbol,event_time,received_time,rate,interval_hours.
    bars: symbol,open_time,received_time,quote_volume,close.
    A bar's hour must be complete by the decision instant. Each of the168
    completed hours needs a known rate no more than12h after an actual event
    and a strictly positive observed quote volume. No future receipt is used.
    """
    now = pd.Timestamp(decision_time)
    if now.tzinfo is None or now.utcoffset() != pd.Timedelta(0):
        raise ValueError("Decision timestamp must be timezone-aware UTC")
    required_events = {"symbol", "event_time", "received_time", "rate", "interval_hours"}
    required_bars = {"symbol", "open_time", "received_time", "quote_volume", "close"}
    if not required_events.issubset(events) or not required_bars.issubset(bars):
        raise ValueError("Incomplete source schema")
    ev, kb = events.copy(), bars.copy()
    for frame, fields in [(ev, ("event_time", "received_time")),
                          (kb, ("open_time", "received_time"))]:
        for field in fields:
            frame[field] = pd.to_datetime(frame[field], utc=True, errors="raise")
    if ev.duplicated(["symbol", "event_time"]).any() or kb.duplicated(["symbol", "open_time"]).any():
        raise ValueError("Conflicting or duplicate source timestamps")
    if ((ev.interval_hours <= 0) | ~np.isfinite(ev.rate) | ~np.isfinite(ev.interval_hours)).any():
        raise ValueError("Invalid funding record")
    if ((kb.quote_volume < 0) | (kb.close <= 0) |
            ~np.isfinite(kb.quote_volume) | ~np.isfinite(kb.close)).any():
        raise ValueError("Invalid hourly bar")
    ev = ev.loc[(ev.event_time <= now) & (ev.received_time <= now) &
                (ev.received_time >= ev.event_time)]
    kb = kb.loc[(kb.open_time + pd.Timedelta(hours=1) <= now) &
                (kb.received_time <= now) &
                (kb.received_time >= kb.open_time + pd.Timedelta(hours=1))]
    hours = pd.date_range(end=now.floor("h") - pd.Timedelta(hours=1),
                          periods=168, freq="h", tz="UTC")
    signal, liquid = {}, {}
    for symbol in symbols:
        series = kb.loc[kb.symbol == symbol].set_index("open_time").reindex(hours)
        if len(series) != 168 or series.quote_volume.isna().any() or (series.quote_volume <= 0).any():
            continue
        source = ev.loc[ev.symbol == symbol].sort_values("event_time")
        if source.empty:
            continue
        normalized = pd.Series(source.rate.to_numpy() / source.interval_hours.to_numpy(),
                               index=pd.DatetimeIndex(source.event_time))
        # A bar indexed t closes at t+1h; rates available by the actual close.
        lookup = hours + pd.Timedelta(hours=1)
        used = normalized.reindex(lookup, method="ffill", tolerance=pd.Timedelta(hours=12))
        if used.isna().any():
            continue
        signal[symbol] = -float(used.mean())
        liquid[symbol] = float(series.quote_volume.mean())
    pool = sorted(liquid, key=lambda s: (-liquid[s], s))[:40]
    if len(pool) < min_assets:
        return {"decision_time": now.isoformat(), "status": "abstain",
                "reason": "insufficient_complete_receipt_time_coverage", "observed_assets": len(pool),
                "scores": {}, "target_weights": {}}
    scores = pd.Series({s: signal[s] for s in pool})
    ranks = scores.rank(pct=True)
    centered = ranks - ranks.mean()
    gross = centered.abs().sum()
    if gross <= 0:
        return {"decision_time": now.isoformat(), "status": "abstain",
                "reason": "no_cross_sectional_signal", "observed_assets": len(pool),
                "scores": scores.to_dict(), "target_weights": {}}
    weights = centered / gross
    return {"decision_time": now.isoformat(), "status": "signal", "reason": "",
            "observed_assets": len(pool), "scores": scores.to_dict(),
            "target_weights": weights.to_dict()}
