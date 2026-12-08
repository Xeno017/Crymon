import pandas as pd

from crypto_alpha.monitor import funding_signal_snapshot


def inputs():
    now = pd.Timestamp("2026-12-05T00:00:00Z")
    hours = pd.date_range(end=now - pd.Timedelta(hours=1), periods=168, freq="h", tz="UTC")
    bars = pd.DataFrame([{"symbol": s, "open_time": t, "received_time": t + pd.Timedelta(hours=1),
                          "quote_volume": 100 + i, "close": 1.0}
                         for i, s in enumerate(["A", "B", "C"] ) for t in hours])
    events = pd.DataFrame([{"symbol": s, "event_time": now - pd.Timedelta(hours=168),
                            "received_time": now - pd.Timedelta(hours=168),
                            "rate": rate, "interval_hours": 168}
                           for s, rate in [("A", -0.02), ("B", 0.0), ("C", 0.02)]])
    return now, events, bars


def test_monitor_rejects_late_source_and_preserves_neutral_target():
    now, events, bars = inputs()
    # One event per168h cannot satisfy the12h staleness gate.
    result = funding_signal_snapshot(events, bars, now, ["A", "B", "C"], min_assets=3)
    assert result["status"] == "abstain"
    repeated = []
    for t in pd.date_range(end=now, periods=15, freq="12h", tz="UTC"):
        for row in events.to_dict("records"):
            repeated.append({**row, "event_time": t, "received_time": t})
    events = pd.DataFrame(repeated)
    result = funding_signal_snapshot(events, bars, now, ["A", "B", "C"], min_assets=3)
    assert result["status"] == "signal"
    assert abs(sum(result["target_weights"].values())) < 1e-12
    assert abs(sum(abs(v) for v in result["target_weights"].values()) - 1) < 1e-12
    events.loc[events.symbol == "A", "received_time"] = now + pd.Timedelta(seconds=1)
    assert funding_signal_snapshot(events, bars, now, ["A", "B", "C"], min_assets=3)["status"] == "abstain"


def test_monitor_abstains_when_completed_bar_arrives_late():
    now, events, bars = inputs()
    bars.loc[(bars.symbol == "A") & (bars.open_time == bars.open_time.max()), "received_time"] = now + pd.Timedelta(seconds=1)
    assert funding_signal_snapshot(events, bars, now, ["A", "B", "C"], min_assets=3)["status"] == "abstain"


def test_monitor_uses_last_completed_hour_during_delayed_capture():
    now, events, bars = inputs()
    repeated = []
    for t in pd.date_range(end=now, periods=15, freq="12h", tz="UTC"):
        for row in events.to_dict("records"):
            repeated.append({**row, "event_time": t, "received_time": t})
    capture = now + pd.Timedelta(minutes=12)
    result = funding_signal_snapshot(pd.DataFrame(repeated), bars, capture,
                                     ["A", "B", "C"], min_assets=3)
    assert result["status"] == "signal"
    assert result["decision_time"] == capture.isoformat()
