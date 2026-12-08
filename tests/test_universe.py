import pandas as pd

from crypto_alpha.universe import daily_universe


def test_universe_requires_past_complete_bars_and_fresh_trading_evidence():
    decision = pd.Timestamp("2024-06-01T01:00:00Z")
    grid = pd.date_range(end=decision - pd.Timedelta(hours=1), periods=3, freq="h")
    bars = pd.DataFrame([{"symbol": symbol, "timestamp": t, "close": 100,
                          "quote_volume": volume}
                         for symbol, volume in [("A", 1000), ("B", 2000), ("C", 3000)]
                         for t in grid])
    bars = bars.loc[~((bars.symbol == "C") & (bars.timestamp == grid[0]))]
    evidence = pd.DataFrame([
        {"symbol": "A", "observed_at": decision - pd.Timedelta(hours=2), "status": "TRADING"},
        {"symbol": "B", "observed_at": decision - pd.Timedelta(days=2), "status": "TRADING"},
        {"symbol": "C", "observed_at": decision - pd.Timedelta(hours=1), "status": "TRADING"},
        {"symbol": "A", "observed_at": decision + pd.Timedelta(hours=1), "status": "BREAK"},
    ])
    result = daily_universe(bars, decision, ["A", "B", "C"], evidence,
                            lookback_hours=3, top=2).set_index("symbol")
    assert result.loc["A", "eligible"]
    assert result.loc["B", "reason"] == "trading_status_stale"
    assert result.loc["C", "reason"] == "incomplete_or_inactive_history"
    assert result.data_candidate.sum() == 2
    no_status = daily_universe(bars, decision, ["A", "B", "C"], lookback_hours=3)
    assert not no_status.eligible.any()
