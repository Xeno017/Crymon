import pandas as pd
import pytest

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



def test_conflicting_latest_evidence_cannot_authorize_trading_in_either_order():
    decision = pd.Timestamp("2024-06-01T01:00:00Z")
    bars = pd.DataFrame([
        {"symbol": symbol, "timestamp": decision - pd.Timedelta(hours=1),
         "close": 100, "quote_volume": 1000}
        for symbol in ("A", "B")
    ])
    evidence = pd.DataFrame([
        {"symbol": "A", "observed_at": "2024-06-01T01:00:00Z", "status": "TRADING"},
        {"symbol": "A", "observed_at": "2024-06-01T09:00:00+08:00", "status": "BREAK"},
        {"symbol": "B", "observed_at": "2024-06-01T00:00:00Z", "status": "BREAK"},
        {"symbol": "B", "observed_at": "2024-06-01T00:30:00Z", "status": "TRADING"},
        {"symbol": "B", "observed_at": "2024-06-01T00:30:00Z", "status": "TRADING"},
        {"symbol": "B", "observed_at": "2024-06-01T01:00:01Z", "status": "BREAK"},
    ])
    for rows in (evidence, evidence.iloc[::-1]):
        result = daily_universe(bars, decision, ["A", "B"], rows, lookback_hours=1)
        assert result.reason.tolist() == ["trading_status_conflicting", "eligible"]
        assert result.eligible.tolist() == [False, True]


@pytest.mark.parametrize("observed_at", ["2024-06-01T00:00:00", None])
def test_status_observation_requires_explicit_timezone(observed_at):
    bars = pd.DataFrame(columns=["symbol", "timestamp", "close", "quote_volume"])
    evidence = pd.DataFrame([{"symbol": "A", "observed_at": observed_at, "status": "TRADING"}])
    with pytest.raises(ValueError, match="explicit timezones"):
        daily_universe(bars, "2024-06-01T01:00:00Z", ["A"], evidence)


def test_empty_universe_returns_table_with_eligibility_fields():
    bars = pd.DataFrame(columns=["symbol", "timestamp", "close", "quote_volume"])
    evidence = pd.DataFrame(columns=["symbol", "observed_at", "status"])
    result = daily_universe(bars, "2024-06-01T01:00:00Z", [], evidence)
    assert result.empty
    assert result.eligible.sum() == result.data_candidate.sum() == 0
