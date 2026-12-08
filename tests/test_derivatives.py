import numpy as np
import pandas as pd
import pytest

from crypto_alpha.derivatives import (
    find_funding_gaps,
    funding_cashflow_bounds,
    funding_cashflows,
    require_funding_complete,
    simulate_perpetual,
)
from research_hedged_carry import simulate_hedge


def test_positive_funding_is_paid_by_longs_and_received_by_shorts():
    t = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    signal = pd.DataFrame([[2, 1], [2, 1]], index=t, columns=["A", "B"])
    price = signal * 0
    funding = pd.DataFrame([[-0.01, 0.02], [-0.01, 0.02]], index=t, columns=signal.columns)
    result = simulate_perpetual(signal, price, funding, signal.notna(), alpha=1, cost_bps=0)
    np.testing.assert_allclose(result.funding, [-0.015, -0.015])
    np.testing.assert_allclose(result.net, result.price + result.funding - result.cost)


def test_terminal_cost_uses_exit_notional():
    t = pd.date_range("2024-01-01", periods=1, tz="UTC")
    signal = pd.DataFrame([[1, 2]], index=t)
    result = simulate_perpetual(signal, signal * 0, signal * 0, signal.notna(), alpha=1, cost_bps=10)
    assert np.isclose(result.cost.iloc[0], 0.002)


def test_funding_event_uses_half_open_holding_window():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(day, periods=50, freq="h")
    event_time = pd.DatetimeIndex([day + pd.Timedelta(minutes=30),
                                 day + pd.Timedelta(hours=8, milliseconds=8),
                                 day + pd.Timedelta(hours=25)])
    events = pd.DataFrame({"last_funding_rate": [0.1, 0.01, 0.02]}, index=event_time)
    marks = pd.Series(100.0, index=grid)
    entries = pd.Series([100.0, 100.0], index=[day, day + pd.Timedelta(days=1)])
    result = funding_cashflows(events, marks, entries, entries.index)
    np.testing.assert_allclose(result, [-0.01, -0.02])
    with pytest.raises(ValueError, match="Missing mark"):
        funding_cashflows(events, marks.iloc[10:], entries, entries.index)


def test_equal_base_hedge_cancels_common_dollar_move():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(day, periods=26, freq="h")
    spot = pd.DataFrame({"A": [100.0] * 25 + [110.0]}, index=grid)
    future = pd.DataFrame({"A": [102.0] * 25 + [112.0]}, index=grid)
    signal = pd.DataFrame({"A": [0.001]}, index=[day])
    funding = signal * 0
    result = simulate_hedge(spot, future, funding, signal, signal.notna(), day, day,
                            selection="all_positive", cost_bps=0)
    assert np.isclose(result.price.iloc[0], 0)
    assert np.isclose(result.net.iloc[0], 0)


def test_positive_funding_earns_cash_for_paired_short():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(day, periods=26, freq="h")
    spot = pd.DataFrame({"A": 100.0}, index=grid)
    signal = pd.DataFrame({"A": [0.001]}, index=[day])
    funding = pd.DataFrame({"A": [-0.01]}, index=[day])
    result = simulate_hedge(spot, spot, funding, signal, signal.notna(), day, day,
                            selection="all_positive", cost_bps=0)
    # First day opens 25% of target gross=1; short notional is 0.125.
    assert np.isclose(result.funding.iloc[0], 0.00125)


def test_funding_changes_nav_but_not_held_contract_units():
    t = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    signal = pd.DataFrame([[2, 1], [2, 1]], index=t, columns=["A", "B"])
    funding = pd.DataFrame([[-0.1, 0], [0, 0]], index=t, columns=signal.columns)
    _, positions = simulate_perpetual(signal, signal * 0, funding, signal.notna(),
                                     alpha=0.25, cost_bps=0, details=True)
    expected_second_long = 0.75 * (0.125 / (1 - 0.0125)) + 0.25 * 0.5
    observed = positions.loc[(positions.timestamp == t[1]) & (positions.symbol == "A"), "weight"].iloc[0]
    assert np.isclose(observed, expected_second_long)


def test_funding_mark_bounds_are_adverse_for_both_position_signs():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(day, periods=26, freq="h")
    event_time = pd.DatetimeIndex([day + pd.Timedelta(hours=8)])
    entry = pd.Series([100.0], index=[day])
    event = pd.DataFrame({"last_funding_rate": [0.01]}, index=event_time)
    lo, hi = funding_cashflow_bounds(event, pd.Series(90.0, index=grid),
                                    pd.Series(110.0, index=grid), entry, entry.index)
    assert np.isclose(lo.iloc[0], -0.011)
    assert np.isclose(hi.iloc[0], -0.009)
    signal = pd.DataFrame([[2, 1]], index=[day], columns=["A", "B"])
    low = pd.DataFrame([[-0.011, 0.009]], index=[day], columns=signal.columns)
    high = pd.DataFrame([[-0.009, 0.011]], index=[day], columns=signal.columns)
    result = simulate_perpetual(signal, signal * 0, signal * 0, signal.notna(),
                               alpha=1, cost_bps=0, funding_low=low, funding_high=high)
    assert np.isclose(result.funding.iloc[0], -0.011)


def test_execution_delay_moves_funding_window_with_the_entry():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    grid = pd.date_range(day, periods=26, freq="h")
    events = pd.DataFrame({"last_funding_rate": [0.01, 0.02]},
        index=pd.DatetimeIndex([day + pd.Timedelta(hours=1, minutes=30),
                               day + pd.Timedelta(hours=3)]))
    entry = pd.Series([100.0], index=[day])
    marks = pd.Series(100.0, index=grid)
    original = funding_cashflows(events, marks, entry, entry.index, entry_hour=1)
    delayed = funding_cashflows(events, marks, entry, entry.index, entry_hour=3)
    assert np.isclose(original.iloc[0], -0.03)
    assert np.isclose(delayed.iloc[0], -0.02)


def test_asset_cap_preserves_neutrality_after_price_drift():
    times = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    score = pd.DataFrame([[3, 2, 1]] * 4, index=times, columns=["A", "B", "C"])
    returns = pd.DataFrame([[1, 0, -0.1]] * 4, index=times, columns=score.columns)
    _, positions = simulate_perpetual(score, returns, returns * 0, score.notna(),
                                     cost_bps=0, asset_cap=0.05, details=True)
    assert positions.weight.abs().max() <= 0.05 + 1e-12
    assert positions.groupby("timestamp").weight.sum().abs().max() < 1e-12


def test_missing_four_hour_event_is_not_hidden_by_twelve_hour_freshness():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    events = pd.DataFrame({"funding_interval_hours": [4, 4], "last_funding_rate": [0.01, 0.02]},
                         index=[day, day + pd.Timedelta(hours=8)])
    assert len(find_funding_gaps(events)) == 1
    with pytest.raises(ValueError, match="Unverified funding gaps"):
        require_funding_complete(events)


def test_legitimate_interval_change_is_not_flagged_as_a_gap():
    day = pd.Timestamp("2024-01-01", tz="UTC")
    events = pd.DataFrame({"funding_interval_hours": [8, 4], "last_funding_rate": [0.01, 0.02]},
                         index=[day, day + pd.Timedelta(hours=8)])
    assert find_funding_gaps(events).empty
