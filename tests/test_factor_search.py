import numpy as np
import pandas as pd
import pytest

from search_factors import candidates, simulate
from search_orderflow import make_signals


def test_missing_future_return_does_not_change_position_selection():
    times = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    signal = pd.DataFrame([[1, 2, 3], [3, 2, 1]], index=times)
    eligibility = signal.notna()
    returns = signal * 0.001
    returns.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="Missing realized return"):
        simulate(signal, returns, eligibility)


def test_future_price_change_cannot_change_past_signal():
    times = pd.date_range("2023-01-01", periods=800, freq="h", tz="UTC")
    frames = []
    for symbol in ["BTCUSDT", "ETHUSDT"]:
        frames.append(pd.DataFrame({"symbol": symbol,
                                   "close": 100 * np.exp(np.arange(800) * 0.001),
                                   "quote_volume": 1e6,
                                   "taker_buy_quote_volume": 5e5}, index=times))
    raw = pd.concat(frames)
    first, _, _ = candidates(raw)
    changed = raw.copy()
    changed.loc[changed.index >= times[750], "close"] *= 10
    second, _, _ = candidates(changed)
    for name in first:
        pd.testing.assert_frame_equal(first[name].loc[:times[749]], second[name].loc[:times[749]])
    first_flow, _, _ = make_signals(raw)
    second_flow, _, _ = make_signals(changed)
    for name in first_flow:
        pd.testing.assert_frame_equal(first_flow[name].loc[:times[749]], second_flow[name].loc[:times[749]])


def test_attribution_reconciles_to_gross_returns():
    times = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    signal = pd.DataFrame([[1, 2, 3], [3, 1, 2], [1, 3, 2], [2, 1, 3]], index=times)
    returns = signal * 0.01
    result, positions = simulate(signal, returns, signal.notna(), details=True)
    np.testing.assert_allclose(positions.groupby("timestamp").gross_contribution.sum(), result.gross)
    assert positions.groupby("timestamp").weight.sum().abs().max() < 1e-12
    assert positions.groupby("timestamp").weight.apply(lambda x: x.abs().sum()).max() <= 1
