import numpy as np
import pandas as pd

from crypto_alpha.execution import hourly_replay


def fixture_frames(hours=6):
    grid = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    price = pd.DataFrame(100.0, index=grid, columns=["A", "B"])
    quote = price * 10
    base = quote / price
    cash = price * 0
    score = pd.DataFrame([[2, 1]], index=grid[:1], columns=price.columns)
    eligible = score.notna()
    return price, price.copy(), base, quote, cash, score, eligible


def replay(frames, liquidation_hour=3, participation=0.01):
    day = frames[0].index[0]
    return hourly_replay(*frames, start=day + pd.Timedelta(hours=1),
        liquidation_start=day + pd.Timedelta(hours=liquidation_hour), initial_capital=100,
        participation=participation, alpha=1, fee_bps=0)


def test_partial_fills_carry_forward_and_liquidate_under_same_cap():
    result = replay(fixture_frames())
    assert result.fills.bar_participation.max() <= 0.01 + 1e-12
    assert result.fills.delay_hours.max() == 2
    assert result.residual_units.abs().max() < 1e-12
    assert len(result.fills) == 8
    assert np.isclose(result.ledger.equity.iloc[-1], 100)


def test_funding_is_paid_on_prefill_units_and_cash_reconciles():
    frames = list(fixture_frames())
    frames[4].iloc[2, 0] = -1
    result = replay(tuple(frames))
    assert np.isclose(result.ledger.funding_pnl.sum(), -0.1)
    assert np.isclose(result.ledger.equity.iloc[-1] - 100,
        result.ledger.price_pnl.sum() + result.ledger.funding_pnl.sum() - result.ledger.fee.sum())


def test_data_end_never_creates_a_free_terminal_fill():
    result = replay(fixture_frames(hours=4))
    assert result.residual_units.abs().max() > 0
    assert result.ledger.liquidating.iloc[-1]
    assert result.fills.bar_participation.max() <= 0.01 + 1e-12


def test_zero_prior_volume_prevents_new_orders_from_filling():
    frames = list(fixture_frames())
    frames[3].iloc[0] = 0
    frames[2].iloc[0] = 0
    result = replay(tuple(frames))
    first_possible_fill_end = frames[0].index[0] + pd.Timedelta(hours=3)
    assert result.fills.timestamp.min() >= first_possible_fill_end


def test_future_volume_change_cannot_change_earlier_fills():
    first = fixture_frames(hours=6)
    modified = [f.copy() for f in first]
    modified[3].iloc[3:] *= 10
    modified[2].iloc[3:] *= 10
    before = replay(first)
    after = replay(tuple(modified))
    cutoff = first[0].index[3]
    pd.testing.assert_frame_equal(before.ledger.loc[:cutoff], after.ledger.loc[:cutoff])


def test_price_gaps_vwap_fills_and_fees_reconcile_in_currency():
    frames = list(fixture_frames())
    frames[1].iloc[1, 0] = 110
    frames[3].iloc[1, 0] = 1050  # VWAP105, not open100 or close110.
    frames[0].iloc[2, 0] = 120
    frames[1].iloc[2:, 0] = 125
    frames[0].iloc[3:, 0] = 125
    frames[3].iloc[2, 0] = 1225
    frames[3].iloc[3:, 0] = 1250
    day = frames[0].index[0]
    result = hourly_replay(*frames, start=day + pd.Timedelta(hours=1),
        liquidation_start=day + pd.Timedelta(hours=3), initial_capital=100,
        participation=None, alpha=1, fee_bps=10)
    # Long0.5 units buys at105 and closes125; flat short contributes zero.
    assert np.isclose(result.ledger.price_pnl.sum(), 10)
    assert np.isclose(result.ledger.fee.sum(), 0.215)
    assert np.isclose(result.ledger.equity.iloc[-1], 109.785)
    assert result.residual_units.abs().max() < 1e-12


def test_large_current_volume_cannot_enlarge_prior_hour_submission_budget():
    frames = list(fixture_frames())
    frames[2].iloc[1] *= 10
    frames[3].iloc[1] *= 10
    result = replay(tuple(frames))
    first_fill_end = frames[0].index[2]
    first_fills = result.fills.loc[result.fills.timestamp == first_fill_end]
    np.testing.assert_allclose(first_fills.quantity.abs(), 0.1)


def test_spread_is_charged_on_entry_and_liquidation_and_reconciles():
    frames = fixture_frames()
    day = frames[0].index[0]
    result = hourly_replay(*frames, start=day + pd.Timedelta(hours=1),
        liquidation_start=day + pd.Timedelta(hours=3), initial_capital=100,
        participation=None, alpha=1, fee_bps=0, spread_bps=20)
    assert len(result.fills) == 4
    np.testing.assert_allclose(result.fills.adverse_bps, 10)
    np.testing.assert_allclose(result.ledger.price_pnl, 0)
    assert np.isclose(result.ledger.slippage.sum(), 0.2)
    assert np.isclose(result.ledger.equity.iloc[-1], 99.8)


def test_impact_uses_completed_prior_bar_and_realized_participation():
    frames = list(fixture_frames())
    frames[1].iloc[0] = 110
    day = frames[0].index[0]
    result = hourly_replay(*frames, start=day + pd.Timedelta(hours=1),
        liquidation_start=day + pd.Timedelta(hours=3), initial_capital=100,
        participation=None, alpha=1, fee_bps=0, impact_eta=1)
    first = result.fills.loc[result.fills.timestamp == day + pd.Timedelta(hours=2)]
    expected = np.log(1.1) * np.sqrt(0.05) * 10_000
    np.testing.assert_allclose(first.adverse_bps, expected)
