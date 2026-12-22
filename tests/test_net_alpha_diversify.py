import numpy as np
import pandas as pd
import pytest

from net_alpha_diversify import OUT, broad, training
from net_alpha_engine import Market
from net_alpha_fills import simulate
from net_alpha_limits import directional, waterfill


def test_redistribute_uses_capacity_and_leaves_unmatched_cash():
    x = np.array([[9., 2., 1., -3., -2., -1.], [4., 3., 2., -4., 0., 0.]])
    w = waterfill(x, limit=.2)
    np.testing.assert_allclose(w.sum(axis=1), 0., atol=1e-12)
    np.testing.assert_allclose(abs(w).sum(axis=1), [1., .4])
    assert abs(w).max() <= .2 + 1e-12
    assert not np.any(w[x == 0])
    assert not waterfill(np.ones_like(x)).any()


def test_unavailable_names_and_small_cross_sections():
    x = np.arange(40, dtype=float)[None, :]
    x[0, :16] = np.nan
    assert not broad(x).any()
    assert not directional(x, np.ones_like(x)).any()
    x[0, 15] = -1.
    assert directional(x, np.ones_like(x))[0, 15] == pytest.approx(-.02)
    assert not broad(x)[0, :15].any()


def test_screen_cannot_select_on_recent_winners():
    rows = [dict(name="x", year=y, net=1., joint=1., ex5=1., corr=.1)
            for y in range(2023, 2027)]
    assert training(rows, ["x"]) == ["x"]
    rows[-1]["net"] = -100.
    assert training(rows, ["x"]) == ["x"]
    rows[0]["corr"] = -.5
    assert training(rows, ["x"]) == []


def test_marked_inventory_is_capped_before_trading_and_costs_reconcile():
    t = pd.date_range("2026-01-01", periods=8, tz="UTC")
    px = np.full((8, 2), 100.)
    z = np.zeros_like(px)
    m = Market(t, ["A", "B"], px, px, z, z, z.astype(bool), z, px*100, z)
    tape = np.broadcast_to([100., 100., 10000., 10000.], (8, 2, 5, 4))
    trace = []
    day = simulate(m, np.tile([.5, -.5], (8, 1)), tape, 10000, hold=2, cap=.0125,
                   attribution=trace)
    pnl, positions, _, traded, _ = np.stack(trace).transpose(1, 0, 2)
    assert abs(positions).max() == pytest.approx(.0125)
    assert traded.sum() == pytest.approx(.05)
    np.testing.assert_allclose(pnl.sum(1), day.net)
    np.testing.assert_allclose(day.net, -day.fee-day.slip)


def test_transfer_reconciles_and_matches_original_baseline():
    folder = OUT / "transfer"
    recent = pd.read_csv(folder / "daily.csv.gz")
    assets = pd.read_csv(folder / "assets.csv.gz")
    totals = pd.read_csv(folder / "minute.csv").set_index(["year", "name"]).sort_index()
    by_name = assets.groupby(["year", "name"])
    np.testing.assert_allclose(by_name.net.sum(), totals.net, atol=1e-10)
    np.testing.assert_allclose(totals.net - by_name.net.nlargest(5).groupby(level=[0, 1]).sum(),
                               totals.ex5, atol=1e-10)
    np.testing.assert_allclose(recent.net, recent.gross-recent.paid-recent.drift-recent.fee
                               -recent.slip-recent.reserve, atol=1e-10)
    old = pd.read_csv(OUT.parent / "unified_daily.csv.gz").query(
        "factor == 'persistent' and scenario == 'minute'")
    np.testing.assert_allclose(old.net, recent[recent.name == "persistent"].net, atol=1e-10)

