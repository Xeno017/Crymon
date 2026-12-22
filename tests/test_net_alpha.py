import numpy as np
import pandas as pd
import pytest

from net_alpha_engine import Market, account, book_weights
from net_alpha_execution import daily
from net_alpha_features import daily_features
from net_alpha_fills import simulate, transact
from net_alpha_flow import veto
from net_alpha_orders import execute
from net_alpha_positioning import COLUMNS, observe
from net_alpha_tape import fill


def matrix():
    dates = pd.date_range("2024-01-01", periods=10, tz="UTC")
    p = np.ones((10, 2))*100
    end = p.copy()
    z = np.zeros_like(p)
    return Market(dates, ["A", "B"], p, end, z.copy(), z.copy(), z.astype(bool), z, p*100, z)


def test_balance_and_missing_names():
    s = np.arange(30., dtype=float).reshape(1, 30)
    s[:, :4] = np.nan
    x = book_weights(s)
    assert np.sum(x) == pytest.approx(0) and np.abs(x).sum() == pytest.approx(1)
    assert x[0, 0] == 0 and x[0, 29] > 0
    assert not np.any(book_weights(s[:, :-2]))


def test_netted_sleeves_pay_two_sides_and_signed_funding():
    m = matrix()
    w = np.tile([[.5, -.5]], (10, 1))
    m.cash[3] = [1, -.5]
    d = account(m, w, holding=3)
    # Three daily vintages at full capacity on day 4, constant price.
    assert d.turnover.sum() == pytest.approx(2.)
    assert d.fee.sum() == pytest.approx(.001)
    assert d.slip.sum() == pytest.approx(.001)
    assert d.paid.sum() == pytest.approx(.0075)
    assert d.net.sum() == pytest.approx(-.0095)
    assert d.gross_exposure.iloc[-1] == 0


def test_no_restart_after_gap_or_price_based_reselection():
    m = matrix()
    m.broken[2, 0] = True
    w = np.zeros_like(m.price)
    w[0] = [1., 0]
    assert account(m, w, holding=5, fee=0, slip=0).net.sum() == 0
    d = account(m, w, holding=5, fee=0, slip=0, strict_gap=True)
    assert d.net.sum() == pytest.approx(-.1/5)
    assert d.missing_exit.sum() == pytest.approx(.2)
    assert d.iloc[3:].gross_exposure.sum() == 0
    m.cash[0, 0] = np.nan
    z = account(m, w, holding=5, strict_gap=True)
    assert z.missing_cash.sum() == pytest.approx(.2)
    assert z.reserve.sum() > d.reserve.sum()


def test_new_quote_is_not_a_feature():
    t = pd.date_range("2025-01-01", periods=34*24, freq="h", tz="UTC")
    p = 99.8+np.sin(np.arange(len(t)))
    bars = pd.DataFrame(dict(open=p, high=p+1, low=p-1, close=p+.1,
                             quote_volume=1e6, count=20., taker_buy_quote_volume=520000.), index=t)
    baseline = daily_features(bars, bars.copy())
    changed = bars.copy()
    changed.loc[t[-24]:, ["open", "high", "low", "close"]] *= 2
    updated = daily_features(changed, bars)
    pd.testing.assert_frame_equal(updated.loc[:t[-24]], baseline.loc[:t[-24]])
    assert updated.r1.iloc[-1] != baseline.r1.iloc[-1]


def test_funding_includes_entry_excludes_exit_and_requires_mark():
    t = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
    b = pd.DataFrame(dict(open=10, low=9, high=11), index=t)
    r = np.zeros(48)
    r[1], r[25] = .01, .02
    mark = np.full(48, 10.)
    z = daily(b, r, mark, 1)
    assert z.cash.iloc[0] == pytest.approx(.1) and z.late_cash.iloc[0] == pytest.approx(.2)
    mark[1] = np.nan
    assert np.isnan(daily(b, r, mark, 1).cash.iloc[0])


def test_positioning_ignores_published_later_rows():
    t = pd.date_range("2026-01-01", periods=288, freq="5min", tz="UTC")
    x = pd.DataFrame(1., index=np.arange(len(t)), columns=COLUMNS)
    x["symbol"] = "BTCUSDT"
    x["create_time"] = t
    x.loc[x.index > 275, COLUMNS] = 2.
    day = t[0]+pd.Timedelta(days=1)
    a = observe(x, "BTCUSDT", day)
    assert a["open_interest"] == 1. and a["age_min"] == 65
    assert observe(x.iloc[:230], "BTCUSDT", day)["reason"] == "stale_or_short"


def test_settlement_veto_only_shrinks_both_sides():
    w = np.array([[.25,.25,-.25,-.25],[.25,.25,-.25,-.25]])
    past = np.array([[.003, -.003, .001, .003],[.002, np.nan, -.003, .003]])
    z = veto(w, past)
    np.testing.assert_allclose(z.sum(axis=1), 0.)
    np.testing.assert_allclose(z[0], [0.,.25,-.125,-.125])
    assert not z[1].any()


def test_order_accumulation_and_full_exit():
    m = matrix()
    w = np.tile([[.5,-.5]], (10,1))
    base = account(m, w, holding=3)
    replay = execute(m, w, 100., 0., cap=1e6, holding=3)
    np.testing.assert_allclose(base.net, replay.net, atol=1e-12)
    limited = execute(m, w, 100., 25., holding=3)
    assert limited.iloc[0].below == 2 and limited.iloc[0].gross_exposure == 0
    assert limited.iloc[1].gross_exposure == pytest.approx(2/3)
    assert limited.iloc[-1].gross_exposure == 0


def test_same_side_tape_delay_and_participation():
    x = pd.DataFrame(dict(ms=[100,1000,5000,11000], price=[2.,2.,2.,2.],
                          quantity=[1000.,100.,50.,1000.], is_buyer_maker=[True,False,True,True]))
    assert fill(x, 1, 20, 1) == (1., 2.)
    assert fill(x, -1, 20, 1) == (.5, 2.)


def test_partial_fill_sweeps_only_available_same_side():
    c = np.array([[[10, 20, 100, 240],[20, 10, 400, 130]]]*2, dtype=float)
    q, cost = transact(c, np.array([2., -10.]), .1)
    np.testing.assert_allclose(q, [2., -3.])
    np.testing.assert_allclose(cost, [30., -37.])


def test_inventory_rolls_when_tape_disappears():
    m = matrix()
    tape = np.zeros((*m.shape(), 30, 4))
    tape[0,0,0] = [10.,0.,1005.,0.]
    w = np.zeros(m.shape())
    w[0,0] = 1.
    z = simulate(m, w, tape, 1000., hold=2)
    assert z.iloc[0].partial == 1 and z.iloc[0].drift == pytest.approx(.0005)
    assert z.iloc[3].gross_exposure == pytest.approx(.1)
    assert z.iloc[-1].forced == pytest.approx(.1)
    assert z.iloc[-1].gross_exposure == 0
    assert z.net.sum() == pytest.approx(-.0010005)


def test_unavailable_exit_prices_net_opposite_vintages():
    m = matrix()
    m.end[2,0] = np.nan
    w = np.zeros(m.shape())
    w[0,0], w[1,0] = 1., -1.
    d = account(m, w, holding=5)
    assert d.missing_exit.sum() == 0
    replica = execute(m, w, 10000, 0., cap=1e6, holding=5)
    np.testing.assert_allclose(d.net, replica.net, atol=1e-12)
