import json

import numpy as np
import pandas as pd
import pytest

from minute_recovery import label, replay
from recovery_account import allocate
from recovery_backcast import parse
from recovery_costs import settlement_grid
from recovery_depth import bands, book_signal
from recovery_events import PLAN, detect, paths
from recovery_forecast import fit_logit
from recovery_isolation import isolated
from recovery_peers import spread
from recovery_predict import score
from recovery_rank import score as rank_hours
from recovery_rotation import select_universe
from recovery_screen import net
from recovery_sizing import replay_sleeves
from recovery_source import clean
from recovery_tape import proxy


def minute_fixture():
    grid = pd.date_range("2024-01-31 21:55", periods=190, freq="min", tz="UTC")
    b = pd.DataFrame({"open": 100., "high": 100.01, "low": 99.99, "close": 100.,
                      "count": 5, "quote_volume": 100., "taker_buy_quote_volume": 40.,
                      "mc": 100., "cash": 0.}, index=grid)
    b.loc[grid[120:125], ["close", "low"]] = 99.
    b.loc[grid[125:130], ["open", "low"]] = 99.
    return b


def test_utc_month_boundary_decision_and_future_perturbation():
    b = minute_fixture()
    t = b.index[125]
    left, last = replay(b, b.index[0], t)
    right, _ = replay(b, t, b.index[-1], last)
    assert len(left) == 1 and left.index[0] == t and right.empty
    assert left.iloc[0].arm == "calm" and left.iloc[0].reclaimed == 1
    b.loc[b.index[130]:, ["low", "open", "close", "high"]] *= .5
    later, _ = replay(b, b.index[0], t)
    pd.testing.assert_frame_equal(left.loc[:, :"discount"], later.loc[:, :"discount"])
    assert later.iloc[0].entry_6 == 50


def test_missing_path_and_funding_cash_flow():
    b = minute_fixture()
    t = b.index[[125]]
    b.loc[b.index[[131, 161]], "cash"] = [.05, .2]
    b.loc[b.index[161], "open"] = 101
    y = label(b, t, 6).iloc[0]
    assert y.funding_6 == pytest.approx(.0005)
    assert net(y.ret_6, 10)-y.funding_6 == pytest.approx((101-100-.201-.05)/100)
    b.loc[b.index[144], :] = np.nan
    y = label(b, t, 6).iloc[0]
    assert y.status_6 == "gap" and pd.isna(y.ret_6)
    b.loc[b.index[123], :] = np.nan
    assert replay(b, b.index[0], b.index[-1])[0].empty


def test_inactive_coin_does_not_create_a_grid_of_shocks():
    b = minute_fixture().astype(float)
    b.index = pd.date_range("2024-01-01", periods=len(b), freq="h", tz="UTC")
    b.loc[:, :] = np.nan
    btc = b.assign(slow=.01, fast=.02)
    assert detect(b, btc, json.loads(PLAN.read_text())).empty
    b["open"], b["low"] = 10., 9.
    events = pd.DataFrame({"observable": True}, index=b.index[:1])
    b.loc[b.index[6], "low"] = np.nan
    result = paths(events, b).iloc[0]
    assert result.status == "gap" and pd.isna(result.ret_24)


def test_isolation_counts_peers_but_never_later_shocks():
    t = pd.Timestamp("2025-01-01", tz="UTC")
    d = pd.DataFrame({"decision": t + pd.to_timedelta([0, 2, 5, 6, 6, 9], unit="h")})
    assert isolated(d).tolist() == [True, False, True, False, False, True]


def test_feature_scaling_is_train_only():
    train = np.arange(100.).reshape(50, 2)
    y = (train[:, 0] >= 50).astype(float)
    _, before = fit_logit(train, y, train[:4])
    _, after = fit_logit(train, y, np.vstack([train[:4], [1e9, 1e9]]))
    np.testing.assert_allclose(before, after[:4])


def test_source_gap_and_invalid_taker_volume_are_missing():
    b = minute_fixture().iloc[:4].copy()
    b["open_time"] = b.index.as_unit("ms").asi8
    b["close_time"] = b.open_time + 59999
    b["volume"] = 1.
    b.loc[b.index[1], "taker_buy_quote_volume"] = 101
    checked = clean(b.drop(b.index[2]), b.index)
    assert checked.close.isna().tolist() == [False, True, True, False]
    with pytest.raises(ValueError):
        clean(pd.concat([b, b]), b.index)


def test_depth_cutoff_and_corrupted_side():
    t = pd.Timestamp("2025-01-10 12:00", tz="UTC")
    stamps = pd.date_range(t - pd.Timedelta(minutes=35), periods=41, freq="min")
    rows = [{"timestamp": ts, "percentage": side, "depth": n+1,
             "notional": (100+side)*(n+1)} for n, ts in enumerate(stamps) for side in [-1, 1]]
    raw = pd.DataFrame(rows)
    day = t.floor("D")
    before = book_signal(bands(raw, day), t)
    assert before["recovered"] == 1
    raw.loc[raw.timestamp.eq(stamps[-1]), "notional"] = 0
    assert book_signal(bands(raw, day), t) == before
    raw.loc[raw.timestamp.eq(stamps[-2]) & raw.percentage.eq(1), "notional"] = 1
    assert book_signal(bands(raw, day), t)["reason"] == "inconsistent"


def test_prior_december_selection_preserves_disappearing_asset():
    history = pd.DataFrame({"month": ["2024-12", "2024-12", "2025-01", "2024-12"],
                            "positive_quote_rows": [740, 740, 740, 700],
                            "quote_volume_sum": [1, 10, 1000, 10000],
                            "symbol": ["OLD", "EXCLUDED", "NEW", "THIN"]})
    assert select_universe(history, 2025, ["EXCLUDED"]).symbol.tolist() == ["OLD"]


def test_legacy_header_preserves_first_hour():
    raw = b"1646092800000,21,22,20,21,55,1646096399999,1200,22,14,332,0\n"
    assert parse(raw).iloc[0].quote_volume == 1200
    with pytest.raises(ValueError):
        parse(raw.replace(b"399999", b"399998"))


def test_settlement_windows_do_not_silently_zero_fill_gaps():
    timestamps = np.array([4, 8, 16, 20])
    args = (timestamps, np.full(4, 4), np.arange(4)*.01, 0, 24)
    assert settlement_grid(*args, False) is None
    out = settlement_grid(*args, True)
    assert np.isnan(out[:4]).all() and np.isnan(out[9:16]).all()
    assert out[16:].sum() == pytest.approx(.05)
    assert out[4:9].sum() == pytest.approx(.01)


def test_rank_tails_preserve_constituents_and_short_fee():
    y = np.arange(10)/100
    panel = pd.DataFrame(dict(decision=pd.Timestamp("2025-06-01", tz="UTC"), n=10,
                              value=y, ret_24=y, ret_delay=y, ret_4=y))
    result = spread(panel, "value", 1).iloc[0]
    assert result.ic == pytest.approx(1)
    assert result.gross == pytest.approx(.04)
    assert result.short10 == pytest.approx(-.005-.001*2.005)
    panel.loc[9, "ret_24"] = np.nan
    incomplete = spread(panel, "value", 1).iloc[0]
    assert pd.isna(incomplete.net_24) and pd.isna(incomplete.ic)
    assert incomplete.stress < 0 and incomplete.net_delay == result.net_delay


def test_score_has_no_access_to_unfinished_or_future_rows():
    t = pd.date_range("2026-01-01", periods=240, freq="min", tz="UTC")
    raw = pd.DataFrame(dict(open_time=t.as_unit("ms").asi8, open=100., close=100.,
                            high=101., low=99., volume=1., quote_volume=100.,
                            taker_buy_quote_volume=40., count=5))
    raw["close_time"] = raw.open_time+59999
    raw.loc[200:204, ["low", "close"]] = 97.
    raw.loc[205:209, ["open", "low"]] = 97.
    before = score(raw, "BTCUSDT", t[210], t[0])
    assert len(before) == 1 and before.decision.iloc[0] == t[210]
    assert score(raw, "BTCUSDT", t[205], t[0]).empty
    raw.loc[210:, ["open", "high", "low", "close"]] = np.nan
    pd.testing.assert_frame_equal(before, score(raw, "BTCUSDT", t[210], t[0]))


def test_sizing_matches_gross_including_no_trade_days():
    day = pd.Timestamp("2026-05-01", tz="UTC")
    f = pd.DataFrame(dict(day=day, baseline=[.5, 1.], range=[1., .5], mae_6=[0., -.02],
                          net10=[.01, -.01], net30=[.006, -.014]))
    result, path = replay_sleeves(f, "demo", 2, False)
    assert all(row["entry_notional"] == .75 for row in result)
    assert len(path[0]) == 334 and result[2]["weighted_tail"] == pytest.approx(1/3)


def test_trade_proxy_caps_participation_and_excludes_endpoint():
    tape = pd.DataFrame(dict(ms=[1000, 5999, 6000], price=[10., 20., 100.], quantity=[10, 10, 1000]))
    partial, px = proxy(tape, 1, dollars=50)
    assert partial == pytest.approx(.6) and pd.isna(px)
    full, px = proxy(tape, 1, dollars=20)
    assert full == 1 and px == pytest.approx(20/1.5)


def test_tranche_reservation_cannot_reuse_a_live_position():
    first = pd.Timestamp("2026-01-01", tz="UTC")
    f = pd.DataFrame(dict(start=first, side=[1, 1, -1, -1], n=10,
                          symbol=list("ABCD"), turnover=[24000, 100000, 100000, 100000]))
    result, peak = allocate(f)
    assert (result.usd == 10).all() and peak == pytest.approx(.004)
    f2 = f.assign(start=first+pd.Timedelta(hours=23))
    with pytest.raises(ValueError, match="Overlapping"):
        allocate(pd.concat([f, f2], ignore_index=True))


def test_common_shock_ranking_uses_only_completed_observations():
    t = pd.date_range("2025-01-01", periods=201, freq="h", tz="UTC")
    assets = []
    for i in range(10):
        b = pd.DataFrame(dict(symbol="BTCUSDT" if i == 0 else f"A{i}USDT",
                              open_time=t.as_unit("ms").asi8, open=100., high=101.,
                              low=99., close=100.+.1*np.sin(np.arange(len(t))),
                              quote_volume=100000., count=500, taker_buy_quote_volume=40000.))
        b.loc[179, "close"] = 100-.05*i
        b.loc[180, ["close", "low"]] = 95.
        assets.append(b)
    raw = pd.concat(assets, ignore_index=True)
    expected = rank_hours(raw, t[0], t[182])
    assert len(expected) == 10 and expected.iloc[0].symbol == "A9USDT"
    assert rank_hours(raw, t[0], t[181]).empty
    raw.loc[raw.open_time >= t[182].value//10**6, "close"] = 2000.
    pd.testing.assert_frame_equal(expected, rank_hours(raw, t[0], t[182]))
    stable = raw.assign(low=99., close=100.)
    assert rank_hours(stable, t[0], t[182]).empty
