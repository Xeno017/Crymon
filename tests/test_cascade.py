import numpy as np
import pandas as pd
import pytest

from cascade_test import OUT, execute, rules, select


def test_snapshot_side_and_threshold():
    x = pd.DataFrame(
        dict(
            t=[1, 1, 2],
            ret=[-0.03, 0.03, -0.03],
            sigma=0.006,
            ratio=4,
            recovery=0.5,
            buy=0.5,
            high=0.03,
            low=-0.03,
            past=0,
            long=[10000, 0, 9999],
            short=[0, 12000, 0],
            long_n=3,
            short_n=3,
        )
    )
    a = rules(x, True)["cascade"]
    assert a.iloc[0] == 1 and a.iloc[1] == -1 and pd.isna(a.iloc[2])


def test_cooldown_and_no_future_fill_filter():
    t = pd.Timestamp("2026-01-01", tz="UTC")
    x = pd.DataFrame(
        dict(
            t=[t, t + pd.Timedelta(minutes=60), t + pd.Timedelta(minutes=65)],
            symbol="BTCUSDT",
            ratio=5,
            p6=[np.nan, 1.0, 2.0],
        )
    )
    assert list(select(x, pd.Series([1.0, 1.0, 1.0])).index) == [0, 2]


def test_funding_and_fees_use_the_executed_side():
    t = pd.Timestamp("2026-07-22 07:45", tz="UTC")
    z = pd.DataFrame(
        dict(
            t=[t, t],
            side=[1, -1],
            symbol=["A", "B"],
            sigma=0.0,
            v6=20000,
            buy_v6=10000,
            buy_px6=100,
            sell_px6=100,
            p21=100,
            v21=20000,
            buy_v21=10000,
            buy_px21=100,
            sell_px21=100,
            cash6_15=0.2,
        )
    )
    ledger = execute(z, 6, 15)
    np.testing.assert_allclose(ledger.paid, [0.2, -0.2])
    np.testing.assert_allclose(ledger.net, [-0.4, 0.0], atol=1e-12)
    z["cash6_15"] = np.nan
    np.testing.assert_allclose(execute(z, 6, 15).reserve, 0.3)


def test_published_candidate_matches_independent_sensitivity_grid():
    a = pd.read_csv(OUT / "candidate.csv")
    b = pd.read_csv(OUT / "validation.csv")
    raw = pd.read_csv(OUT / "candidate_fills.csv.gz")
    for delay in [1, 3]:
        g = raw[(raw.source == "history") & (raw.delay == delay)]
        x = a[(a.source == "history") & (a.delay == delay) & (a.period == "all")].iloc[0]
        y = b[
            (b.roster == "all")
            & (b.period == "all")
            & (b.hold == 60)
            & (b.threshold == 0.05)
            & (b.delay == delay)
        ].iloc[0]
        assert x.trades == y.trades == len(g)
        assert x.net == pytest.approx(y.net)
        assert x.net == pytest.approx(g.net.sum() / 10000.0)
        np.testing.assert_allclose(g.gross - g.fee - g.slip - g.paid - g.reserve, g.net, atol=1e-11)
        for _, r in g.sort_values("t").groupby(["symbol", "leg"]):
            assert (pd.to_datetime(r.t, utc=True).diff().dropna() >= pd.Timedelta(minutes=65)).all()
