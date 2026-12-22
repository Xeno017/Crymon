import numpy as np
import pandas as pd

from cascade_large import DEST, roster


def test_stablecoins_and_unavailable_names_are_not_substituted_in_literal():
    tickers = ["BTC", "USDT", "USDC", "LEO", "SHIB"] + list("ABCDEFGH")
    table = pd.DataFrame(dict(month="2025-01", rank=range(1, 14), ticker=tickers))
    active = ["BTCUSDT", "1000SHIBUSDT"] + [s + "USDT" for s in "ABCDEFGH"]
    z = roster(table, active)
    assert z.literal.sum() == 7
    assert z.ten.sum() == 10
    assert z.loc[z.literal, "rank"].max() == 10
    assert "1000SHIBUSDT" in set(z[z.literal].symbol)


def test_published_cap_selection_and_net_return():
    members = pd.read_csv(DEST / "roster.csv")
    assert (pd.to_datetime(members.snapshot.astype(str)) < pd.to_datetime(members.month)).all()
    assert members[members.ten].groupby("month").symbol.nunique().eq(10).all()
    assert members[members.literal]["rank"].le(10).all()
    summary = pd.read_csv(DEST / "summary.csv")
    fills = pd.read_csv(DEST / "fills.csv.gz")
    for pool in ("literal", "ten"):
        z = fills[(fills.pool == pool) & (fills.model == "candidate") & (fills.delay == 1)].copy()
        z["month"] = z.t.str[:7]
        assert len(z.merge(members[members[pool]], on=["symbol", "month"], validate="m:1")) == len(
            z
        )
        row = summary.query("period=='all' and delay==1 and pool==@pool").iloc[0]
        np.testing.assert_allclose(z.gross - z.fee - z.slip - z.paid - z.reserve, z.net, atol=1e-10)
        np.testing.assert_allclose(z.net.sum() / 10000, row.net)
        assert len(z) == row.trades
