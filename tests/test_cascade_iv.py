import numpy as np
import pandas as pd

from cascade_iv import DEST, regimes, signals


def test_dvol_release_delay_and_no_future_dependency():
    idx = pd.date_range("2024-01-01", periods=1800, freq="h", tz="UTC")
    iv = pd.DataFrame(50.0, index=idx, columns=["BTC", "ETH"])
    rv = iv.copy()
    iv.iloc[-3] = 75
    iv.iloc[-2:] = 250
    result = regimes(iv, rv)
    assert result.rel.iloc[-2] == 1
    assert result.rel.iloc[-1] == 1.5
    assert result.btc.iloc[-1] == 75


def test_hot_relaxes_dip_only():
    x = pd.DataFrame(
        dict(
            ret=[-0.015, 0.015, -0.015, -0.03, 0.03],
            rel=[1.2, 1.2, 1.199, 0.9, 0.9],
            symbol="SOLUSDT",
            diff=0.1,
            premium=1,
            hist=1,
            rv_move=0.1,
        )
    )
    assert signals(x)["dip_hot"].tolist() == [True, False, False, True, True]


def test_iv_book_reconciles_and_increment_matches_daily_ledger():
    report = pd.read_csv(DEST / "iv_screen.csv")
    rows = report.query("pool=='ten' and period=='all' and delay==1").set_index("rule")
    fills = pd.read_csv(DEST / "iv_fills.csv.gz")
    for name, book in fills.groupby("rule"):
        assert len(book) == rows.loc[name, "trades"]
        np.testing.assert_allclose(
            book.gross - book.fee - book.slip - book.reserve - book.paid, book.net, atol=1e-10
        )
        np.testing.assert_allclose(book.net.sum() / 10000, rows.loc[name, "net"])
    np.testing.assert_allclose(rows.net - rows.loc["fixed3", "net"], rows.delta, atol=1e-10)
    np.testing.assert_allclose(rows.delta, rows.added_net - rows.lost_net, atol=1e-10)
