import numpy as np
import pandas as pd

from cascade_threshold import DEST, threshold


def test_lower_floor_still_requires_volume_and_volatility():
    x = pd.DataFrame(
        dict(ret=[-0.03, 0.04, 0.05, 0.06], sigma=[0.004, 0.011, 0.005, 0.005], ratio=[4, 5, 3, 6])
    )
    assert threshold(x, "three").tolist() == [True, False, False, True]
    assert threshold(x, "five").tolist() == [False, False, False, True]


def test_threshold_reproduces_old_screen_and_increment():
    s = pd.read_csv(DEST / "threshold.csv")
    old = pd.read_csv(DEST / "summary.csv").query("model=='candidate'")
    five = s[s.rule == "five"].merge(old, on=["pool", "period", "delay"], validate="1:1")
    assert len(five) == len(old)
    for k in ["net", "trades", "stress", "ex5"]:
        np.testing.assert_allclose(five[k + "_x"], five[k + "_y"], atol=1e-10)
    np.testing.assert_allclose(s.delta, s.added_net - s.lost_net + s.resized_net, atol=1e-10)


def test_split_keeps_the_union_of_entries_without_doubling_budget():
    ledger = pd.read_csv(DEST / "threshold_fills.csv.gz")

    def keys(name):
        g = ledger[ledger.rule == name]
        return set(zip(g.symbol, g.t))

    assert keys("three") | keys("five") == keys("split")
    assert ledger["size"].max() <= 50.0
    assert not ledger.duplicated(["rule", "symbol", "t"]).any()
