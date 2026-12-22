import pandas as pd
import pytest

from otm import choose, debit, payoff, report


def test_inverse_delivery():
    assert payoff("P", 90, 80, 100, 7) == pytest.approx((10 - 0.012) / 100)
    assert payoff("C", 110, 120, 100, 3) == pytest.approx(0.1)
    assert payoff("P", 90, 110, 100, 7) == 0
    assert debit(0.0001) == pytest.approx(0.0001125)
    assert debit(0.01) == pytest.approx(0.0103)


def test_quotes():
    q = pd.DataFrame(
        dict(
            side=["C"] * 4,
            delta=[0.075, 0.075, 0.08, 0.4],
            k=[95, 111, 112, 113],
            index_price=100,
            best_ask_price=0.002,
            best_bid_price=0.001,
            best_ask_amount=[1, 0, 1, 1],
            instrument_name=list("abcd"),
        )
    )
    assert choose(q, "C", 0.1).instrument_name.tolist() == ["c"]
    assert choose(q, "P", 0.1).empty


def test_remove_best():
    x = pd.DataFrame(
        dict(coin="BTC", side="CP", tenor=7, cost=[0.01, 0.02], pay=[0.1, 0], stress=[0.02, 0.03])
    )
    r = report(x).iloc[0]
    assert r.ex_best == -1
    assert r.roi == pytest.approx(7 / 3)
