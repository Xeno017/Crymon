import pandas as pd
import pytest

from research_rebound_models import _daily_assessment


def test_constant_prediction_has_no_portfolio_or_rank_ic():
    test = pd.DataFrame({
        "decision_at": pd.Timestamp("2024-01-01T01:00Z"),
        "symbol": list("ABCDEF"),
        "price_return": [0, 0.02, 0.04, 0.06, 0.08, 0.1],
    })
    assert _daily_assessment(test, [0] * 6) == [(None, 0.0, False)]
    ic, gross, would_trade = _daily_assessment(test, range(6))[0]
    assert ic == pytest.approx(1)
    assert gross == pytest.approx(0.04)
    assert would_trade
