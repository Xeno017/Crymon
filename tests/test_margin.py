import numpy as np

from crypto_alpha.margin import adverse_margin_state


def test_adverse_margin_screen_counts_long_low_and_short_high():
    state = adverse_margin_state(np.array([1.0, -1.0]), [100, 100],
                                 [70, 90], [110, 140], equity=100,
                                 maintenance_rate=0.1, close_fee_bps=10)
    assert np.isclose(state["stressed_equity"], 30)
    assert np.isclose(state["stressed_notional"], 210)
    assert not state["breach"]
    stressed = adverse_margin_state([1, -1], [100, 100], [60, 90], [110, 150],
                                    equity=100, maintenance_rate=0.1)
    assert stressed["breach"]
