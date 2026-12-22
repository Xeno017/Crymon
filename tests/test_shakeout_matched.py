import numpy as np
import pandas as pd

from research_shakeout_matched import nearest_control


def test_control_selection_uses_prior_covariates_not_future_return():
    event = pd.Series({"prior_vol": 0.02, "trend_strength": 0.10,
                       "btc_prior_return": 0.03})
    controls = pd.DataFrame([
        {"prior_vol": 0.02, "trend_strength": 0.10,
         "btc_prior_return": 0.03, "forward": -0.20, "btc_forward": 0.01},
        {"prior_vol": 0.10, "trend_strength": 0.50,
         "btc_prior_return": -0.20, "forward": 0.90, "btc_forward": 0.01},
    ])
    mean, btc_adjusted, count, distance = nearest_control(event, controls, k=1)
    assert mean == -0.20
    assert np.isclose(btc_adjusted, -0.21)
    assert count == 1
    assert distance == 0
