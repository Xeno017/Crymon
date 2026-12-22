import numpy as np
import pandas as pd

from research_rebound_probability import fit_logistic, predict, prepare


def test_transfer_scaling_uses_training_only():
    base = {"shock_sigma": [2.6, 3.0], "volume_multiple": [2.0, 3.0],
            "close_location": [0.1, 0.9], "sweep_reclaim": [False, True],
            "prior_30d_runup": [0.0, 1.0], "relative_strength_24h": [-0.1, 0.1],
            "btc_prior_24h": [-0.02, 0.02]}
    train = pd.DataFrame(base)
    test = train.copy()
    test.loc[0, "volume_multiple"] = 1e9
    x_train, x_test = prepare(train, test)
    assert np.isfinite(x_train).all() and np.isfinite(x_test).all()
    assert x_test[0, 1] <= x_train[:, 1].max() + 1e-12


def test_logistic_predicts_separable_pattern():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    beta = fit_logistic(x, np.array([0, 0, 1, 1]), penalty=0.1)
    p = predict(x, beta)
    assert np.all(np.diff(p) > 0)
    assert 0 < p.min() < p.max() < 1
