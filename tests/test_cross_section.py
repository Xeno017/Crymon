import numpy as np
import pandas as pd

from crypto_alpha.cross_section import residualize_ranks


def test_score_residual_is_orthogonal_and_excluded_extreme_cannot_change_fit():
    rng = np.random.default_rng(42)
    signal = pd.DataFrame(rng.normal(size=(2, 15)))
    control = pd.DataFrame(rng.normal(size=(2, 15)))
    eligible = signal.notna()
    eligible.iloc[:, -1] = False
    actual = residualize_ranks(signal, {"risk": control}, eligible)
    for t in signal.index:
        ranks = control.loc[t, eligible.loc[t]].rank(pct=True)
        residual = actual.loc[t, eligible.loc[t]]
        assert abs(residual.sum()) < 1e-12
        assert abs(residual @ ranks) < 1e-12
    control.iloc[:, -1] = 1e100
    signal.iloc[:, -1] = -1e100
    pd.testing.assert_frame_equal(actual, residualize_ranks(signal, {"risk": control}, eligible))


def test_fully_explained_score_produces_zero_not_noise_ranks():
    signal = pd.DataFrame([np.arange(15), np.arange(15)])
    actual = residualize_ranks(signal, {"same": signal}, signal.notna())
    assert (actual == 0).all().all()
