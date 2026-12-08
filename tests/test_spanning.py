import numpy as np
import pandas as pd
import pytest

from crypto_alpha.spanning import spanning_alpha


def test_spanning_alpha_removes_replicated_benchmark_and_preserves_affine_shift():
    rng = np.random.default_rng(42)
    benchmark = pd.Series(rng.normal(0.001, 0.02, 500))
    noise = pd.Series(rng.normal(0, 0.01, 500))
    original = spanning_alpha(noise, benchmark)
    shifted = spanning_alpha(noise + 0.002 + 3 * benchmark, benchmark)
    assert shifted["alpha_daily"] == pytest.approx(original["alpha_daily"] + 0.002)
    assert shifted["beta"] == pytest.approx(original["beta"] + 3)
    assert shifted["alpha_hac_se"] == pytest.approx(original["alpha_hac_se"])
    replica = spanning_alpha(3 * benchmark, benchmark)
    assert replica["alpha_daily"] == pytest.approx(0, abs=1e-14)
    assert np.isnan(replica["alpha_hac_t"])


def test_spanning_rejects_unpaired_missing_or_constant_benchmark():
    benchmark = pd.Series(np.arange(20) / 1000)
    with pytest.raises(ValueError, match="identical dates"):
        spanning_alpha(benchmark.iloc[1:], benchmark.iloc[:-1])
    with pytest.raises(ValueError, match="finite"):
        spanning_alpha(benchmark.mask(benchmark.index == 2), benchmark)
    with pytest.raises(ValueError, match="variation"):
        spanning_alpha(benchmark, benchmark * 0)
