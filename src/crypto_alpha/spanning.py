"""Return-spanning diagnostics with Bartlett HAC covariance."""
from __future__ import annotations

import numpy as np
import pandas as pd


def spanning_alpha(candidate: pd.Series, benchmark: pd.Series, lags: int = 7) -> dict:
    """OLS candidate = intercept + beta * benchmark; descriptive, not causal.

    Require exact paired dates rather than silently changing the tested sample.
    HAC uses n denominators and no degrees-of-freedom correction, matching the
    project's mean-return Newey-West estimator in the intercept-only case.
    """
    if not candidate.index.equals(benchmark.index):
        raise ValueError("Spanning returns must have identical dates")
    y = candidate.to_numpy(dtype=float)
    b = benchmark.to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(b).all():
        raise ValueError("Spanning returns must be finite")
    if len(y) < max(10, lags + 2) or lags < 0:
        raise ValueError("Insufficient observations or invalid lag count")
    x = np.column_stack([np.ones(len(y)), b])
    if np.linalg.matrix_rank(x) < 2:
        raise ValueError("Benchmark has no independent variation")
    inv = np.linalg.inv(x.T @ x)
    coef = inv @ x.T @ y
    residual = y - x @ coef
    scores = x * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, len(y) - 1) + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    variance = (inv @ meat @ inv)[0, 0]
    se = float(np.sqrt(max(0, variance)))
    return {"alpha_daily": float(coef[0]), "beta": float(coef[1]),
            "alpha_hac_se": se,
            "alpha_hac_t": float(coef[0] / se) if se > 1e-14 else float("nan"),
            "return_correlation": float(candidate.corr(benchmark))}
