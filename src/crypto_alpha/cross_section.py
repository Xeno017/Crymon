"""Contemporaneous score controls; no claim of neutral portfolio exposures."""
from __future__ import annotations

import numpy as np
import pandas as pd


def residualize_ranks(signal, controls, eligible, min_assets=10):
    """Regress eligible score ranks on same-date control ranks and an intercept.

    Ineligible observations never affect ranks or fit. Tiny numerical residuals
    from a fully explained score become exact zeros, preventing arbitrary ranks.
    Subsequent portfolio ranking/smoothing may reintroduce control exposures.
    """
    for frame in [eligible, *controls.values()]:
        if not signal.index.equals(frame.index) or not signal.columns.equals(frame.columns):
            raise ValueError("Cross-sectional axes must match")
    result = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for t in signal.index:
        valid = eligible.loc[t] & np.isfinite(signal.loc[t])
        for control in controls.values():
            valid &= np.isfinite(control.loc[t])
        if valid.sum() < max(min_assets, len(controls) + 2):
            continue
        y = signal.loc[t, valid].rank(pct=True).to_numpy()
        columns = [np.ones(valid.sum())]
        columns.extend(frame.loc[t, valid].rank(pct=True).to_numpy() for frame in controls.values())
        x = np.column_stack(columns)
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ coef
        if np.max(np.abs(residual)) < 1e-12:
            residual[:] = 0
        result.loc[t, valid] = residual
    return result
