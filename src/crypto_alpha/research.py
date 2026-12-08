from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _newey_west_tstat(values: pd.Series, lags: int) -> float:
    x = values.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < max(10, lags + 2):
        return float("nan")
    centered = x - x.mean()
    long_run_variance = float(centered @ centered / n)
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1 - lag / (lags + 1)
        covariance = float(centered[lag:] @ centered[:-lag] / n)
        long_run_variance += 2 * weight * covariance
    if long_run_variance <= 0:
        return float("nan")
    standard_error = math.sqrt(long_run_variance / n)
    return float(x.mean() / standard_error)


def _cross_sectional_rank_ic(frame: pd.DataFrame, factor: str, target: str) -> pd.Series:
    clean = frame[[factor, target]].dropna()
    ranked = clean.groupby(level=0).rank()
    grouped = ranked.groupby(level=0)
    counts = grouped.size()
    factor_dev = ranked[factor] - grouped[factor].transform("mean")
    target_dev = ranked[target] - grouped[target].transform("mean")
    numerator = (factor_dev * target_dev).groupby(level=0).sum()
    factor_ss = factor_dev.pow(2).groupby(level=0).sum()
    target_ss = target_dev.pow(2).groupby(level=0).sum()
    denominator = np.sqrt(factor_ss * target_ss)
    result = numerator / denominator.replace(0, np.nan)
    return result.where(counts >= 5)


def evaluate_factors(
    panel: pd.DataFrame,
    factors: list[str],
    horizons: tuple[int, ...] = (1, 4, 8, 24),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return summary statistics and the complete IC time series."""
    summaries: list[dict] = []
    series_parts: list[pd.DataFrame] = []
    for factor in factors:
        for horizon in horizons:
            target = f"fwd_return_{horizon}h"
            ic = _cross_sectional_rank_ic(panel, factor, target)
            ic.name = "rank_ic"
            series_parts.append(
                ic.to_frame().assign(factor=factor, horizon_hours=horizon).reset_index()
            )
            std = ic.std(ddof=1)
            summaries.append({
                "factor": factor,
                "horizon_hours": horizon,
                "observations": int(ic.notna().sum()),
                "mean_rank_ic": float(ic.mean()),
                "median_rank_ic": float(ic.median()),
                "ic_std": float(std),
                "icir": float(ic.mean() / std) if std and np.isfinite(std) else np.nan,
                "positive_ic_rate": float((ic.dropna() > 0).mean()),
                "nw_tstat": _newey_west_tstat(ic, lags=max(1, horizon)),
            })
    summary = pd.DataFrame(summaries).sort_values(["horizon_hours", "mean_rank_ic"], ascending=[True, False])
    ic_series = pd.concat(series_parts, ignore_index=True)
    return summary, ic_series
