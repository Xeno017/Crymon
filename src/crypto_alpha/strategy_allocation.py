"""Combine independently reviewed family scores under simple risk limits."""
from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_family_scores(scores: pd.DataFrame, *, approved_families: dict[str, float],
                           eligible: pd.DataFrame, max_asset_weight: float = 0.1,
                           max_gross: float = 1.0) -> pd.DataFrame:
    """Produce target weights only where point-in-time eligibility is explicit.

    Scores are research ranks. Approval and family budgets are external research
    decisions. Missing family coverage abstains rather than reallocating its budget.
    """
    if not 0 < max_asset_weight <= 1 or not 0 < max_gross <= 1:
        raise ValueError("Invalid exposure limits")
    if any(not np.isfinite(v) or v < 0 for v in approved_families.values()):
        raise ValueError("Family budgets must be finite and nonnegative")
    if sum(approved_families.values()) > 1 + 1e-12:
        raise ValueError("Family budgets exceed one")
    if not {"timestamp", "symbol", "family", "score"}.issubset(scores):
        raise ValueError("Incomplete score schema")
    if not {"timestamp", "symbol", "eligible"}.issubset(eligible):
        raise ValueError("Explicit eligibility required")
    if scores.duplicated(["timestamp", "symbol", "family"]).any() or eligible.duplicated(
        ["timestamp", "symbol"]
    ).any():
        raise ValueError("Duplicate decision rows")
    if eligible.eligible.isna().any() or not eligible.eligible.isin([True, False]).all():
        raise ValueError("Eligibility must be a known boolean")
    joined = scores.merge(eligible, on=["timestamp", "symbol"], how="left", validate="many_to_one")
    if joined.eligible.isna().any():
        raise ValueError("Missing point-in-time eligibility")
    joined = joined.loc[joined.family.isin(approved_families) & joined.eligible &
                        np.isfinite(joined.score)].copy()
    rows = []
    for (timestamp, family), group in joined.groupby(["timestamp", "family"]):
        if len(group) < 2 or group.score.nunique() < 2:
            continue
        centered = group.score - group.score.mean()
        contribution = centered / centered.abs().sum() * approved_families[family]
        rows.extend((timestamp, symbol, family, float(weight)) for symbol, weight in
                    zip(group.symbol, contribution, strict=True))
    parts = pd.DataFrame(rows, columns=["timestamp", "symbol", "family", "family_weight"])
    if parts.empty:
        return pd.DataFrame(columns=["timestamp", "symbol", "weight"])
    combined = parts.groupby(["timestamp", "symbol"], as_index=False).family_weight.sum()
    combined["weight"] = combined.family_weight.clip(-max_asset_weight, max_asset_weight)
    gross = combined.weight.abs().groupby(combined.timestamp).transform("sum")
    combined["weight"] *= np.minimum(1, max_gross / gross.replace(0, np.nan)).fillna(0)
    return combined[["timestamp", "symbol", "weight"]]
