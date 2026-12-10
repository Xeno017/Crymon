"""Versioned catalog for research, not a signal or a profitability assertion."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STATUSES = {"exploratory", "control", "rejected"}
FAMILIES = {
    "momentum", "reversal", "volatility", "order_flow", "liquidity", "derivatives", "positioning",
}


@dataclass(frozen=True)
class FactorSpec:
    id: str
    family: str
    formula: str
    inputs: tuple[str, ...]
    window_hours: int
    availability: str
    implementation: str
    status: str
    evidence: str | None
    conclusion: str | None


def load_registry(path: Path) -> dict[str, FactorSpec]:
    """Fail on incomplete or contradictory metadata, including duplicate factor IDs."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1 or not isinstance(raw.get("factors"), list):
        raise ValueError("Unsupported factor registry schema")
    records = {}
    for row in raw["factors"]:
        if not isinstance(row, dict) or set(row) != FactorSpec.__dataclass_fields__.keys():
            raise ValueError("Unexpected or missing factor registry field")
        name = row["id"]
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name) or name in records:
            raise ValueError(f"Invalid or duplicate factor ID: {name}")
        if row["family"] not in FAMILIES or row["status"] not in STATUSES:
            raise ValueError(f"Invalid factor family or status: {name}")
        if type(row["window_hours"]) is not int or row["window_hours"] < 0:
            raise ValueError(f"Expected a non-negative window: {name}")
        for key in ("formula", "availability", "implementation"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Missing {key}: {name}")
        inputs = row["inputs"]
        if (not isinstance(inputs, list) or not inputs or
                any(not isinstance(field, str) or not field.strip() for field in inputs)):
            raise ValueError(f"Missing source inputs: {name}")
        evidence, conclusion = row["evidence"], row["conclusion"]
        if (evidence is not None or conclusion is not None or row["status"] == "rejected") and (
                not isinstance(evidence, str) or not evidence.strip()
                or not isinstance(conclusion, str) or not conclusion.strip()):
            raise ValueError(f"Evidence-backed decision requires source and conclusion: {name}")
        records[name] = FactorSpec(**{**row, "inputs": tuple(inputs)})
    if not records:
        raise ValueError("Factor registry is empty")
    return records


def rank_correlations(panel: pd.DataFrame, names: list[str], min_assets: int = 5) -> list[dict]:
    """Average same-time cross-sectional Spearman correlations over matched assets."""
    if len(names) < 2 or len(set(names)) != len(names) or min_assets < 3:
        raise ValueError("Select distinct factors and at least three assets per timestamp")
    required = {"timestamp", "symbol", *names}
    if not required.issubset(panel.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(panel.columns))}")
    stamps = panel.timestamp.map(pd.Timestamp)
    if any(pd.isna(t) or t.tzinfo is None for t in stamps):
        raise ValueError("Panel timestamps need an explicit time zone")
    panel = panel.loc[:, ["timestamp", "symbol", *names]].copy()
    panel["timestamp"] = pd.to_datetime(stamps, utc=True)
    if panel.symbol.isna().any() or panel.duplicated(["timestamp", "symbol"]).any():
        raise ValueError("Panel needs unique timestamp/symbol rows with no missing symbols")
    for name in names:
        panel[name] = pd.to_numeric(panel[name], errors="raise").replace([np.inf, -np.inf], np.nan)
    result = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            matched = panel.loc[:, ["timestamp", left, right]].dropna()
            groups = matched.groupby("timestamp", sort=False)
            counts = groups.size()
            valid = counts.index[(counts >= min_assets)
                                 & (groups[left].nunique() > 1) & (groups[right].nunique() > 1)]
            selected = matched.loc[matched.timestamp.isin(valid)]
            if selected.empty:
                correlations = pd.Series(dtype=float)
            else:
                ranks = selected.groupby("timestamp")[[left, right]].rank()
                correlations = ranks.assign(timestamp=selected.timestamp).groupby(
                    "timestamp"
                ).apply(lambda group: group[left].corr(group[right]))
            result.append({
                "left": left, "right": right,
                "mean_spearman": float(correlations.mean()) if len(correlations) else None,
                "decision_times": len(correlations), "matched_asset_rows": len(selected),
            })
    return result
