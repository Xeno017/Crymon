"""Descriptive time/fold readout for matching, labeled model forecasts only."""
from __future__ import annotations

from collections import defaultdict
from statistics import fmean

MIN_SHARED_PER_FOLD = 10
MIN_COMPARABLE_FOLDS = 3
GROUPS = {"all": None, "calm": "long_calm_break", "ordinary_control": "long_non_calm_control"}


def _summary(rows: list[dict], models: tuple[str, ...]) -> dict:
    common = [r for r in rows if r["label"] is not None and all(m in r["p"] for m in models)]
    enough = len(common) >= MIN_SHARED_PER_FOLD
    score = {m: fmean((r["label"] - r["p"][m]) ** 2 for r in common)
             for m in models} if enough else {}
    return {"formed": len(rows), "labeled": sum(r["label"] is not None for r in rows),
            "predicted": sum(all(m in r["p"] for m in models) for r in rows), "comparable": len(common),
            "brier": score, "positive_rate": fmean(r["label"] for r in common) if enough else None,
            "status": "descriptive_only" if enough else "insufficient_shared_labels"}


def fold_performance(predictions: list[dict], fold_records: list[dict], models: tuple[str, ...]) -> dict:
    """Preserve fixed fold clocks and list score denominators even for untrained folds."""
    by_fold: dict[str, list] = defaultdict(list)
    starts = {f["test_from_utc"] for f in fold_records}
    if len(starts) != len(fold_records):
        raise ValueError("Duplicate fold start times")
    for x in predictions:
        if x["test_fold_utc"] not in starts:
            raise ValueError("A decision's test fold was not recorded")
        by_fold[x["test_fold_utc"]].append(x)
    out = {}
    for group, arm in GROUPS.items():
        folds = []
        for fold in sorted(fold_records, key=lambda f: f["test_from_utc"]):
            rows = [x for x in by_fold[fold["test_from_utc"]] if arm is None or x["arm"] == arm]
            folds.append({"from_utc": fold["test_from_utc"], "to_exclusive_utc": fold["test_to_exclusive_utc"],
                          "training_status": fold["status"], **_summary(rows, models)})
        enough = [f for f in folds if f["status"] == "descriptive_only"]
        equal = {m: fmean(f["brier"][m] for f in enough) for m in models} if len(enough) >= MIN_COMPARABLE_FOLDS else {}
        out[group] = {"folds": folds, "scored_folds": len(enough), "total_folds": len(folds),
                      "equal_fold_brier": equal,
                      "status": "descriptive_only" if equal else "insufficient_scored_folds"}
    return {"protocol": "fixed_holdout_fold_performance_v1", "min_shared_per_fold": MIN_SHARED_PER_FOLD,
            "min_comparable_folds": MIN_COMPARABLE_FOLDS,
            "not_a_stability_or_independence_claim": True, "groups": out}
