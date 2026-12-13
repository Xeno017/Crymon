"""Descriptive held-out reliability; no fitted calibration or strategy threshold."""
from __future__ import annotations

from bisect import bisect_right
from math import isfinite
from statistics import fmean

BIN_EDGES = (0., .2, .4, .6, .8, 1.)
MIN_EVENTS = 100
MIN_PER_CLASS = 20
MIN_FOLDS = 4
MIN_BIN = 20
MIN_REPORTED_BINS = 2


def _bins(rows: list[dict], model: str) -> dict:
    groups: list[list[tuple[float, int]]] = [[] for _ in range(len(BIN_EDGES) - 1)]
    for row in rows:
        p = row["p"][model]
        if not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Reliability analysis needs finite probabilities in [0, 1]")
        index = min(len(groups) - 1, bisect_right(BIN_EDGES, p) - 1)
        groups[index].append((p, int(row["label"])))
    enough_bins = sum(len(g) >= MIN_BIN for g in groups) >= MIN_REPORTED_BINS
    bins = []
    for i, g in enumerate(groups):
        show = enough_bins and len(g) >= MIN_BIN
        bins.append({
            "lower": BIN_EDGES[i], "upper": BIN_EDGES[i+1], "last_bin_upper_inclusive": i == len(groups)-1,
            "n": len(g), "mean_probability": fmean(p for p, _ in g) if show else None,
            "observed_positive_rate": fmean(y for _, y in g) if show else None,
        })
    return {"status": "descriptive_only" if enough_bins else "insufficient_occupied_bins", "bins": bins}


def reliability_report(rows: list[dict], models: tuple[str, ...]) -> dict:
    """Measure held-out forecast/realization on the same labels for every model."""
    out = {}
    for group, arm in [("all", None), ("calm", "long_calm_break"),
                       ("ordinary_control", "long_non_calm_control")]:
        chosen = [r for r in rows if (arm is None or r["arm"] == arm) and r["label"] is not None
                  and all(m in r["p"] for m in models)]
        y = sum(int(r["label"]) for r in chosen)
        fold_count = len({r["test_fold_utc"] for r in chosen})
        reasons = []
        if len(chosen) < MIN_EVENTS:
            reasons.append("event_count")
        if min(y, len(chosen) - y) < MIN_PER_CLASS:
            reasons.append("class_count")
        if fold_count < MIN_FOLDS:
            reasons.append("fold_count")
        out[group] = {
            "status": "insufficient_coverage" if reasons else "descriptive_only",
            "events": len(chosen), "positives": y, "negatives": len(chosen) - y,
            "folds": fold_count, "gate_failures": reasons,
            "models": {m: _bins(chosen, m) for m in models} if not reasons else {},
        }
    return {
        "protocol": "held_out_reliability_v1", "calibration_fit": False,
        "coverage_is_not_independent_validation": True,
        "policy": {"min_events": MIN_EVENTS, "min_per_class": MIN_PER_CLASS, "min_folds": MIN_FOLDS,
                   "bin_edges": list(BIN_EDGES), "min_per_bin": MIN_BIN, "min_reported_bins": MIN_REPORTED_BINS},
        "groups": out,
    }
