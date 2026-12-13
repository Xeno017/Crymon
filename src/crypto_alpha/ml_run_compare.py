"""Compare two Workbench exports on identical labeled decisions without refitting."""
from __future__ import annotations

import hashlib
import json
import re
from math import isfinite
from statistics import fmean

from crypto_alpha.event_ml import MODELS
from crypto_alpha.ml_run_provenance import compare_environments

SCHEMA = "single_coin_long_receipt_purged_ml_v1"
MAX_BYTES = 8 * 1024**2
ARMS = ("long_calm_break", "long_non_calm_control")
POLICY = ("protocol", "symbol", "features", "label_one_way_cost_bps", "hold_minutes",
          "fold_days", "train_lookback_days", "min_train_labels", "min_per_class", "models", "tuning")
ROW_CLOCKS = ("decision_utc", "test_fold_utc", "arm")
HEX = re.compile(r"[a-f0-9]{64}")


def _digest(value) -> bool:
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _source(run: dict) -> tuple:
    source = run.get("source")
    if not isinstance(source, dict):
        raise ValueError("Missing Workbench input fingerprint")
    kind = source.get("kind")
    if kind == "synthetic" and source.get("receipt_basis") == "synthetic" and source.get("sha256") is None:
        if run.get("symbol") != "FIXTUREUSDT" or source.get("fixture_id") != "crymon_synthetic_minutes_v1":
            raise ValueError("Unrecognized synthetic fixture version")
        return kind, source["fixture_id"]
    if kind != "user_supplied_parquet" or not _digest(source.get("sha256")):
        raise ValueError("Unrecognized archive input fingerprint")
    basis = source.get("receipt_basis")
    audit = source.get("audit")
    if basis == "modeled":
        if (source.get("archive_bundle_consistent") is not True or not isinstance(audit, dict)
                or not _digest(audit.get("audit_sha256"))):
            raise ValueError("Missing modeled archive audit fingerprint")
        return kind, basis, source["sha256"], audit["audit_sha256"]
    if basis == "unknown" and audit is None:
        return kind, basis, source["sha256"]
    raise ValueError("Unsupported source or receipt basis")


def _rows(run: dict) -> dict[str, dict]:
    if (not isinstance(run, dict) or run.get("protocol") != SCHEMA
            or run.get("research_only") is not True or run.get("execution_claim") is not False
            or run.get("models") != list(MODELS) or any(k not in run for k in POLICY)
            or not isinstance(run.get("predictions"), list)):
        raise ValueError("Expected a fixed Workbench ML audit JSON")
    result = {}
    for row in run["predictions"]:
        if not isinstance(row, dict):
            raise ValueError("Expected structured decision rows")
        id_ = row.get("event_id")
        label, predictions = row.get("label"), row.get("p")
        if (not isinstance(id_, str) or not id_ or id_ in result
                or row.get("arm") not in ARMS
                or any(not isinstance(row.get(k), str) or not row[k] for k in ROW_CLOCKS)
                or "label" not in row or label is not None and (type(label) is not int or label not in (0, 1))
                or not isinstance(predictions, dict) or set(predictions) not in (set(), set(MODELS))):
            raise ValueError("Invalid or duplicate decision row")
        for p in predictions.values():
            if type(p) not in (float, int) or p < 0 or p > 1 or not isfinite(p):
                raise ValueError("Invalid probability in decision row")
        result[id_] = row
    return result


def compare_runs(current: dict, prior: dict) -> dict:
    a, b = _rows(current), _rows(prior)
    if _source(current) != _source(prior):
        raise ValueError("Different input fingerprints or receipt basis; cannot compare scores")
    if any(current[key] != prior[key] for key in POLICY):
        raise ValueError("Different experiment settings; cannot compare scores")
    both = sorted(a.keys() & b.keys())
    common = []
    for k in both:
        x, y = a[k], b[k]
        if any(x[field] != y[field] for field in ROW_CLOCKS):
            raise ValueError("Decision timestamps or fold split disagree between exports")
        if x["label"] is not None and y["label"] is not None and x["label"] != y["label"]:
            raise ValueError("Observed labels disagree between exports with the same input")
        if x["label"] is not None and y["label"] is not None and x["p"] and y["p"]:
            common.append((x, y))
    scores = []
    for model in MODELS:
        if not common:
            break
        ca = fmean((x["p"][model] - x["label"])**2 for x, _ in common)
        cb = fmean((y["p"][model] - y["label"])**2 for _, y in common)
        scores.append({"model": model, "current_brier": ca, "prior_brier": cb, "change": ca-cb,
                       "max_absolute_probability_change": max(abs(x["p"][model] - y["p"][model]) for x,y in common)})
    return {"shared_decisions": len(both), "comparable": len(common), "only_current": len(a.keys()-b.keys()),
            "only_prior": len(b.keys()-a.keys()), "shared_unscored": len(both)-len(common),
            "scores": scores, "probability_reproducibility_only": True,
            "environment_comparison": compare_environments(current.get("environment"), prior.get("environment"))}


def compare_export(current: dict, prior_file: bytes) -> dict:
    if len(prior_file) > MAX_BYTES:
        raise ValueError("Workbench report exceeds 8 MiB")
    result = compare_runs(current, json.loads(prior_file))
    result["prior_report_sha256"] = hashlib.sha256(prior_file).hexdigest()
    return result
