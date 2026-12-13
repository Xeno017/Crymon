from __future__ import annotations

from copy import deepcopy
from json import dumps

import pytest

from crypto_alpha.event_ml import MODELS
from crypto_alpha.ml_run_compare import SCHEMA, compare_export, compare_runs


def runs():
    def row(key, label, probs):
        return {"event_id": key, "decision_utc": "2025-03-01T02:05:00+00:00",
                "test_fold_utc": "2025-02-20T00:00:00+00:00", "arm": "long_calm_break",
                "label": label, "p": dict.fromkeys(MODELS, probs) if probs is not None else {}}

    base = {"protocol": SCHEMA, "symbol": "FIXTUREUSDT", "features": ["test"],
            "research_only": True, "execution_claim": False, "tuning": False,
            "models": list(MODELS), "label_one_way_cost_bps": 10, "hold_minutes": 30,
            "fold_days": 14, "train_lookback_days": 180, "min_train_labels": 30, "min_per_class": 5,
            "source": {"kind": "synthetic", "receipt_basis": "synthetic", "sha256": None,
                       "fixture_id": "crymon_synthetic_minutes_v1"}}
    current, prior = deepcopy(base), deepcopy(base)
    current["predictions"] = [row("common", 1, .7), row("unlabeled", None, .4), row("new", 1, .9)]
    prior["predictions"] = [row("common", 1, .3), row("unlabeled", None, .3), row("old", 0, None)]
    return current, prior


def test_change_uses_only_identical_labeled_decision_ids_not_headline_scores():
    current, prior = runs()
    result = compare_export(current, dumps(prior).encode())
    assert result["shared_decisions"] == 2
    assert result["comparable"] == result["only_current"] == result["only_prior"] == result["shared_unscored"] == 1
    assert result["scores"][0]["current_brier"] == pytest.approx(.09)
    assert result["scores"][0]["prior_brier"] == pytest.approx(.49)
    assert result["scores"][0]["change"] == pytest.approx(-.4)
    assert len(result["prior_report_sha256"]) == 64


@pytest.mark.parametrize(("change", "message"), [
    ("cost", "experiment settings"), ("hash", "fingerprints"), ("basis", "fingerprints"),
    ("label", "labels disagree"), ("fold", "fold split disagree"), ("duplicate", "duplicate decision"),
    ("nan", "Invalid probability"),
])
def test_conflicting_data_receipt_or_fold_prevents_score_comparison(change, message):
    current, prior = runs()
    if change == "cost":
        prior["label_one_way_cost_bps"] = 30
    if change in ("hash", "basis"):
        current["source"] = {"kind": "user_supplied_parquet", "receipt_basis": "unknown", "sha256": "a"*64}
        prior["source"] = deepcopy(current["source"])
        if change == "hash":
            prior["source"]["sha256"] = "b"*64
        else:
            prior["source"].update(receipt_basis="modeled", archive_bundle_consistent=True,
                                   audit={"audit_sha256":"c"*64})
    if change == "label":
        prior["predictions"][0]["label"] = 0
    if change == "fold":
        prior["predictions"][0]["test_fold_utc"] = "2025-03-06T00:00:00+00:00"
    if change == "duplicate":
        prior["predictions"] += prior["predictions"][:1]
    if change == "nan":
        prior["predictions"][0]["p"]["logistic"] = float("nan")
    with pytest.raises(ValueError, match=message):
        compare_runs(current, prior)


def test_no_common_observed_label_yields_no_model_score():
    current, prior = runs()
    prior["predictions"][0]["label"] = None
    result = compare_runs(current, prior)
    assert result["comparable"] == 0 and result["scores"] == []
