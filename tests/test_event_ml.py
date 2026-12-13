from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_alpha.event_ml import FEATURES, MODELS, evaluate
from crypto_alpha.event_ml_fixture import synthetic_minutes
from crypto_alpha.long_rebound import long_rebound_study


def ledger():
    f = synthetic_minutes()
    return long_rebound_study(f, f.available_at.iloc[-1])


class Fake:
    def fit(self, x, y):
        assert tuple(x.columns) == FEATURES
        assert len(y) >= 30
        assert set(y) == {0, 1}
        return self

    def predict_proba(self, x):
        return np.tile([0.6, 0.4], (len(x), 1))


def fakes():
    return {m: Fake() for m in MODELS[1:]}


def test_rolling_baselines_share_comparable_labeled_denominator():
    src = ledger()
    r = evaluate(src, fakes)
    assert len(r["predictions"]) == len(src["events"]) == 84
    for fold in r["folds"]:
        assert fold["prior_decisions_in_lookback"] == (
            fold["train_positive"] + fold["train_negative"] + fold["labels_not_known_at_fit"]
            + fold["labels_unavailable_as_of"]
        )
        assert (fold["status"] == "trained") == (not any(fold["training_shortfall"].values()))
        if fold["status"] == "trained":
            assert fold["last_training_label_at"] < fold["test_from_utc"]
    a = r["metrics"]["all"]
    assert a["formed"] == 84 and a["labeled"] == 74 and a["comparable"] == 39
    assert a["predicted"] == 44
    assert set(a["brier"]) == set(MODELS)
    event = next(x for x in r["predictions"] if x["p"] and x["label"] is None)
    assert event["status"] == "price_path_incomplete"


def test_label_at_fold_boundary_never_in_training_or_prior_late():
    src = ledger()
    prior = evaluate(src, fakes)
    target = [fold for fold in prior["folds"] if fold["status"] == "trained"][0]
    start = pd.Timestamp(target["test_from_utc"])
    e = next(x for x in reversed(src["events"]) if x["status"] == "observed_price_proxy"
             and pd.Timestamp(x["outcome_receipt_at"]) < start)
    e["outcome_receipt_at"] = start.isoformat()
    r = evaluate(src, fakes)
    changed = next(f for f in r["folds"] if f["test_from_utc"] == start.isoformat())
    assert changed["train_labels"] == target["train_labels"] - 1
    assert changed["labels_not_known_at_fit"] == 1
    assert changed["prior_decisions_in_lookback"] == target["prior_decisions_in_lookback"]
    assert changed["labels_unavailable_as_of"] == target["labels_unavailable_as_of"]
    assert changed["last_training_label_at"] < start.isoformat()


def test_early_cutoff_has_no_fake_predictions_and_invalid_receipt_is_rejected():
    src = ledger()
    src["events"] = src["events"][:8]
    r = evaluate(src, fakes)
    assert all(not x["p"] for x in r["predictions"])
    assert r["metrics"]["all"]["comparable"] == 0 and r["metrics"]["all"]["brier"] == {}
    e = next(x for x in src["events"] if x["status"] == "observed_price_proxy")
    e["outcome_receipt_at"] = e["detected_at"]
    with pytest.raises(ValueError, match="Invalid observed label"):
        evaluate(src, fakes)


def test_zero_events_does_not_construct_models():
    src = ledger()
    src["events"] = []
    r = evaluate(src, lambda: pytest.fail("No model should fit"))
    assert r["predictions"] == [] and r["metrics"]["all"]["formed"] == 0


def test_fold_reports_class_deficit_separately_from_total_and_missing():
    src = ledger()
    for event in src["events"]:
        if event["price_path"] is not None:
            event["price_path"]["net_proxy_by_one_way_bps"]["10"] = 1
    r = evaluate(src, lambda: pytest.fail("Single-class history must not fit"))
    first = r["folds"][0]
    assert first["training_shortfall"] == {"min_total": 30, "min_positive": 5, "min_negative": 5}
    last = r["folds"][-1]
    assert last["train_labels"] >= 30 and last["train_negative"] == 0
    assert last["training_shortfall"] == {"min_total": 0, "min_positive": 0, "min_negative": 5}
    assert last["labels_unavailable_as_of"] > 0 and last["labels_not_known_at_fit"] == 0
