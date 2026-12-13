from __future__ import annotations

import pytest

from crypto_alpha.event_ml import MODELS
from crypto_alpha.fold_performance import fold_performance


def fixture(sizes):
    rows, mods = [], []
    for i, n in enumerate(sizes):
        start, end = f"fold-{i}", f"fold-{i+1}"
        mods.append({"test_from_utc": start, "test_to_exclusive_utc": end,
                     "status": "trained" if n else "insufficient_training_labels"})
        for j in range(n):
            p = .25 if i == 0 else .5
            rows.append({"test_fold_utc": start, "arm": "long_calm_break" if j%2 else "long_non_calm_control",
                         "p": dict.fromkeys(MODELS, p), "label": 1})
        rows.append({"test_fold_utc": start, "arm": "long_calm_break", "p": {}, "label": None})
    return rows, mods


def test_small_and_untrained_folds_are_visible_but_not_filled_with_zero():
    rows, folds = fixture([12, 7, 0])
    r = fold_performance(rows, folds, MODELS)["groups"]
    all_ = r["all"]
    assert [f["comparable"] for f in all_["folds"]] == [12, 7, 0]
    assert [f["formed"] for f in all_["folds"]] == [13, 8, 1]
    assert all_["folds"][0]["brier"]["xgboost"] == .5625
    assert all_["folds"][1]["brier"] == {} and all_["folds"][2]["positive_rate"] is None
    assert all_["equal_fold_brier"] == {} and r["calm"]["scored_folds"] == 0


def test_equal_time_weight_is_not_event_weighting_and_preserves_same_cohort():
    rows, folds = fixture([12, 32, 60])
    r = fold_performance(rows, folds, MODELS)["groups"]["all"]
    assert r["scored_folds"] == 3
    expected = (.5625+.25+.25)/3
    assert r["equal_fold_brier"]["logistic"] == pytest.approx(expected)
    assert r["equal_fold_brier"]["logistic"] != pytest.approx((.5625*12+.25*92)/104)


def test_unrecognized_fold_fails_closed():
    rows, folds = fixture([10])
    rows[0]["test_fold_utc"] = "bogus-block"
    with pytest.raises(ValueError, match="not recorded"):
        fold_performance(rows, folds, MODELS)
