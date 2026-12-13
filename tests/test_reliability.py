import pytest

from crypto_alpha.event_ml import MODELS
from crypto_alpha.reliability import reliability_report


def rows():
    result = []
    for i in range(120):
        p = [0., .2, .8, 1.][i // 30]
        result.append({"arm": "long_calm_break", "label": i % 2, "test_fold_utc": f"fold-{i // 30}",
                       "p": dict.fromkeys(MODELS, p)})
    return result


def test_fixed_bin_cutoffs_inclusive_at_one_and_same_observed_label_gate():
    a = rows()
    a[0]["p"].pop("logistic")
    a[30]["label"] = None
    r = reliability_report(a, MODELS)
    assert r["calibration_fit"] is False
    g = r["groups"]["calm"]
    assert g["events"] == 118 and g["folds"] == 4 and g["status"] == "descriptive_only"
    bins = g["models"]["xgboost"]["bins"]
    assert [b["n"] for b in bins] == [29, 29, 0, 0, 60]
    assert bins[1]["mean_probability"] == .2
    assert bins[-1]["mean_probability"] == pytest.approx(.9)
    assert bins[-1]["observed_positive_rate"] == .5
    assert bins[2]["observed_positive_rate"] is None
    assert r["groups"]["ordinary_control"]["models"] == {}


@pytest.mark.parametrize("case,why", [("few", "event_count"), ("only_positive", "class_count"), ("few_folds", "fold_count")])
def test_no_probability_calibration_diagnostics_without_coverage(case, why):
    a = rows()
    if case == "few":
        a = a[:95]
    elif case == "only_positive":
        for row in a:
            row["label"] = 1
    else:
        for row in a:
            row["test_fold_utc"] = "only_one"
    a = reliability_report(a, MODELS)["groups"]["all"]
    assert why in a["gate_failures"] and not a["models"]


def test_constant_model_does_not_publish_single_bin_as_reliability_evidence():
    a = rows()
    for row in a:
        row["p"]["logistic"] = .5
    report = reliability_report(a, MODELS)["groups"]["all"]
    d = report["models"]["logistic"]
    assert d["status"] == "insufficient_occupied_bins"
    assert d["bins"][2]["n"] == 120 and d["bins"][2]["observed_positive_rate"] is None
