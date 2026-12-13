from copy import deepcopy

import pytest

from crypto_alpha.rebound_path_summary import summarize_paths


def ledger():
    path = {"price_bps": 40, "mfe_bps": 49, "mae_bps_signed": -18,
            "net_proxy_by_one_way_bps": {"10": 19.96, "30": -20.12},
            "first_prior_range_close_minutes": 25}
    status = "long_calm_break"
    return {"study": "single_coin_long_rebound_path_v1", "holding_minutes": 30,
            "research_only": True, "execution_claim": False, "one_way_cost_assumptions_bps": [10, 30],
            "events": [{"research_arm": status, "status": "observed_price_proxy", "price_path": path},
                       {"research_arm": status, "status": "exit_proxy_unavailable", "price_path": None},
                       {"research_arm": "long_non_calm_control", "status": "awaiting_exit_clock", "price_path": None}]}


def test_path_stress_uses_the_same_observed_denominator_and_keeps_missing():
    report = summarize_paths(ledger())
    arm = report["groups"]["long_calm_break"]
    assert arm["formed"] == 2 and arm["complete"] == 1
    assert arm["status_counts"]["exit_proxy_unavailable"] == 1
    assert [s["observed"] for s in arm["scenario_scores"]] == [1, 1, 1]
    assert [s["positive"] for s in arm["scenario_scores"]] == [1, 1, 0]
    assert arm["prior_range_reentries"] == 1 and arm["median_minutes_for_observed_reentry"] == 25
    assert arm["median_mae_bps_signed"] == -18


def test_missing_outcomes_cannot_be_coerced_to_a_zero_profit_loss():
    report = summarize_paths(ledger())
    arm = report["groups"]["long_non_calm_control"]
    assert arm["formed"] == 1 and arm["complete"] == 0
    assert all(s["mean_bps"] is None and s["positive"] is None for s in arm["scenario_scores"])
    assert arm["median_minutes_for_observed_reentry"] is None


def test_modified_cost_case_or_status_cannot_silently_change_denominator():
    bad = ledger()
    bad["events"][0]["price_path"]["net_proxy_by_one_way_bps"].pop("10")
    with pytest.raises(ValueError, match="both cost cases"):
        summarize_paths(bad)
    bad = ledger()
    bad["events"][1]["price_path"] = deepcopy(bad["events"][0]["price_path"])
    with pytest.raises(ValueError, match="availability"):
        summarize_paths(bad)
