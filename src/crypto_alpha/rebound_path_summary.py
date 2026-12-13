"""Descriptive 30-minute path/cost accounting on the existing long event ledger."""
from __future__ import annotations

from collections import Counter
from math import isfinite
from statistics import fmean, median

from crypto_alpha.long_rebound import FEES, HOLD

ARMS = ("long_calm_break", "long_non_calm_control")
STATES = ("observed_price_proxy", "awaiting_entry_clock", "awaiting_exit_clock",
          "entry_proxy_unavailable", "exit_proxy_unavailable", "price_path_incomplete")


def _number(value: object) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Invalid price-path observation")
    return float(value)


def summarize_paths(ledger: dict) -> dict:
    if (ledger.get("study") != "single_coin_long_rebound_path_v1" or ledger.get("holding_minutes") != HOLD
            or ledger.get("research_only") is not True or ledger.get("execution_claim") is not False
            or ledger.get("one_way_cost_assumptions_bps") != list(FEES)):
        raise ValueError("Expected the fixed research-only long-rebound ledger")
    counts = {arm: Counter() for arm in ARMS}
    complete = {arm: [] for arm in ARMS}
    for event in ledger["events"]:
        arm, state, path = (event[k] for k in ("research_arm", "status", "price_path"))
        if arm not in ARMS or state not in STATES or (path is not None) != (state == STATES[0]):
            raise ValueError("Invalid price-path availability state")
        counts[arm][state] += 1
        if path is not None:
            net = path["net_proxy_by_one_way_bps"]
            if set(net) != {str(f) for f in FEES}:
                raise ValueError("Expected both cost cases on the same event")
            recovery = path["first_prior_range_close_minutes"]
            if recovery is not None and (type(recovery) is not int or not 1 <= recovery <= HOLD):
                raise ValueError("Invalid time to recover prior range")
            complete[arm].append({"gross": _number(path["price_bps"]),
                                  "mfe": _number(path["mfe_bps"]), "mae": _number(path["mae_bps_signed"]),
                                  "recovery": recovery, **{f: _number(net[str(f)]) for f in FEES}})
    groups = {}
    for arm in ARMS:
        rows = complete[arm]
        recovery_times = [p["recovery"] for p in rows if p["recovery"] is not None]
        groups[arm] = {
            "formed": counts[arm].total(), "complete": len(rows),
            "status_counts": {s: counts[arm][s] for s in STATES},
            "prior_range_reentries": len(recovery_times),
            "median_minutes_for_observed_reentry": median(recovery_times) if recovery_times else None,
            "median_mfe_bps": median(r["mfe"] for r in rows) if rows else None,
            "median_mae_bps_signed": median(r["mae"] for r in rows) if rows else None,
            "scenario_scores": [{
                "one_way_bps": f, "observed": len(rows),
                "positive": sum(r[k] > 0 for r in rows) if rows else None,
                "mean_bps": fmean(r[k] for r in rows) if rows else None,
                "median_bps": median(r[k] for r in rows) if rows else None,
                "worst_bps": min(r[k] for r in rows) if rows else None,
            } for f, k in [(0, "gross"), *((fee, fee) for fee in FEES)]],
        }
    return {"groups": groups, "holding_minutes": HOLD, "research_only": True, "execution_claim": False}
