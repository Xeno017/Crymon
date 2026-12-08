"""Summarize every post-screen candidate without selecting a new winner."""
from __future__ import annotations

import json

import pandas as pd

from research_derivatives import ROOT


def main():
    out = ROOT / "outputs"
    studies = [
        ("positioning_divergence", "positioning_divergence.csv", "positioning_divergence_incremental.csv", "carry_control"),
        ("funding_shock", "funding_shock.csv", "funding_shock_incremental.csv", "carry_7d"),
        ("leverage_fragility", "leverage_fragility.csv", "leverage_fragility_incremental.csv", "carry_control"),
        ("funding_persistence", "funding_persistence.csv", "funding_persistence_incremental.csv", "carry_7d"),
    ]
    rows = []
    for study, filename, increment, benchmark in studies:
        protocol = json.loads((out / f"{study}_protocol.json").read_text())
        if protocol["status"] != "completed":
            raise ValueError(f"Incomplete study: {study}")
        frame = pd.read_csv(out / filename)
        paired = pd.read_csv(out / increment)
        if "factor" not in paired:
            paired.insert(0, "factor", "top_position_contra")
        for factor, group in frame.groupby("factor"):
            if factor == benchmark:
                continue
            data = group.set_index(["split", "fee_bps"])
            incr = paired.loc[paired.factor == factor].set_index("split")
            extra = (incr.loc["development", "excess_ci_low"],
                     incr.loc["validation", "excess_ci_low"],
                     incr.loc["validation", "excess_mean_daily"]) if len(incr) == 2 else (float("nan"),) * 3
            rows.append({"study": study, "factor": factor,
                "development_10bps": data.loc[("development", 10), "total_return"],
                "validation_10bps": data.loc[("validation", 10), "total_return"],
                "development_30bps": data.loc[("development", 30), "total_return"],
                "validation_30bps": data.loc[("validation", 30), "total_return"],
                "development_excess_ci_low": extra[0],
                "validation_excess_ci_low": extra[1],
                "validation_excess_mean_daily": extra[2]})
    result = pd.DataFrame(rows).sort_values(["study", "factor"])
    result["screen_gate"] = "fails_one_or_more_gates"
    gates = ((result.development_10bps > 0) & (result.validation_10bps > 0) &
             (result.development_30bps > 0) & (result.validation_30bps > 0) &
             (result.development_excess_ci_low > 0) & (result.validation_excess_ci_low > 0))
    result.loc[gates, "screen_gate"] = "passes_existing_criteria_only"
    result.to_csv(out / "factor_decisions.csv", index=False)
    (out / "factor_decisions_protocol.json").write_text(json.dumps({
        "type": "retrospective inventory, not a prospective selection rule",
        "studies": [x[0] for x in studies], "candidate_count": len(result),
        "gates": "positive10/30bps both reused splits plus positive14day bootstrap paired-excess lower bound both splits",
        "passing_candidates": int(gates.sum()),
        "warning": "all evaluated on repeatedly used data; a passing row would still need a new prospective holdout; source coverage and benchmark differ by study"
    }, indent=2), encoding="utf-8")
    print(result[["study", "factor", "screen_gate"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
