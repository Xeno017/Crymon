"""Post-screen paired diagnostics; no strategy search or fresh holdout."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from crypto_alpha.spanning import spanning_alpha
from research_derivatives import ROOT
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    out = ROOT / "outputs"
    source = out / "open_interest_curves.csv.gz"
    curves = pd.read_csv(source, parse_dates=["timestamp"])
    if curves.duplicated(["timestamp", "factor", "delay_minutes", "split"]).any():
        raise ValueError("Duplicate curve records")
    rows, month_rows = [], []
    for (delay, split), group in curves.groupby(["delay_minutes", "split"]):
        returns = group.pivot(index="timestamp", columns="factor", values="net").sort_index()
        if returns.isna().any().any():
            raise ValueError("Unpaired curve dates")
        benchmark = returns.carry_control
        for name in returns:
            candidate = returns[name]
            excess = candidate - benchmark
            ci = bootstrap_mean_interval(excess)
            month_key = candidate.index.strftime("%Y-%m")
            month_returns = candidate.groupby(month_key).apply(lambda r: (1 + r).prod() - 1)
            excess_month = excess.groupby(month_key).sum()
            leave_month = [metrics(candidate.loc[month_key != month])["total_return"]
                           for month in month_returns.index]
            rows.append({"factor": name, "assumed_delay_minutes": delay, "split": split,
                "days": len(candidate), **spanning_alpha(candidate, benchmark),
                "excess_mean_daily": excess.mean(), "excess_nw_t": metrics(excess)["nw_t"],
                "excess_ci_low": ci[0], "excess_ci_high": ci[1],
                "positive_months": int((month_returns > 0).sum()), "months": len(month_returns),
                "positive_excess_months": int((excess_month > 0).sum()),
                "min_leave_one_month_out_return": min(leave_month)})
            for month, total in month_returns.items():
                month_rows.append({"factor": name, "assumed_delay_minutes": delay, "split": split,
                                   "month": month, "total_return": total,
                                   "excess_arithmetic_sum": excess_month.loc[month]})
    pd.DataFrame(rows).to_csv(out / "open_interest_incremental.csv", index=False)
    pd.DataFrame(month_rows).to_csv(out / "open_interest_months.csv", index=False)
    (out / "open_interest_incremental_protocol.json").write_text(json.dumps({
        "status": "post-screen descriptive diagnostics; all7 retained; no new holdout",
        "curve_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "spanning": "net candidate return regressed on matched net carry-control return; intercept plus beta; Bartlett HAC lag7; no risk-free subtraction",
        "paired_excess": "candidate minus matched carry daily net returns; NWlag7 and14day circular block bootstrap2000seed41",
        "monthly": "compound within signal-date months; excess is arithmetic difference sum",
        "leave_month_out": "delete each observed signal-date month from existing return series; do not rebuild holdings",
        "limitations": "spanning is return correlation control, not asset-level risk neutralization; no multiple-testing significance claimed; no optimized combination; daily theoretical fills only; reused2023-2024"
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).loc[lambda f: f.factor == "accounts_crowding_contra"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
