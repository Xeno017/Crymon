"""Post-screen exploratory test: who is crowded, accounts or large positions?"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from crypto_alpha.metrics import FIELDS
from crypto_alpha.spanning import spanning_alpha
from replay_open_interest import prepare_inputs
from research_derivatives import ROOT
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    out = ROOT / "outputs"
    protocol = {"status": "running", "type": "post-screen exploratory; reused2023-2024 only",
        "hypotheses": {
            "broad_vs_top_contra": "negative log broad-account ratio plus log top-position ratio; retail crowding conditional on larger traders",
            "top_account_vs_position": "log top-position ratio minus log top-account ratio; large-trader sizing divergence",
            "top_position_contra": "negative log top-position ratio; large-position crowding reversal",
        }, "delay_minutes": 60, "fees_bps": [10, 30],
        "sample": "same50 fixed assets; shared complete-case metrics/price/funding observations; existing daily ledger",
        "warning": "signs are economic hypotheses chosen after earlier results; no fresh holdout or multiple-search significance claim"}
    path = out / "positioning_divergence_protocol.json"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    inputs, candidates, eligible, original, fingerprint = prepare_inputs()
    op, _, _, _, cash, carry, _ = inputs
    symbols = op.columns
    aligned = {field: pd.read_csv(ROOT / f"data/derivatives/metrics_full_60m_{field}.csv.gz",
        index_col=0, parse_dates=True).reindex(index=op.index, columns=symbols) for field in FIELDS}
    broad = np.log(aligned["count_long_short_ratio"])
    top_account = np.log(aligned["count_toptrader_long_short_ratio"])
    top_position = np.log(aligned["sum_toptrader_long_short_ratio"])
    signals = {"carry_control": candidates["carry_control"],
        "accounts_crowding_contra": candidates["accounts_crowding_contra"],
        "broad_vs_top_contra": -broad + top_position,
        "top_account_vs_position": top_position - top_account,
        "top_position_contra": -top_position}
    times = carry.index
    daily = {name: score.reindex(times) for name, score in signals.items()}
    common = eligible.copy()
    for score in daily.values():
        common &= score.notna()
    common.loc[common.sum(axis=1) < 10, :] = False
    price = (op.shift(-25) / op.shift(-1) - 1).reindex(times)
    funding = cash.groupby((cash.index - pd.Timedelta(hours=1)).floor("D")).sum(min_count=1).reindex(times)
    funding /= op.shift(-1).reindex(times)
    rows = []
    returns = {}
    attribution = []
    for name, score in daily.items():
        for split, first, last in [("development", "2023-02-01", "2024-06-29"),
                                   ("validation", "2024-07-01", "2024-12-29")]:
            mask = (times >= first) & (times <= last)
            for fee in (10, 30):
                result, positions = simulate_perpetual(score.loc[mask], price.loc[mask],
                    funding.loc[mask], common.loc[mask], cost_bps=fee, details=True)
                returns[(name, split, fee)] = result.net
                if fee == 10:
                    a = positions.groupby("symbol")[["price_contribution", "funding_contribution"]].sum()
                    attribution.append(a.reset_index().assign(factor=name, split=split))
                ci = bootstrap_mean_interval(result.net)
                rows.append({"factor": name, "split": split, "fee_bps": fee, **metrics(result.net),
                    "ci_low": ci[0], "ci_high": ci[1], "price_sum": result.price.sum(),
                    "funding_sum": result.funding.sum(), "cost_sum": result.cost.sum(),
                    "median_assets": common.loc[mask].sum(axis=1).median()})
                print(name, split, fee, f"return={rows[-1]['total_return']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "positioning_divergence.csv", index=False)
    pd.concat(attribution).to_csv(out / "positioning_divergence_attribution.csv", index=False)
    comparisons = []
    for split in ("development", "validation"):
        control = returns[("carry_control", split, 10)]
        candidate = returns[("top_position_contra", split, 10)]
        difference = candidate - control
        comparisons.append({"split": split, **spanning_alpha(candidate, control),
            "excess_mean_daily": difference.mean(), "excess_nw_t": metrics(difference)["nw_t"],
            "excess_ci_low": bootstrap_mean_interval(difference)[0],
            "excess_ci_high": bootstrap_mean_interval(difference)[1]})
    pd.DataFrame(comparisons).to_csv(out / "positioning_divergence_incremental.csv", index=False)
    protocol.update({"status": "completed", "source_fingerprint": fingerprint,
                     "original_study_plan_sha256": original["plan_sha256"]})
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
