"""Finite post-screen test of persistent coin differences versus crowding changes."""
from __future__ import annotations

import json

import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from crypto_alpha.metrics import account_components
from replay_open_interest import prepare_inputs
from research_derivatives import ROOT
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    out = ROOT / "outputs"
    inputs, candidates, eligible, protocol, fingerprint = prepare_inputs()
    op, _, _, _, cash, carry, _ = inputs
    factors = account_components(candidates["accounts_crowding_contra"])
    times = carry.index
    daily = {name: score.reindex(times) for name, score in factors.items()}
    common = eligible.copy()
    for score in daily.values():
        common &= score.notna()
    common.loc[common.sum(axis=1) < 10, :] = False
    price = (op.shift(-25) / op.shift(-1) - 1).reindex(times)
    funding = cash.groupby((cash.index - pd.Timedelta(hours=1)).floor("D")).sum(min_count=1).reindex(times)
    funding /= op.shift(-1).reindex(times)
    study = {"status": "post-screen hypotheses fixed before this evaluation; no new holdout",
        "reason": "account ratio level may encode persistent coin/account composition rather than time-varying crowding",
        "source_fingerprint": fingerprint, "original_plan_sha256": protocol["plan_sha256"],
        "factors": list(factors), "history_hours": 720, "minimum_history_hours": 576,
        "construction": "raw score=-log(account ratio); slow=past720h mean excluding current; deviation=raw-slow; zscore=deviation/past720h std excluding current; minimum576 observed hours; constant std invalid",
        "coverage": "all four factors share common matched observability; top40 mask unchanged; under10 assets no trade",
        "timing": "60min assumed availability;2023-2024 reused splits only",
        "portfolio": "unchanged daily25% adjustment, gross1/net0 targets, actual archived funding,10/30bps with liquidation",
        "limitations": "post-screen finite hypotheses, not preregistered original candidates; no sign or window optimization; price-only RankIC; daily theoretical fills; fixed survivors; publication assumptions unproven"}
    (out / "account_components_protocol.json").write_text(json.dumps(study, indent=2), encoding="utf-8")
    rows, curves, attributes, comparisons = [], [], [], []
    for split, first, last in [("development", "2023-02-01", "2024-06-29"),
                               ("validation", "2024-07-01", "2024-12-29")]:
        mask = (times >= first) & (times <= last)
        allowed = common.loc[mask]
        for name, score in daily.items():
            sub = score.loc[mask]
            ranks = sub.where(allowed).rank(axis=1)
            original_ranks = daily["current_level"].loc[mask].where(allowed).rank(axis=1)
            pair = allowed & price.loc[mask].notna()
            ic = sub.where(pair).rank(axis=1).corrwith(price.loc[mask].where(pair).rank(axis=1), axis=1)
            comparisons.append({"factor": name, "split": split,
                "mean_rank_correlation_to_current_level": ranks.corrwith(original_ranks, axis=1).mean()})
            for fee in [10, 30]:
                result, positions = simulate_perpetual(sub, price.loc[mask], funding.loc[mask],
                    allowed, cost_bps=fee, details=True)
                ci = bootstrap_mean_interval(result.net)
                rows.append({"factor": name, "split": split, "fee_bps": fee, **metrics(result.net),
                    "ci_low": ci[0], "ci_high": ci[1], "price_rank_ic": ic.mean(),
                    "price_sum": result.price.sum(), "funding_sum": result.funding.sum(),
                    "cost_sum": result.cost.sum(), "median_assets": allowed.sum(axis=1).median(),
                    "days_below10": int((allowed.sum(axis=1) < 10).sum())})
                curves.append(result.reset_index().assign(factor=name, split=split, fee_bps=fee))
                a = positions.groupby("symbol")[["price_contribution", "funding_contribution"]].sum()
                attributes.append(a.reset_index().assign(factor=name, split=split, fee_bps=fee))
                print(name, split, fee, f"return={rows[-1]['total_return']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "account_components.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "account_components_rank_similarity.csv", index=False)
    pd.concat(curves).to_csv(out / "account_components_curves.csv.gz", compression="gzip", index=False)
    pd.concat(attributes).to_csv(out / "account_components_attribution.csv", index=False)
    study["status"] = "completed post-screen diagnostics; no new holdout"
    (out / "account_components_protocol.json").write_text(json.dumps(study, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
