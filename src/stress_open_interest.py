"""Fixed post-screen risk-score and development-contributor diagnostics."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from crypto_alpha.cross_section import residualize_ranks
from crypto_alpha.derivatives import simulate_perpetual
from replay_open_interest import prepare_inputs
from research_derivatives import ROOT
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    out = ROOT / "outputs"
    inputs, candidates, eligible, protocol, fingerprint = prepare_inputs()
    op, close, _, quote, cash, carry, _ = inputs
    times = carry.index
    volume = quote.rolling(168, min_periods=168).mean().reindex(times)
    volatility = close.pct_change(fill_method=None).rolling(168, min_periods=168).std().reindex(times)
    price = (op.shift(-25) / op.shift(-1) - 1).reindex(times)
    funding = cash.groupby((cash.index - pd.Timedelta(hours=1)).floor("D")).sum(min_count=1).reindex(times)
    funding /= op.shift(-1).reindex(times)
    # Shared control availability, no realized-outcome eligibility filter.
    allowed = eligible & volume.notna() & volatility.notna() & carry.notna()
    allowed.loc[allowed.sum(axis=1) < 10, :] = False
    names = ["carry_control", "accounts_crowding_contra"]
    attribution = pd.read_csv(out / "oi_attribution.csv")
    exclusions = {}
    for name in names:
        past = attribution.loc[(attribution.factor == name) & (attribution.split == "development") &
                                (attribution.fee_bps == 10)].set_index("symbol")
        exclusions[name] = (past.price_contribution + past.funding_contribution).nlargest(3).index.tolist()
    frozen = {"status": "post-selection diagnostics fixed before these evaluations; no new holdout",
        "source_fingerprint": fingerprint, "study_plan_sha256": protocol["plan_sha256"],
        "timing": "60min assumed availability; same common mask plus backward control availability",
        "scenarios": ["raw_matched", "residual_volume_volatility", "residual_volume_volatility_carry (crowding only)",
                      "remove_development_top3"],
        "development_top3_prefee": exclusions, "fees_bps": [10, 30],
        "controls": "same-date cross-sectional percentile ranks: trailing168h quote turnover, trailing168h hourly return volatility, settled7d funding carry; intercept; OLS residual re-ranked by existing portfolio engine",
        "limitations": "post-screen choice; reused periods; score controls do not enforce portfolio exposure neutrality; top3 removal is hindsight for development and uses no validation contributions; no replacement assets; daily theoretical fills"}
    (out / "oi_risk_protocol.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    rows, curves = [], []
    for name in names:
        raw = candidates[name].reindex(times)
        controls = {"volume": volume, "volatility": volatility}
        scenarios = [("raw_matched", raw, []),
                     ("residual_volume_volatility", residualize_ranks(raw, controls, allowed), []),
                     ("remove_development_top3", raw, exclusions[name])]
        if name == "accounts_crowding_contra":
            scenarios.append(("residual_volume_volatility_carry",
                residualize_ranks(raw, {**controls, "carry": carry}, allowed), []))
        for scenario, score, removed in scenarios:
            cols = score.columns.difference(removed)
            use = allowed[cols].copy()
            use.loc[use.sum(axis=1) < 10, :] = False
            for split, first, last in [("development", "2023-02-01", "2024-06-29"),
                                       ("validation", "2024-07-01", "2024-12-29")]:
                mask = (score.index >= first) & (score.index <= last)
                for fee in [10, 30]:
                    result = simulate_perpetual(score.loc[mask, cols], price.loc[mask, cols],
                        funding.loc[mask, cols], use.loc[mask], cost_bps=fee)
                    ci = bootstrap_mean_interval(result.net)
                    rows.append({"factor": name, "scenario": scenario, "split": split,
                        "fee_bps": fee, **metrics(result.net), "ci_low": ci[0], "ci_high": ci[1],
                        "price_sum": result.price.sum(), "funding_sum": result.funding.sum(),
                        "cost_sum": result.cost.sum()})
                    curves.append(result.reset_index().assign(factor=name, scenario=scenario, split=split, fee_bps=fee))
                    print(name, scenario, split, fee, f"return={rows[-1]['total_return']:.4f}", flush=True)
                    if scenario == "raw_matched" and fee == 10:
                        original = pd.read_csv(out / "open_interest_curves.csv.gz", parse_dates=["timestamp"])
                        expected = original.loc[(original.factor == name) & (original.split == split) &
                                                (original.delay_minutes == 60)].set_index("timestamp").net
                        if not expected.index.equals(result.index) or not np.allclose(expected, result.net, rtol=0, atol=1e-12):
                            raise ValueError("Risk-control availability changed the matched sample; inspect before comparison")
    pd.DataFrame(rows).to_csv(out / "oi_risk_stress.csv", index=False)
    pd.concat(curves).to_csv(out / "oi_risk_curves.csv.gz", compression="gzip", index=False)
    frozen["status"] = "completed post-selection diagnostics; no new holdout"
    (out / "oi_risk_protocol.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
