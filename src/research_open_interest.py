"""Finite OI/positioning screen; only reused2023-2024 research data."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd

from crypto_alpha.derivatives import require_funding_complete, simulate_perpetual
from crypto_alpha.metrics import FIELDS, oi_factors, validate_metrics_manifest
from research_derivatives import ROOT, dataset, load_kind
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    plan_path = ROOT / "config/open_interest_study.json"
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    manifest = pd.read_csv(ROOT / "outputs/metrics_downloads.csv")
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    fingerprint = validate_metrics_manifest(manifest, symbols, "2023-01-01", "2024-12-31")
    cache = json.loads((ROOT / "data/derivatives/metrics_full_cache.json").read_text())
    if (cache["source_fingerprint"] != fingerprint or set(cache["symbols"]) != set(symbols) or
            cache["start"] != "2023-01-01" or cache["end"] != "2024-12-31" or
            cache["delays"] != plan["availability_assumptions_minutes"] or
            cache["staleness_minutes"] != plan["max_staleness_after_assumed_availability_minutes"]):
        raise ValueError("Metrics cache is stale or belongs to a different study; rerun audit_metrics --cache")
    for symbol, events in load_kind("fundingRate").groupby("symbol"):
        require_funding_complete(events)
    baseline, price, funding, liquid, _ = dataset()
    future = load_kind("klines")
    quote = future.pivot(columns="symbol", values="quote_volume").reindex(
        index=baseline["carry_7d"].index, columns=price.columns)
    rows, curves = [], []
    out = ROOT / "outputs"
    for delay in plan["availability_assumptions_minutes"]:
        aligned = {}
        for field in FIELDS:
            path = ROOT / f"data/derivatives/metrics_full_{delay}m_{field}.csv.gz"
            aligned[field] = pd.read_csv(path, index_col=0, parse_dates=True).reindex(
                index=quote.index, columns=quote.columns)
        rank_universe = quote.rolling(168, min_periods=168).mean().rank(
            axis=1, ascending=False, method="first").le(40)
        candidates = oi_factors(aligned, baseline["carry_7d"], quote, rank_universe)
        # A matched benchmark uses the same observable metrics availability.
        common = pd.DataFrame(True, index=quote.index, columns=quote.columns)
        for field in FIELDS:
            common &= aligned[field].notna()
        for candidate in candidates.values():
            common &= candidate.notna()
        eligibility = liquid & common.reindex(liquid.index)
        for name, hourly in candidates.items():
            score = hourly.reindex(price.index)
            for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                      ("validation", "2024-07-01", "2024-12-29")]:
                mask = (score.index >= start) & (score.index <= end)
                sub = score.loc[mask]
                allowed = eligibility.loc[mask]
                observed = allowed & sub.notna()
                coverage = observed.sum(axis=1)
                allowed = observed.copy()
                allowed.loc[coverage < 10, :] = False
                result = simulate_perpetual(sub, price.loc[mask], funding.loc[mask], allowed)
                pair = observed & price.loc[mask].notna()
                ic = sub.where(pair).rank(axis=1).corrwith(price.loc[mask].where(pair).rank(axis=1), axis=1)
                m = metrics(result.net)
                ci = bootstrap_mean_interval(result.net)
                rows.append({"factor": name, "assumed_delay_minutes": delay, "split": split,
                    **m, "rank_ic": ic.where(coverage >= 10).mean(),
                    "median_observed_assets": coverage.median(),
                    "days_below10_assets": int((coverage < 10).sum()),
                    "price_sum": result.price.sum(), "funding_sum": result.funding.sum(),
                    "cost_sum": result.cost.sum(), "ci_low": ci[0], "ci_high": ci[1],
                    "p_approx": 0.5 * math.erfc(m["nw_t"] / np.sqrt(2))})
                curves.append(result.reset_index().assign(factor=name, delay_minutes=delay, split=split))
        print(f"Completed {delay}-minute assumed-publication-lag screen", flush=True)
    summary = pd.DataFrame(rows)
    idx = summary.loc[summary.split == "validation"].sort_values("p_approx").index
    p = summary.loc[idx, "p_approx"].to_numpy()
    summary.loc[idx, "q_across14_screens"] = np.minimum.accumulate(
        (p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1].clip(0, 1)
    summary.to_csv(out / "open_interest_search.csv", index=False)
    pd.concat(curves).to_csv(out / "open_interest_curves.csv.gz", compression="gzip", index=False)
    (out / "open_interest_protocol.json").write_text(json.dumps({
        "plan_sha256": plan_hash,
        "source_fingerprint": fingerprint,
        "status": "exploratory; no new holdout; no2026 records used",
        "timing": "10/60minute lag assumptions, not proven historical publication times; max20min staleness after assumed availability",
        "inference": "NW lag7,14day circular block bootstrap2000, BH across14 validation screens",
        "cost": "10bps each traded dollar; daily theoretical fills; winning candidates require hourly capacity tests",
        "limitations": plan["limitations"]
    }, indent=2), encoding="utf-8")
    print(summary.loc[summary.split == "validation"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
