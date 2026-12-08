"""Post-screen OI growth times aggressive futures flow, using verified kline fields."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from crypto_alpha.spanning import spanning_alpha
from replay_open_interest import prepare_inputs
from research_derivatives import ROOT, load_kind
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    out = ROOT / "outputs"
    protocol = {"status": "running", "type": "post-screen exploratory; reused2023-2024 only",
        "mechanism": "rising OI with aggressive net buying may represent crowded new longs; rising OI with aggressive selling may represent crowded new shorts",
        "scores": {"oi_flow_1d": "-positive(log OI 24h growth) times completed24h taker buy imbalance",
                   "oi_flow_7d": "-positive(log OI 168h growth) times completed168h taker buy imbalance"},
        "flow": "2*taker_buy_quote_volume/quote_volume-1, rolled mean on exact hourly grid",
        "timing": "60min assumed OI availability, completed hourly futures bars, same top40 matched data mask",
        "fees_bps": [10, 30],
        "warning": "post-screen fixed formula and signs; no new holdout; no causal or statistical discovery claim"}
    path = out / "oi_aggressive_flow_protocol.json"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    inputs, candidates, eligible, original, fingerprint = prepare_inputs()
    op, _, _, quote, cash, carry, _ = inputs
    raw = load_kind("klines")
    buy = raw.pivot(columns="symbol", values="taker_buy_quote_volume").reindex(
        index=quote.index, columns=quote.columns)
    pressure = 2 * buy / quote.where(quote > 0) - 1
    oi = pd.read_csv(ROOT / "data/derivatives/metrics_full_60m_sum_open_interest.csv.gz",
        index_col=0, parse_dates=True).reindex(index=quote.index, columns=quote.columns)
    growth1 = np.log(oi / oi.shift(24)).clip(lower=0)
    growth7 = np.log(oi / oi.shift(168)).clip(lower=0)
    signals = {"carry_control": candidates["carry_control"],
        "oi_flow_1d": -growth1 * pressure.rolling(24, min_periods=24).mean(),
        "oi_flow_7d": -growth7 * pressure.rolling(168, min_periods=168).mean()}
    times = carry.index
    daily = {name: score.reindex(times) for name, score in signals.items()}
    common = eligible.copy()
    for score in daily.values():
        common &= score.replace([np.inf, -np.inf], np.nan).notna()
    common.loc[common.sum(axis=1) < 10, :] = False
    price = (op.shift(-25) / op.shift(-1) - 1).reindex(times)
    funding = cash.groupby((cash.index - pd.Timedelta(hours=1)).floor("D")).sum(min_count=1).reindex(times)
    funding /= op.shift(-1).reindex(times)
    rows, returns = [], {}
    for name, score in daily.items():
        for split, first, last in [("development", "2023-02-01", "2024-06-29"),
                                   ("validation", "2024-07-01", "2024-12-29")]:
            mask = (times >= first) & (times <= last)
            for fee in (10, 30):
                result = simulate_perpetual(score.loc[mask], price.loc[mask], funding.loc[mask],
                    common.loc[mask], cost_bps=fee)
                returns[(name, split, fee)] = result.net
                ci = bootstrap_mean_interval(result.net)
                rows.append({"factor": name, "split": split, "fee_bps": fee,
                    **metrics(result.net), "ci_low": ci[0], "ci_high": ci[1],
                    "median_assets": common.loc[mask].sum(axis=1).median()})
                print(name, split, fee, f"return={rows[-1]['total_return']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "oi_aggressive_flow.csv", index=False)
    incremental = []
    for name in ("oi_flow_1d", "oi_flow_7d"):
        for split in ("development", "validation"):
            candidate, control = returns[(name, split, 10)], returns[("carry_control", split, 10)]
            delta = candidate - control
            ci = bootstrap_mean_interval(delta)
            incremental.append({"factor": name, "split": split,
                **spanning_alpha(candidate, control), "excess_mean_daily": delta.mean(),
                "excess_nw_t": metrics(delta)["nw_t"], "excess_ci_low": ci[0], "excess_ci_high": ci[1]})
    pd.DataFrame(incremental).to_csv(out / "oi_aggressive_flow_incremental.csv", index=False)
    protocol.update({"status": "completed", "source_fingerprint": fingerprint,
                     "original_study_plan_sha256": original["plan_sha256"]})
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
