"""Predeclared diagnostics for the seven-day funding-rank candidate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from research_derivatives import ROOT, dataset
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def load(name):
    return pd.read_csv(ROOT / f"data/derivatives/daily_{name}.csv.gz", index_col=0, parse_dates=True)


def neutralize(signal, volume, volatility, eligible):
    result = signal * np.nan
    for t in signal.index:
        valid = eligible.loc[t] & signal.loc[t].notna() & volume.loc[t].notna() & volatility.loc[t].notna()
        if valid.sum() < 10:
            continue
        y = signal.loc[t, valid].rank(pct=True).to_numpy()
        x = np.column_stack([np.ones(valid.sum()), volume.loc[t, valid].rank(pct=True),
                             volatility.loc[t, valid].rank(pct=True)])
        beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        result.loc[t, valid] = y - x @ beta
    return result


def main():
    if not (ROOT / "data/derivatives/daily_carry.csv.gz").exists():
        dataset()
    signal, price, funding, volume, vol = [load(k) for k in ("carry", "price", "funding", "volume", "volatility")]
    eligible = load("eligible").astype(bool)
    residual = neutralize(signal, volume, vol, eligible)
    scenarios = [
        ("baseline10bps", signal, [], 10), ("cost20bps", signal, [], 20),
        ("cost30bps", signal, [], 30),
        ("remove_HBAR_CRV_MANA_posthoc", signal, ["HBARUSDT", "CRVUSDT", "MANAUSDT"], 10),
        ("remove_BTC_ETH", signal, ["BTCUSDT", "ETHUSDT"], 10),
        ("neutral_volume_volatility", residual, [], 10),
    ]
    rows, curves = [], []
    for name, score, excluded, cost in scenarios:
        cols = score.columns.difference(excluded)
        for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                  ("validation", "2024-07-01", "2024-12-29")]:
            mask = (score.index >= start) & (score.index <= end)
            # Keep the original observable top40 mask after exclusion. This
            # tests removing exposure without backfilling replacement assets.
            r = simulate_perpetual(score.loc[mask, cols], price.loc[mask, cols],
                                   funding.loc[mask, cols], eligible.loc[mask, cols], cost_bps=cost)
            ci = bootstrap_mean_interval(r.net)
            rows.append({"scenario": name, "split": split, **metrics(r.net),
                         "price_sum": r.price.sum(), "funding_sum": r.funding.sum(),
                         "cost_sum": r.cost.sum(), "ci_low": ci[0], "ci_high": ci[1]})
            curves.append(r.reset_index().assign(scenario=name, split=split))
    pd.DataFrame(rows).to_csv(ROOT / "outputs/funding_stress.csv", index=False)
    pd.concat(curves).to_csv(ROOT / "outputs/funding_stress_curves.csv.gz", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
