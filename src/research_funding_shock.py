"""Finite post-screen funding-shock hypotheses on the already-used history."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from crypto_alpha.spanning import spanning_alpha
from replay_funding_capacity import load_inputs
from research_derivatives import ROOT
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    out = ROOT / "outputs"
    plan = {"status": "running", "type": "post-screen exploratory; reused2023-2024 only",
        "mechanism": "unexpected funding rise may indicate crowded new longs and subsequent deleveraging",
        "scores": {"carry_7d": "negative mean normalized settled funding over168h",
                   "funding_shock_1d": "negative(last24h mean minus prior168h mean)",
                   "funding_shock_7d": "negative(last168h mean minus prior720h mean)"},
        "cost_bps": [10, 30], "portfolio": "original top40/25% partial/gross1/net0 and actual event funding",
        "warning": "windows and signs are economic hypotheses chosen after prior research; no new holdout or significance claim"}
    path = out / "funding_shock_protocol.json"
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    inputs, audit = load_inputs("2023-01", "2024-12")
    if audit.unverified_gaps.sum():
        raise ValueError("Unverified historical funding")
    op, _, _, qv, cash, _, _ = inputs
    # Event rates were normalized by their declared settlement interval in the
    # same loader that computes the existing carry factor. Rebuild that series
    # from archived events so every shock uses already-settled information.
    from research_derivatives import load_kind
    events = load_kind("fundingRate")
    grid = op.index
    normalized = pd.DataFrame(index=grid, columns=op.columns, dtype=float)
    for symbol in op.columns:
        event = events.loc[events.symbol == symbol]
        normalized[symbol] = (event.last_funding_rate / event.funding_interval_hours).reindex(
            grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1), method="ffill",
            tolerance=pd.Timedelta(hours=12)).to_numpy()
    last24 = normalized.rolling(24, min_periods=24).mean()
    last168 = normalized.rolling(168, min_periods=168).mean()
    prior168 = normalized.shift(24).rolling(168, min_periods=168).mean()
    prior720 = normalized.shift(168).rolling(720, min_periods=720).mean()
    signals = {"carry_7d": -last168, "funding_shock_1d": -(last24 - prior168),
               "funding_shock_7d": -(last168 - prior720)}
    times = grid[grid.hour == 0]
    daily = {name: score.reindex(times) for name, score in signals.items()}
    liquid = qv.rolling(168, min_periods=168).mean().rank(axis=1, ascending=False,
        method="first").le(40).reindex(times)
    common = liquid & op.reindex(times).notna()
    for frame in daily.values():
        common &= frame.notna()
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
    pd.DataFrame(rows).to_csv(out / "funding_shock.csv", index=False)
    incremental = []
    for name in ("funding_shock_1d", "funding_shock_7d"):
        for split in ("development", "validation"):
            candidate, control = returns[(name, split, 10)], returns[("carry_7d", split, 10)]
            delta = candidate - control
            ci = bootstrap_mean_interval(delta)
            incremental.append({"factor": name, "split": split,
                **spanning_alpha(candidate, control), "excess_mean_daily": delta.mean(),
                "excess_nw_t": metrics(delta)["nw_t"], "excess_ci_low": ci[0], "excess_ci_high": ci[1]})
    pd.DataFrame(incremental).to_csv(out / "funding_shock_incremental.csv", index=False)
    plan["status"] = "completed"
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
