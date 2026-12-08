"""Post-selection capacity/cost checks for account crowding and matched carry.

Only reused2023-2024. The60min assumption is checked, not optimized. No2026
source data is loaded and no order is submitted to any exchange.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from crypto_alpha.execution import hourly_replay
from crypto_alpha.metrics import FIELDS, oi_factors, validate_metrics_manifest
from replay_funding_capacity import load_inputs, summarize
from research_derivatives import ROOT
from search_factors import metrics


def prepare_inputs():
    out = ROOT / "outputs"
    plan_bytes = (ROOT / "config/open_interest_study.json").read_bytes()
    plan = json.loads(plan_bytes)
    protocol = json.loads((out / "open_interest_protocol.json").read_text())
    if hashlib.sha256(plan_bytes).hexdigest() != protocol["plan_sha256"]:
        raise ValueError("Study plan changed after screen")
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    fingerprint = validate_metrics_manifest(pd.read_csv(out / "metrics_downloads.csv"),
        symbols, "2023-01-01", "2024-12-31")
    cache = json.loads((ROOT / "data/derivatives/metrics_full_cache.json").read_text())
    if (fingerprint != cache["source_fingerprint"] or fingerprint != protocol["source_fingerprint"] or
            set(cache["symbols"]) != set(symbols) or cache["start"] != "2023-01-01" or
            cache["end"] != "2024-12-31" or cache["delays"] != plan["availability_assumptions_minutes"] or
            cache["staleness_minutes"] != plan["max_staleness_after_assumed_availability_minutes"]):
        raise ValueError("Stale or mismatched metrics cache")
    inputs, audit = load_inputs("2023-01", "2024-12")
    audit.to_csv(out / "oi_hourly_source_audit.csv", index=False)
    op, cl, bv, qv, cash, carry, liquid = inputs
    delay = 60
    aligned = {field: pd.read_csv(ROOT / f"data/derivatives/metrics_full_{delay}m_{field}.csv.gz",
                   index_col=0, parse_dates=True).reindex(index=qv.index, columns=qv.columns)
               for field in FIELDS}
    rank_universe = qv.rolling(168, min_periods=168).mean().rank(
        axis=1, ascending=False, method="first").le(40)
    # Only day00 observations are used. Sparse carry therefore reproduces the
    # screen's day00 interaction and complete-case coverage without filling.
    candidates = oi_factors(aligned, carry.reindex(qv.index), qv, rank_universe)
    common = pd.DataFrame(True, index=qv.index, columns=qv.columns)
    for frame in [*aligned.values(), *candidates.values()]:
        common &= frame.notna()
    eligible = liquid & common.reindex(liquid.index)
    eligible.loc[eligible.sum(axis=1) < 10, :] = False
    return inputs, candidates, eligible, protocol, fingerprint


def main():
    out = ROOT / "outputs"
    inputs, candidates, eligible, protocol, fingerprint = prepare_inputs()
    op, cl, bv, qv, cash, carry, liquid = inputs
    delay = 60
    screen = pd.read_csv(out / "open_interest_curves.csv.gz", parse_dates=["timestamp"])
    price = (op.shift(-25) / op.shift(-1) - 1).reindex(carry.index)
    # Per-unit funding cash is assigned to [01h,next01h), then entry-normalized.
    day_key = cash.index - pd.Timedelta(hours=1)
    payment = cash.groupby(day_key.floor("D")).sum(min_count=1).reindex(carry.index)
    payment = payment / op.shift(-1).reindex(carry.index)
    rows, daily_rows, contributions = [], [], []
    for name in ["carry_control", "accounts_crowding_contra"]:
        score = candidates[name].reindex(carry.index)
        for split, first, last in [("development", "2023-02-01", "2024-06-29"),
                                    ("validation", "2024-07-01", "2024-12-29")]:
            mask = (score.index >= first) & (score.index <= last)
            for fee in [10, 30]:
                theoretical, positions = simulate_perpetual(score.loc[mask], price.loc[mask],
                    payment.loc[mask], eligible.loc[mask], cost_bps=fee, details=True)
                if fee == 10:
                    previous = screen.loc[(screen.factor == name) & (screen.split == split) &
                        (screen.delay_minutes == delay)].set_index("timestamp").net
                    if not previous.index.equals(theoretical.index) or not np.allclose(
                            previous, theoretical.net, rtol=0, atol=1e-12):
                        raise ValueError("Replay inputs do not reproduce the matched daily screen")
                daily_rows.append({"factor": name, "split": split, "fee_bps": fee,
                                   **metrics(theoretical.net)})
                attribution = positions.groupby("symbol")[["price_contribution", "funding_contribution"]].sum()
                contributions.append(attribution.reset_index().assign(factor=name, split=split, fee_bps=fee))
                start = pd.Timestamp(first, tz="UTC") + pd.Timedelta(hours=1)
                liquidation = pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1, hours=1)
                end = min(liquidation + pd.Timedelta(hours=48), op.index.max())
                result = hourly_replay(op.loc[:end], cl.loc[:end], bv.loc[:end], qv.loc[:end],
                    cash.loc[:end], score, eligible, start=start, liquidation_start=liquidation,
                    initial_capital=1_000_000, participation=0.01, fee_bps=fee)
                row = {"factor": name, "split": split, "fee_bps": fee,
                       "assumed_delay_minutes": delay, **summarize(result, 1_000_000)}
                rows.append(row)
                stem = f"oi_hourly_{name}_{split}_{fee}bps"
                result.ledger.to_csv(out / f"{stem}.csv.gz", compression="gzip")
                result.fills.to_csv(out / f"{stem}_fills.csv.gz", compression="gzip", index=False)
                result.orders.to_csv(out / f"{stem}_orders.csv.gz", compression="gzip", index=False)
                result.residual_units.to_csv(out / f"{stem}_residual.csv")
                print(name, split, fee, f"return={row['total_return']:.4f}",
                      f"closed={row['terminal_closed']}", flush=True)
    pd.DataFrame(rows).to_csv(out / "oi_hourly_results.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(out / "oi_daily_cost_stress.csv", index=False)
    pd.concat(contributions).to_csv(out / "oi_attribution.csv", index=False)
    (out / "oi_hourly_protocol.json").write_text(json.dumps({
        "status": "completed post-selection diagnostics; no new holdout",
        "source_fingerprint": fingerprint, "study_plan_sha256": protocol["plan_sha256"],
        "choice": "account crowding chosen after screen for positive returns in both splits; compare matched carry;60min assumed availability, not optimized",
        "daily_reconciliation": "all four10bps daily curves reproduced to1e-12 before hourly replay",
        "scenarios": "1m USDT capital,1% prior/realized hourly quote-volume caps,10/30bps; all two factors/two splits retained",
        "execution": "same hourly ledger as funding capacity study; funding on pre-fill units; VWAP fill at hour close; residual liquidation positions disclosed",
        "limitations": "reused2023-2024; publication times assumed; fixed survivors; no margin/liquidation or order-book impact model; per-asset attribution before fees and arithmetic, not compounded"
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
