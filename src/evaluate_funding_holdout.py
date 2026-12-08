"""One frozen 2026 evaluation; do not tune rules against its results."""
from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd

from crypto_alpha.derivatives import find_funding_gaps, funding_cashflows, simulate_perpetual
from research_derivatives import ROOT, load_kind
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-unverified-funding", action="store_true",
                        help="Write separate provisional results; never overwrite the frozen snapshot")
    args = parser.parse_args()
    protocol_path = ROOT / "config/funding_holdout_2026.json"
    digest = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    protocol = json.loads(protocol_path.read_text())
    print("Loading frozen-sample archives", flush=True)
    future = load_kind("klines", "2025-12", "2026-11")
    marks = load_kind("markPriceKlines", "2025-12", "2026-11")
    events = load_kind("fundingRate", "2025-12", "2026-11")
    grid = pd.date_range("2025-12-01", "2026-11-30 23:00", freq="h", tz="UTC")
    symbols = sorted(set(future.symbol) & set(marks.symbol) & set(events.symbol))
    def wide(frame, col):
        return frame.pivot(columns="symbol", values=col).reindex(index=grid, columns=symbols)
    op, mark, quote = wide(future, "open"), wide(marks, "open"), wide(future, "quote_volume")
    times = grid[grid.hour == 0]
    latest = pd.DataFrame(index=grid, columns=symbols, dtype=float)
    payments = pd.DataFrame(index=times, columns=symbols, dtype=float)
    gap_rows = []
    unresolved = []
    for symbol in symbols:
        event = events.loc[events.symbol == symbol]
        gaps = find_funding_gaps(event)
        if len(gaps):
            unresolved.extend(gaps.assign(symbol=symbol).astype(str).to_dict(orient="records"))
            if not args.allow_unverified_funding:
                raise ValueError(f"Unverified funding gaps for {symbol}; source repair required. Explicit provisional replay uses --allow-unverified-funding")
        latest[symbol] = (event.last_funding_rate / event.funding_interval_hours).reindex(
            grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1), method="ffill",
            tolerance=pd.Timedelta(hours=12)).to_numpy()
        payments[symbol] = funding_cashflows(event, mark[symbol], op[symbol].shift(-1).loc[times], times)
        gap_rows.append({"symbol": symbol, "events": len(event),
                         "max_gap_hours": event.index.to_series().diff().max() / pd.Timedelta(hours=1)})
    signal = -latest.rolling(168, min_periods=168).mean().loc[times]
    eligible = (quote.rolling(168, min_periods=168).mean().rank(axis=1, ascending=False,
                method="first").le(40) & latest.notna() & op.notna()).loc[times]
    price = (op.shift(-25) / op.shift(-1) - 1).loc[times]
    mask = (times >= protocol["test_start"]) & (times <= protocol["test_end_signal"])
    rows, curves, contributions, months = [], [], [], []
    for cost in [protocol["cost_bps"], protocol["stress_cost_bps"]]:
        result, positions = simulate_perpetual(signal.loc[mask], price.loc[mask], payments.loc[mask],
                                               eligible.loc[mask], cost_bps=cost, details=True)
        ci = bootstrap_mean_interval(result.net)
        rows.append({"cost_bps": cost, **metrics(result.net),
                     "ci_low": ci[0], "ci_high": ci[1],
                     "price_sum": result.price.sum(), "funding_sum": result.funding.sum(),
                     "cost_sum": result.cost.sum(), "mean_turnover": result.turnover.mean()})
        curves.append(result.reset_index().assign(cost_bps=cost))
        contributions.append(positions.groupby("symbol")[["price_contribution", "funding_contribution"]]
                             .sum().reset_index().assign(cost_bps=cost))
        for month, sub in result.groupby(result.index.strftime("%Y-%m")):
            months.append({"month": month, "cost_bps": cost, **metrics(sub.net)})
    summary = pd.DataFrame(rows)
    baseline, stressed = summary.iloc[0], summary.iloc[1]
    accepted = bool(not unresolved and baseline.total_return > 0 and baseline.nw_t > 1.96 and
                    baseline.ci_low > 0 and stressed.total_return > 0)
    record = {"protocol_sha256": digest, "evaluated_date": "2026-12-03",
              "status": "holdout_consumed", "acceptance_passed": accepted,
              "data_quality": "unverified_funding_gaps" if unresolved else "interval_checks_passed",
              "unresolved_funding_events": unresolved,
              "symbols_with_data": symbols, "days": int(mask.sum()),
              "note": "After this run the sample is consumed; do not optimize against it."}
    out = ROOT / "outputs"
    stem = "funding_holdout2026_provisional" if args.allow_unverified_funding else "funding_holdout2026"
    summary.to_csv(out / f"{stem}.csv", index=False)
    pd.concat(curves).to_csv(out / f"{stem}_curves.csv.gz", index=False)
    pd.concat(contributions).to_csv(out / f"{stem}_contributions.csv", index=False)
    pd.DataFrame(months).to_csv(out / f"{stem}_months.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(out / f"{stem}_audit.csv", index=False)
    (out / f"{stem}_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
