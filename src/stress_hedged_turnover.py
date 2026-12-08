"""Finite cost-mechanism check; no new holdout evaluation."""
from __future__ import annotations

import pandas as pd

from crypto_alpha.derivatives import funding_cashflows
from research_derivatives import ROOT, load_kind
from research_hedged_carry import simulate_hedge
from search_factors import metrics


def main():
    # Reuse the already audited local wide cache where available; only opens
    # and settled events are read here, with identical historical split rules.
    from analyze_factors import load_cached_archives
    future = load_kind("klines")
    marks = load_kind("markPriceKlines")
    events = load_kind("fundingRate")
    spot = load_cached_archives(ROOT / "data")
    grid = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    columns = sorted(set(future.symbol) & set(spot.symbol) & set(events.symbol))
    def wide(frame, col):
        return frame.pivot(columns="symbol", values=col).reindex(index=grid, columns=columns)
    sp, fp, mark = wide(spot, "open"), wide(future, "open"), wide(marks, "open")
    times = grid[grid.hour == 0]
    normalized = pd.DataFrame(index=grid, columns=columns, dtype=float)
    funding = pd.DataFrame(index=times, columns=columns, dtype=float)
    for symbol in columns:
        event = events.loc[events.symbol == symbol]
        normalized[symbol] = (event.last_funding_rate / event.funding_interval_hours).reindex(
            grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1), method="ffill",
            tolerance=pd.Timedelta(hours=12)).to_numpy()
        funding[symbol] = funding_cashflows(event, mark[symbol], fp[symbol].shift(-1).loc[times], times)
    signal = normalized.rolling(168, min_periods=168).mean().loc[times]
    eligible = (wide(future, "quote_volume").rolling(168).mean().rank(axis=1, ascending=False,
                method="first").le(40) & normalized.notna() & wide(spot, "close").notna()).loc[times]
    rows = []
    for policy in ["partial", "partial75", "buffered"]:
        for cost in [10, 30]:
            for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                      ("validation", "2024-07-01", "2024-12-29")]:
                result = simulate_hedge(sp, fp, funding, signal, eligible, start, end,
                                        selection="all_positive", cost_bps=cost, policy=policy)
                rows.append({"policy": policy, "cost_bps": cost, "split": split,
                             **metrics(result.net), "price_sum": result.price.sum(),
                             "funding_sum": result.funding.sum(), "cost_sum": result.cost.sum(),
                             "mean_turnover": result.turnover.mean()})
    pd.DataFrame(rows).to_csv(ROOT / "outputs/hedged_turnover.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
