"""Equal-base-unit long spot / short perpetual carry diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_factors import load_cached_archives
from crypto_alpha.derivatives import funding_cashflows
from research_derivatives import load_kind
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval

ROOT = Path(__file__).resolve().parents[1]


def simulate_hedge(spot_open, future_open, long_funding, signal, eligible,
                   start, end, selection="top10", cost_bps=10, policy="partial"):
    days = signal.index[(signal.index >= start) & (signal.index <= end)]
    nav = 1.0
    previous_q = np.zeros(len(signal.columns))
    rows = []
    for i, t in enumerate(days):
        sp = spot_open.loc[t + pd.Timedelta(hours=1)].to_numpy()
        fp = future_open.loc[t + pd.Timedelta(hours=1)].to_numpy()
        sx = spot_open.loc[t + pd.Timedelta(hours=25)].to_numpy()
        fx = future_open.loc[t + pd.Timedelta(hours=25)].to_numpy()
        forecast = signal.loc[t].where(eligible.loc[t]).dropna()
        forecast = forecast.loc[forecast > 0]
        if selection == "top10":
            forecast = forecast.nlargest(10)
        allocation = pd.Series(0.0, index=signal.columns)
        if len(forecast):
            allocation.loc[forecast.index] = 1 / len(forecast)
        target_gross = 0.75 if policy in ("buffered", "partial75") else 1.0
        desired = allocation.to_numpy() * nav * target_gross / (sp + fp)
        desired = np.nan_to_num(desired)
        # Equal quantities on both legs preserve underlying delta cancellation.
        if policy == "buffered":
            # Keep existing quantity inside a +/-25% target band; reserve
            # headroom (target gross .75, hard cap1) to avoid constant resizing.
            band = 0.25 * np.abs(desired)
            trade = np.abs(desired - previous_q) > band
            q = np.where(trade, desired, previous_q)
        else:
            q = 0.75 * previous_q + 0.25 * desired
        permitted = eligible.loc[t].to_numpy() & signal.loc[t].notna().to_numpy()
        q[~permitted] = 0
        held = np.abs(q) > 1e-12
        funding = long_funding.loc[t].to_numpy()
        if np.any(held & (~np.isfinite(sp + fp + sx + fx + funding))):
            raise ValueError(f"Missing held paired observations at {t}")
        sp, fp, sx, fx, funding = [np.nan_to_num(x) for x in (sp, fp, sx, fx, funding)]
        gross = np.abs(q) @ (sp + fp)
        if gross > nav:
            q *= nav / gross
        turnover = np.abs(q - previous_q) @ (sp + fp)
        fees = turnover * cost_bps / 1e4
        price_pnl = float(q @ ((sx - sp) - (fx - fp)))
        funding_pnl = float((-q * fp) @ funding)
        if i == len(days) - 1:
            fees += np.abs(q) @ (sx + fx) * cost_bps / 1e4
        old_nav = nav
        nav += price_pnl + funding_pnl - fees
        if nav <= 0:
            raise ValueError("Insolvent hedge")
        rows.append((t, nav, price_pnl / old_nav, funding_pnl / old_nav,
                     fees / old_nav, nav / old_nav - 1, turnover / old_nav))
        previous_q = q
    return pd.DataFrame(rows, columns=["timestamp", "nav", "price", "funding", "cost", "net", "turnover"]).set_index("timestamp")


def main():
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
    liquidity = wide(future, "quote_volume").rolling(168).mean()
    eligible = (liquidity.rank(axis=1, ascending=False, method="first").le(40)
                & normalized.notna() & wide(spot, "close").notna()).loc[times]
    records, curves = [], []
    for selection in ["all_positive", "top10"]:
        for cost in [10, 30]:
            for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                      ("validation", "2024-07-01", "2024-12-29")]:
                result = simulate_hedge(sp, fp, funding, signal, eligible, start, end, selection, cost)
                ci = bootstrap_mean_interval(result.net)
                records.append({"selection": selection, "cost_bps": cost, "split": split,
                    **metrics(result.net), "price_sum": result.price.sum(),
                    "funding_sum": result.funding.sum(), "cost_sum": result.cost.sum(),
                    "ci_low": ci[0], "ci_high": ci[1]})
                curves.append(result.reset_index().assign(selection=selection, cost_bps=cost, split=split))
    pd.DataFrame(records).to_csv(ROOT / "outputs/hedged_carry.csv", index=False)
    pd.concat(curves).to_csv(ROOT / "outputs/hedged_carry_curves.csv.gz", index=False)
    (ROOT / "outputs/hedged_carry_protocol.json").write_text(json.dumps({
        "direction": "long spot, short perpetual, exactly equal base quantities per coin",
        "selection": "positive past7d settled funding per hour, all/top10 in futures volume top40",
        "capital": "gross<=1, approximately half spot and half futures collateral/cash; cash interest zero",
        "execution": "signal close hour00, daily01 open, 25% partial quantity adjustment, terminal close",
        "cost": "10/30bps on both legs, each entry/adjustment/exit",
        "limitations": "hourly mark proxy; fixed universe; reused validation; no margin/liquidation, operational/exchange risk model",
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
