"""Hourly funding-strategy execution diagnostic on already-consumed periods."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from crypto_alpha.derivatives import find_funding_gaps
from crypto_alpha.execution import hourly_replay
from research_derivatives import ROOT, load_kind
from search_factors import metrics


def load_inputs(start_month, end_month, allow_unverified_funding=False):
    future = load_kind("klines", start_month, end_month)
    marks = load_kind("markPriceKlines", start_month, end_month)
    events = load_kind("fundingRate", start_month, end_month)
    grid = pd.date_range(f"{start_month}-01", pd.Period(end_month).end_time.floor("h"), freq="h", tz="UTC")
    symbols = sorted(set(future.symbol) & set(marks.symbol) & set(events.symbol))
    def wide(frame, col):
        return frame.pivot(columns="symbol", values=col).reindex(index=grid, columns=symbols)
    op, cl, bv, qv = [wide(future, k) for k in ["open", "close", "volume", "quote_volume"]]
    mark_op = wide(marks, "open")
    cash = pd.DataFrame(0.0, index=grid, columns=symbols)
    latest = pd.DataFrame(index=grid, columns=symbols, dtype=float)
    audits = []
    for symbol in symbols:
        event = events.loc[events.symbol == symbol]
        event_hour = event.index.floor("h")
        mark = mark_op[symbol].reindex(event_hour)
        tradable_event = op[symbol].reindex(event_hour).notna().to_numpy()
        if mark.loc[tradable_event].isna().any():
            raise ValueError(f"Missing event marks: {symbol}")
        # Funding on a pre-listing event cannot affect any held unit. In other
        # cases a missing held bar will be a hard ledger error, not zero P&L.
        event_cash = pd.Series(-event.last_funding_rate.to_numpy() * mark.to_numpy(), index=event_hour)
        cash[symbol] = event_cash.groupby(level=0).sum(min_count=1).reindex(grid, fill_value=0)
        latest[symbol] = (event.last_funding_rate / event.funding_interval_hours).reindex(
            grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1), method="ffill",
            tolerance=pd.Timedelta(hours=12)).to_numpy()
        gap = event.index.to_series().diff() / pd.Timedelta(hours=1)
        unverified = find_funding_gaps(event)
        # Audit unusually long event gaps; do not infer missing events are zero.
        audits.append({"symbol": symbol, "events": len(event), "max_gap_hours": gap.max(),
                       "gaps_over12h": int((gap > 12).sum()), "unverified_gaps": len(unverified)})
    if any(row["unverified_gaps"] for row in audits) and not allow_unverified_funding:
        pd.DataFrame(audits).to_csv(ROOT / "outputs/hourly_funding_integrity_failure.csv", index=False)
        raise ValueError("Unverified funding gaps; cross-check sources first. Provisional diagnostics require --allow-unverified-funding")
    days = grid[grid.hour == 0]
    score = -latest.rolling(168, min_periods=168).mean().loc[days]
    eligible = (qv.rolling(168, min_periods=168).mean().rank(axis=1, ascending=False,
        method="first").le(40) & latest.notna() & cl.notna()).loc[days]
    return (op, cl, bv, qv, cash, score, eligible), pd.DataFrame(audits)


def summarize(result, capital):
    ledger = result.ledger
    daily_equity = ledger.equity.resample("D").last().dropna()
    daily_returns = daily_equity.pct_change(fill_method=None)
    daily_returns.iloc[0] = daily_equity.iloc[0] / capital - 1
    m = metrics(daily_returns)
    # Headline drawdown uses hourly NAV, including the initial cash baseline.
    m["max_drawdown"] = float((ledger.equity / ledger.equity.cummax().clip(lower=capital) - 1).min())
    m["total_return"] = float(ledger.equity.iloc[-1] / capital - 1)
    return {**m, "max_gross": ledger.gross.max(), "max_abs_net": ledger.net.abs().max(),
            "price_pnl_usdt": ledger.price_pnl.sum(), "funding_pnl_usdt": ledger.funding_pnl.sum(),
            "fees_usdt": ledger.fee.sum(), "slippage_usdt": ledger.slippage.sum(),
            "fill_count": len(result.fills),
            "max_realized_participation": result.fills.bar_participation.max(),
            "median_fill_delay_hours": result.fills.delay_hours.median(),
            "p95_fill_delay_hours": result.fills.delay_hours.quantile(0.95),
            "cancelled_notional_usdt": result.orders.cancelled_notional.sum(),
            "terminal_closed": bool(result.residual_units.abs().max() < 1e-12),
            "terminal_gross": ledger.gross.iloc[-1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-unverified-funding", action="store_true",
                        help="Permit explicitly provisional diagnostics; not validated returns")
    parser.add_argument("--spread-bps", type=float, default=0.0,
                        help="Full bid/ask spread stress; half charged on each fill")
    parser.add_argument("--impact-eta", type=float, default=0.0,
                        help="Uncalibrated impact multiplier on prior-bar volatility times sqrt(participation)")
    args = parser.parse_args()
    out = ROOT / "outputs"
    stress_suffix = (f"_spread{args.spread_bps:g}_eta{args.impact_eta:g}"
                     if args.spread_bps or args.impact_eta else "")
    rows = []
    for label, start_month, end_month, splits in [
        ("research", "2023-01", "2024-12", [("development", "2023-02-01", "2024-06-29"),
         ("validation", "2024-07-01", "2024-12-29")]),
        ("consumed_test", "2025-12", "2026-11", [("2026", "2026-01-01", "2026-11-29")]),
    ]:
        inputs, audit = load_inputs(start_month, end_month, args.allow_unverified_funding)
        audit.to_csv(out / f"hourly_replay_{label}_data_audit.csv", index=False)
        for split, start_day, last_day in splits:
            start = pd.Timestamp(start_day, tz="UTC") + pd.Timedelta(hours=1)
            liquidation = pd.Timestamp(last_day, tz="UTC") + pd.Timedelta(days=1, hours=1)
            # At most48h to drain using actual available bars; residuals stay
            # explicitly open at data end, never assigned a free closing fill.
            end = min(liquidation + pd.Timedelta(hours=48), inputs[0].index.max())
            truncated = tuple(frame.loc[:end] if i < 5 else frame for i, frame in enumerate(inputs))
            for capital, participation, scenario in [
                (100_000, None, "unlimited_vwap"),
                (100_000, 0.01, "cap1pct_100k"),
                (1_000_000, 0.01, "cap1pct_1m"),
                (10_000_000, 0.01, "cap1pct_10m"),
            ]:
                result = hourly_replay(*truncated, start=start, liquidation_start=liquidation,
                    initial_capital=capital, participation=participation, fee_bps=10,
                    spread_bps=args.spread_bps, impact_eta=args.impact_eta)
                scenario += stress_suffix
                row = {"dataset": label, "split": split, "scenario": scenario,
                       "funding_quality": "unverified_gaps" if audit.unverified_gaps.sum() else "interval_checks_passed",
                       "initial_capital_usdt": capital, **summarize(result, capital)}
                rows.append(row)
                stem = f"hourly_replay_{split}_{scenario}"
                result.ledger.to_csv(out / f"{stem}.csv.gz", compression="gzip")
                result.fills.to_csv(out / f"{stem}_fills.csv.gz", compression="gzip", index=False)
                result.orders.to_csv(out / f"{stem}_orders.csv.gz", compression="gzip", index=False)
                result.residual_units.to_csv(out / f"{stem}_residual.csv")
                print(split, scenario, f"return={row['total_return']:.4f}",
                      f"closed={row['terminal_closed']}", flush=True)
    pd.DataFrame(rows).to_csv(out / f"hourly_capacity_results{stress_suffix}.csv", index=False)
    (out / f"hourly_capacity_protocol{stress_suffix}.json").write_text(json.dumps({
        "type": "post-selection execution diagnostic; no new out-of-sample claim",
        "signal": "unchanged daily7d funding ranking, top40,25% partial target",
        "submission": "daily01UTC target; hourly quote budget from previous completed bar",
        "fill": "min(submitted quantity,1% realized bar quote volume/VWAP); booked at bar close",
        "spread_bps": args.spread_bps,
        "impact_eta": args.impact_eta,
        "funding": "actual events in bar paid on units held before close fills; hourly mark-open proxy",
        "pending": "carried hourly; replaced at next daily target; liquidation limited the same way",
        "unverified_funding_permitted": args.allow_unverified_funding,
        "limitations": "bar VWAP and spread/impact stress are not calibrated executable fills; no order-book depth or margin liquidation; neutrality/gross are targets under incomplete fills",
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
