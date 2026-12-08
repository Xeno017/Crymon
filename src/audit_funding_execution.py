"""Post-selection robustness audit, not a new held-out strategy selection."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from crypto_alpha.derivatives import (
    find_funding_gaps,
    funding_cashflow_bounds,
    funding_cashflows,
    simulate_perpetual,
)
from research_derivatives import ROOT, load_kind
from search_factors import metrics


def audit_period(label, start_month, end_month, splits, allow_unverified_funding=False):
    future = load_kind("klines", start_month, end_month)
    marks = load_kind("markPriceKlines", start_month, end_month)
    events = load_kind("fundingRate", start_month, end_month)
    grid = pd.date_range(f"{start_month}-01", pd.Period(end_month).end_time.floor("h"), freq="h", tz="UTC")
    symbols = sorted(set(future.symbol) & set(marks.symbol) & set(events.symbol))
    def wide(frame, col):
        return frame.pivot(columns="symbol", values=col).reindex(index=grid, columns=symbols)
    op, close, quote = wide(future, "open"), wide(future, "close"), wide(future, "quote_volume")
    mark_op, mark_lo, mark_hi = [wide(marks, col) for col in ["open", "low", "high"]]
    times = grid[grid.hour == 0]
    latest = pd.DataFrame(index=grid, columns=symbols, dtype=float)
    unresolved = 0
    for symbol in symbols:
        event = events.loc[events.symbol == symbol]
        unresolved += len(find_funding_gaps(event))
        latest[symbol] = (event.last_funding_rate / event.funding_interval_hours).reindex(
            grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1), method="ffill",
            tolerance=pd.Timedelta(hours=12)).to_numpy()
    if unresolved and not allow_unverified_funding:
        raise ValueError("Unverified funding gaps; explicit provisional audit requires --allow-unverified-funding")
    # Exactly the existing score and decision-time mask. Future outcomes never
    # alter symbol eligibility, even in missing-realized-data error cases.
    score = -latest.rolling(168, min_periods=168).mean().loc[times]
    eligible = (quote.rolling(168, min_periods=168).mean().rank(axis=1, ascending=False,
                method="first").le(40) & latest.notna() & close.notna()).loc[times]
    rows, exposures, capacity = [], [], []
    for hour, conservative, scenario in [(1, False, "original"), (2, False, "delay1h"),
                                        (3, False, "delay2h"), (1, True, "worst_hourly_mark"),
                                        (1, False, "max5pct_weight")]:
        entry = op.shift(-hour).loc[times]
        price = (op.shift(-(24 + hour)) / op.shift(-hour) - 1).loc[times]
        payment, low, high = [pd.DataFrame(index=times, columns=symbols, dtype=float) for _ in range(3)]
        for symbol in symbols:
            event = events.loc[events.symbol == symbol]
            payment[symbol] = funding_cashflows(event, mark_op[symbol], entry[symbol], times, entry_hour=hour)
            if conservative:
                low[symbol], high[symbol] = funding_cashflow_bounds(
                    event, mark_lo[symbol], mark_hi[symbol], entry[symbol], times, entry_hour=hour)
        for split, start, end in splits:
            mask = (score.index >= start) & (score.index <= end)
            kwargs = {"funding_low": low.loc[mask], "funding_high": high.loc[mask]} if conservative else {}
            if scenario == "max5pct_weight":
                kwargs["asset_cap"] = 0.05
            r, positions = simulate_perpetual(score.loc[mask], price.loc[mask], payment.loc[mask],
                eligible.loc[mask], cost_bps=10, details=True, **kwargs)
            rows.append({"dataset": label, "split": split, "scenario": scenario,
                         "funding_quality": "unverified_gaps" if unresolved else "interval_checks_passed",
                         **metrics(r.net), "price_sum": r.price.sum(),
                         "funding_sum": r.funding.sum(), "cost_sum": r.cost.sum()})
            if scenario in ("original", "max5pct_weight"):
                nav_before = (1 + r.net).cumprod().shift(1, fill_value=1)
                for t, group in positions.groupby("timestamp"):
                    gross = group.weight.abs().sum()
                    shares = group.weight.abs() / gross if gross > 0 else group.weight * 0
                    exposures.append({"dataset": label, "split": split, "scenario": scenario, "timestamp": t,
                        "gross": gross, "net": group.weight.sum(),
                        "max_abs_weight": group.weight.abs().max(),
                        "effective_assets": 1 / shares.pow(2).sum() if gross > 0 else 0})
                    for capital in (100_000, 1_000_000, 10_000_000):
                        volume = quote.loc[t].reindex(group.symbol).to_numpy()
                        dollars = group.trade_weight.abs().to_numpy() * nav_before.loc[t] * capital
                        traded = dollars > 1e-8
                        usable = traded & pd.notna(volume) & (volume > 0)
                        ratio = dollars[usable] / volume[usable]
                        capacity.append({"dataset": label, "split": split, "scenario": scenario,
                            "timestamp": t, "initial_capital_usdt": capital,
                            "trades": int(traded.sum()), "missing_quote_trades": int((traded & ~usable).sum()),
                            "max_prior_hour_participation": float(ratio.max()) if len(ratio) else 0,
                            "trades_above_1pct": int((ratio > 0.01).sum()),
                            "trades_above_5pct": int((ratio > 0.05).sum())})
    return rows, exposures, capacity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-unverified-funding", action="store_true")
    options = parser.parse_args()
    rows, exposures, capacity = [], [], []
    for args in [
        ("research", "2023-01", "2024-12", [("development", "2023-02-01", "2024-06-29"),
         ("validation", "2024-07-01", "2024-12-29")]),
        ("consumed_test", "2025-12", "2026-11", [("2026", "2026-01-01", "2026-11-29")]),
    ]:
        r, e, c = audit_period(*args, allow_unverified_funding=options.allow_unverified_funding)
        rows.extend(r)
        exposures.extend(e)
        capacity.extend(c)
        print(f"Audited {args[0]}", flush=True)
    out = ROOT / "outputs"
    pd.DataFrame(rows).to_csv(out / "funding_execution_audit.csv", index=False)
    pd.DataFrame(exposures).to_csv(out / "funding_exposure_audit.csv", index=False)
    pd.DataFrame(capacity).to_csv(out / "funding_capacity_audit.csv", index=False)
    (out / "funding_execution_protocol.json").write_text(json.dumps({
        "type": "post-selection diagnostics; all periods already consumed",
        "score": "unchanged7d settled-funding rank",
        "delays": "original01UTC,02UTC,03UTC; each holding window exactly24h",
        "mark_uncertainty": "actual event-hour low/high chosen adversely for position sign",
        "capacity": "daily rebalance trades only, excluding terminal liquidation; trade notional / last fully observed hour quote volume; illustrative1%/5% thresholds; no cap applied",
        "limitations": "hourly execution proxy; not an order-book simulator; not a new validation gate"
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
