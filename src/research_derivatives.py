"""Funding and spot/perpetual basis hypotheses; finite exploratory study."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_factors import load_cached_archives
from crypto_alpha.derivatives import funding_cashflows, simulate_perpetual
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval

ROOT = Path(__file__).resolve().parents[1]


def load_kind(kind, start="2023-01", end="2024-12"):
    frames = []
    for path in sorted((ROOT / "data/derivatives" / kind).glob("*.zip")):
        month = path.stem[-7:] if kind == "fundingRate" else path.stem.split("-1h-")[-1][:7]
        if not start <= month <= end:
            continue
        symbol = path.name.split("-")[0]
        with zipfile.ZipFile(path) as archive:
            frame = pd.read_csv(archive.open(archive.namelist()[0]))
        column = "calc_time" if kind == "fundingRate" else "open_time"
        frame.index = pd.to_datetime(frame[column], unit="ms", utc=True)
        frame.index.name = "timestamp"
        frame["symbol"] = symbol
        frame["_daily_repair"] = len(path.stem.split("-1h-")[-1]) == 10 if kind != "fundingRate" else False
        frames.append(frame)
    raw = pd.concat(frames).sort_index()
    monthly = raw.loc[~raw._daily_repair]
    if monthly.reset_index().duplicated(["timestamp", "symbol"]).any():
        raise ValueError(f"Duplicate observations in {kind}")
    # Verified daily archives fill missing timestamps only, never overwrite
    # existing monthly observations or justify silent monthly deduplication.
    raw = raw.reset_index().sort_values("_daily_repair", kind="stable")
    raw = raw.drop_duplicates(["timestamp", "symbol"], keep="first")
    return raw.drop(columns="_daily_repair").set_index("timestamp").sort_index()


def dataset():
    future = load_kind("klines")
    marks = load_kind("markPriceKlines")
    funding = load_kind("fundingRate")
    spot = load_cached_archives(ROOT / "data")
    grid = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    symbols = sorted(set(future.symbol) & set(funding.symbol) & set(spot.symbol))
    def wide(frame, col):
        return frame.pivot(columns="symbol", values=col).reindex(index=grid, columns=symbols)
    close, op = wide(future, "close"), wide(future, "open")
    mark_op = wide(marks, "open")
    quote = wide(future, "quote_volume")
    times = grid[grid.hour == 0]
    entry = op.shift(-1).loc[times]
    price_returns = (op.shift(-25) / op.shift(-1) - 1).loc[times]
    funding_returns = pd.DataFrame(index=times, columns=symbols, dtype=float)
    latest = pd.DataFrame(index=grid, columns=symbols, dtype=float)
    audit = []
    for symbol in symbols:
        event = funding.loc[funding.symbol == symbol]
        funding_returns[symbol] = funding_cashflows(event, mark_op[symbol], entry[symbol], times)
        normalized = event.last_funding_rate / event.funding_interval_hours
        # A bar indexed t closes just before t+1h; only already-settled events.
        latest[symbol] = normalized.reindex(grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1),
                                           method="ffill", tolerance=pd.Timedelta(hours=12)).to_numpy()
        audit.append({"symbol": symbol, "funding_events": len(event),
                      "maximum_gap_hours": event.index.to_series().diff().max() / pd.Timedelta(hours=1)})
    basis = close / wide(spot, "close") - 1
    signals = {
        "carry_latest": -latest,
        "carry_7d": -latest.rolling(168, min_periods=168).mean(),
        "basis_reversal_1d": -basis.rolling(24, min_periods=24).mean(),
        "basis_reversal_7d": -basis.rolling(168, min_periods=168).mean(),
        "basis_change_reversal": -(basis - basis.shift(24)),
        "trend28_control": close.shift(24) / close.shift(672) - 1,
    }
    liquid = quote.rolling(168, min_periods=168).mean().rank(axis=1, ascending=False,
                                                          method="first").le(40)
    # Funding freshness is available at decision time; forward coverage never
    # enters selection. Realized-data failures raise in the ledger.
    eligible = (liquid & latest.notna() & close.notna()).loc[times]
    audit_frame = pd.DataFrame(audit)
    (ROOT / "outputs/derivatives_daily_price.csv.gz").parent.mkdir(exist_ok=True)
    price_returns.to_csv(ROOT / "data/derivatives/daily_price.csv.gz", compression="gzip")
    funding_returns.to_csv(ROOT / "data/derivatives/daily_funding.csv.gz", compression="gzip")
    eligible.to_csv(ROOT / "data/derivatives/daily_eligible.csv.gz", compression="gzip")
    signals["carry_7d"].loc[times].to_csv(ROOT / "data/derivatives/daily_carry.csv.gz", compression="gzip")
    controls = {
        "volume": quote.rolling(168).mean().loc[times],
        "volatility": close.pct_change(fill_method=None).rolling(168).std().loc[times],
    }
    for name, frame in controls.items():
        frame.to_csv(ROOT / f"data/derivatives/daily_{name}.csv.gz", compression="gzip")
    return signals, price_returns, funding_returns, eligible, audit_frame


def main():
    signals, price, funding, eligible, audit = dataset()
    out = ROOT / "outputs"
    audit.to_csv(out / "derivatives_audit.csv", index=False)
    rows, curves, quarters, attribution = [], [], [], []
    for name, hourly in signals.items():
        daily = hourly.reindex(price.index)
        for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                  ("validation", "2024-07-01", "2024-12-29")]:
            mask = (daily.index >= start) & (daily.index <= end)
            result, positions = simulate_perpetual(daily.loc[mask], price.loc[mask], funding.loc[mask],
                                                   eligible.loc[mask], details=True)
            m = metrics(result.net)
            ci = bootstrap_mean_interval(result.net)
            rows.append({"factor": name, "split": split, **m,
                         "price_sum": result.price.sum(), "funding_sum": result.funding.sum(),
                         "cost_sum": result.cost.sum(), "turnover_mean": result.turnover.mean(),
                         "ci_low": ci[0], "ci_high": ci[1],
                         "p_approx": 0.5 * math.erfc(m["nw_t"] / np.sqrt(2))})
            curves.append(result.reset_index().assign(factor=name, split=split))
            for quarter, sub in result.groupby(result.index.strftime("%Y-Q") + result.index.quarter.astype(str)):
                quarters.append({"factor": name, "split": split, "quarter": quarter, **metrics(sub.net)})
            a = positions.groupby("symbol")[["price_contribution", "funding_contribution"]].sum()
            attribution.append(a.reset_index().assign(factor=name, split=split))
    summary = pd.DataFrame(rows)
    idx = summary.loc[summary.split == "validation"].sort_values("p_approx").index
    p = summary.loc[idx, "p_approx"].to_numpy()
    summary.loc[idx, "q_this_round"] = np.minimum.accumulate(
        (p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1].clip(0, 1)
    summary.to_csv(out / "derivatives_search.csv", index=False)
    pd.concat(curves).to_csv(out / "derivatives_curves.csv.gz", index=False)
    pd.concat(attribution).to_csv(out / "derivatives_attribution.csv", index=False)
    pd.DataFrame(quarters).to_csv(out / "derivatives_quarters.csv", index=False)
    (out / "derivatives_protocol.json").write_text(json.dumps({
        "factors": list(signals), "universe": "configured 50, top40 futures volume",
        "signal": "close of hour00UTC; only settled funding available by that time",
        "execution": "next hour open01UTC, hold until next day01UTC",
        "funding": "actual event milliseconds; hourly mark open is an approximation to event mark",
        "accounting": "fixed futures units between daily rebalance; funding changes NAV, not units",
        "cost": "10bps per traded dollar including liquidation; no margin/liquidation simulation",
        "status": "exploratory; reused development/validation; no new holdout",
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
