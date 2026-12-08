"""Finite exploratory screen. No 2025 returns are inspected."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_alpha.research import _newey_west_tstat

ROOT = Path(__file__).resolve().parents[1]


def candidates(raw):
    close = raw.pivot(columns="symbol", values="close").sort_index()
    # Exact hourly grid prevents row-based shifts spanning missing hours.
    close = close.reindex(pd.date_range(close.index.min(), close.index.max(), freq="h"))
    returns = close.pct_change(fill_method=None)
    quote = raw.pivot(columns="symbol", values="quote_volume").reindex(close.index)
    buy = raw.pivot(columns="symbol", values="taker_buy_quote_volume").reindex(close.index)
    rvol = returns.rolling(168, min_periods=168).std()
    pressure = (2 * buy / quote.replace(0, np.nan) - 1).rolling(168, min_periods=168).mean()
    volume7 = quote.rolling(168, min_periods=168).mean()
    signed_impact = returns / (quote / 1e6).replace(0, np.nan)
    signals = {
        "low_vol_7d": -rvol,
        "low_downside_7d": -returns.clip(upper=0).pow(2).rolling(168).mean().pow(0.5),
        "low_jump_7d": -returns.abs().rolling(168).max(),
        "low_skew_7d": -returns.rolling(168).skew(),
        "low_illiquidity_7d": -signed_impact.abs().rolling(168).mean(),
        "liquidity_7d": np.log(volume7),
        "trend_7d_skip1d": close.shift(24) / close.shift(168) - 1,
        "trend_28d_skip1d": close.shift(24) / close.shift(672) - 1,
        "reversal_1d": -(close / close.shift(24) - 1),
        "reversal_4h": -(close / close.shift(4) - 1),
        "flow_pressure_7d": pressure,
        "impact_reversal_7d": -signed_impact.rolling(168).mean(),
    }
    # Cross-sectional rank residual isolates impact from the volume-level effect.
    impact_rank = signals["low_illiquidity_7d"].rank(axis=1, pct=True)
    volume_rank = signals["liquidity_7d"].rank(axis=1, pct=True)
    x = volume_rank.sub(volume_rank.mean(axis=1), axis=0)
    y = impact_rank.sub(impact_rank.mean(axis=1), axis=0)
    beta = (x * y).sum(axis=1) / x.pow(2).sum(axis=1).replace(0, np.nan)
    signals["impact_ex_volume"] = y - x.mul(beta, axis=0)
    return signals, close, volume7


def simulate(signal, asset_returns, eligible, alpha=0.25, cost_bps=10, details=False):
    """Daily self-financing research spread; gross target 1, net target 0.

    Drifted positions are carried forward. Trading costs and terminal liquidation
    are charged. Short financing/funding is excluded and disclosed in reports.
    """
    ranks = signal.where(eligible).rank(axis=1, pct=True)
    centered = ranks.sub(ranks.mean(axis=1), axis=0).fillna(0)
    targets = centered.div(centered.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    previous = np.zeros(signal.shape[1])
    rows = []
    position_rows = []
    for i, timestamp in enumerate(signal.index):
        target = targets.iloc[i].to_numpy()
        allowed = eligible.iloc[i].to_numpy() & signal.iloc[i].notna().to_numpy()
        weights = (1 - alpha) * previous + alpha * target
        weights[~allowed] = 0
        # Recenter eligible holdings without increasing gross above one.
        if allowed.sum():
            weights[allowed] -= weights.sum() / allowed.sum()
        weights /= max(1, np.abs(weights).sum())
        turnover = np.abs(weights - previous).sum()
        ret = asset_returns.iloc[i].to_numpy()
        if np.any((np.abs(weights) > 1e-12) & ~np.isfinite(ret)):
            raise ValueError(f"Missing realized return for held asset at {timestamp}")
        ret = np.nan_to_num(ret)
        gross = float(weights @ ret)
        cost = turnover * cost_bps / 1e4
        net = gross - cost
        if 1 + net <= 0:
            raise ValueError("Portfolio insolvency")
        previous = weights * (1 + ret) / (1 + net)
        if details:
            position_rows.append(pd.DataFrame({"timestamp": timestamp,
                "symbol": signal.columns, "weight": weights,
                "gross_contribution": weights * ret}))
        if i == len(signal) - 1:
            cost += np.abs(previous).sum() * cost_bps / 1e4
            net = gross - cost
        rows.append((timestamp, gross, net, turnover, np.abs(weights).sum()))
    result = pd.DataFrame(rows, columns=["timestamp", "gross", "net", "turnover", "exposure"]).set_index("timestamp")
    if details:
        return result, pd.concat(position_rows, ignore_index=True)
    return result


def metrics(series):
    sd = series.std()
    equity = pd.concat([pd.Series([1.0]), (1 + series).cumprod().reset_index(drop=True)], ignore_index=True)
    return {"total_return": float(equity.iloc[-1] - 1),
            "sharpe": float(series.mean() / sd * np.sqrt(365)) if sd else 0,
            "max_drawdown": float((equity / equity.cummax() - 1).min()),
            "nw_t": _newey_west_tstat(series, 7)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", action="store_true")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--exclude-majors", action="store_true")
    parser.add_argument("--tag", default="factor_search")
    args = parser.parse_args()
    if args.archives:
        import zipfile

        from analyze_factors import RAW_COLUMNS
        config = json.loads((ROOT / "config/research.json").read_text(encoding="utf-8"))
        frames = []
        audits = []
        for path in sorted((ROOT / "data").glob("*USDT_1h_*.zip")):
            symbol, _, month = path.stem.split("_")
            if symbol not in config["symbols"] or not "2023-01" <= month <= "2024-12":
                continue
            with zipfile.ZipFile(path) as archive:
                name = next(n for n in archive.namelist() if n.endswith(".csv"))
                frame = pd.read_csv(archive.open(name), header=None, names=RAW_COLUMNS)
            unit = "us" if frame.open_time.iloc[0] > 10**14 else "ms"
            frame.index = pd.to_datetime(frame.open_time, unit=unit, utc=True)
            frame.index.name = "timestamp"
            frame["symbol"] = symbol
            if frame.index.duplicated().any():
                raise ValueError(f"Duplicate timestamp: {path}")
            audits.append({"symbol": symbol, "month": month, "rows": len(frame),
                           "internal_missing_hours": int((frame.index.to_series().diff() > pd.Timedelta(hours=1)).sum())})
            frames.append(frame[["open", "close", "quote_volume", "taker_buy_quote_volume", "symbol"]])
        raw = pd.concat(frames).sort_index()
        pd.DataFrame(audits).to_csv(ROOT / "outputs" / f"{args.tag}_coverage.csv", index=False)
    else:
        raw = pd.read_csv(ROOT / "data/research_panel.csv.gz", parse_dates=["timestamp"]).set_index("timestamp")
    if args.exclude_majors:
        raw = raw.loc[~raw.symbol.isin(["BTCUSDT", "ETHUSDT"])]
    # Physically discard consumed 2025 sample before feature construction.
    raw = raw.loc[raw.index < "2025-01-01"]
    signals, close, liquidity = candidates(raw)
    opens = raw.pivot(columns="symbol", values="open").reindex(close.index)
    daily_times = close.index[close.index.hour == 0]
    forward = (opens.shift(-25) / opens.shift(-1) - 1).loc[daily_times]
    liquid = liquidity.rank(axis=1, ascending=False, method="first").le(args.top)
    eligible = liquid.loc[daily_times]
    summaries, curves = [], []
    for name, hourly in signals.items():
        signal = hourly.loc[daily_times]
        for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                  ("validation", "2024-07-01", "2024-12-29")]:
            mask = (signal.index >= start) & (signal.index <= end)
            # End early enough that every exit remains inside the split.
            sub = signal.loc[mask]
            result = simulate(sub, forward.loc[mask], eligible.loc[mask])
            pair_mask = eligible.loc[mask] & sub.notna() & forward.loc[mask].notna()
            ic = sub.where(pair_mask).rank(axis=1).corrwith(
                forward.loc[mask].where(pair_mask).rank(axis=1), axis=1
            )
            net_metrics = metrics(result.net)
            t = net_metrics["nw_t"]
            summaries.append({"factor": name, "split": split, "rank_ic": ic.mean(),
                              "gross_sharpe": metrics(result.gross)["sharpe"],
                              "mean_turnover": result.turnover.mean(),
                              "mean_exposure": result.exposure.mean(),
                              "breakeven_cost_bps": result.gross.sum() / result.turnover.sum() * 1e4,
                              "p_one_sided_approx": 0.5 * math.erfc(t / np.sqrt(2)),
                              **net_metrics})
            curves.append(result.assign(factor=name, split=split).reset_index())
    summary = pd.DataFrame(summaries)
    # Benjamini-Hochberg adjustment within this exploratory universe scenario.
    idx = summary.loc[summary.split == "validation"].sort_values("p_one_sided_approx").index
    p = summary.loc[idx, "p_one_sided_approx"].to_numpy()
    q = np.minimum.accumulate((p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    summary.loc[idx, "bh_q_approx"] = q.clip(0, 1)
    output = ROOT / "outputs"
    summary.to_csv(output / f"{args.tag}.csv", index=False)
    pd.concat(curves).to_csv(output / f"{args.tag}_curves.csv.gz", index=False)
    metadata = {"candidates": list(signals), "one_way_cost_bps": 10,
                "rebalance": "daily, 25% partial adjustment, gross <= 1",
                "unmodeled": ["short borrow", "funding", "market impact"],
                "status": "Exploratory; validation previously inspected; no fresh holdout claim"}
    metadata.update({"symbols": sorted(raw.symbol.unique()), "liquidity_top": args.top,
                     "exclude_majors": args.exclude_majors, "raw_rows": len(raw),
                     "start_utc": raw.index.min().isoformat(),
                     "end_utc": raw.index.max().isoformat(),
                     "multiple_testing_scope": "Within scenario only; scenario comparisons exploratory"})
    (output / f"{args.tag}_protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary[summary.split == "validation"].sort_values("sharpe", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
