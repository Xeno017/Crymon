"""Offline-style, fixed historical screen using public Binance archives."""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
SYMBOLS = tuple(f"{asset}USDT" for asset in (
    "ADA", "AVAX", "BNB", "BTC", "DOGE", "DOT", "ETH", "LINK", "LTC", "SOL", "XRP", "XLM"
))
MONTHS = ("2024-04", "2024-05", "2024-06")
COLUMNS = ["open_ms", "open", "high", "low", "close", "volume", "close_ms", "quote",
           "trades", "taker_base", "taker_quote", "ignore"]
CANDIDATES = ("lower_wick", "selling_absorption", "selling_absorption_clv")
HOUR = pd.Timedelta(hours=1)


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def cached_get(url, path):
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for _ in range(3):
        try:
            response = requests.get(url, timeout=(10, 20))
            response.raise_for_status()
            path.write_bytes(response.content)
            return response.content
        except requests.RequestException as exc:
            error = exc
    raise RuntimeError(f"Download failed: {url}") from error


def load_archive(job, cache):
    symbol, month = job
    name = f"{symbol}-1h-{month}.zip"
    url = f"{BASE}/{symbol}/1h/{name}"
    check = cached_get(f"{url}.CHECKSUM", cache / f"{name}.CHECKSUM")
    expected = check.decode("ascii").split()
    if (len(expected) != 2 or expected[1] != name
            or not re.fullmatch(r"[a-fA-F0-9]{64}", expected[0])):
        raise ValueError(f"Malformed checksum: {url}")
    payload = cached_get(url, cache / name)
    if digest(payload) != expected[0].lower():
        raise ValueError(f"Checksum mismatch: {url}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_name = name.replace(".zip", ".csv")
        if archive.namelist() != [csv_name] or archive.testzip() is not None:
            raise ValueError(f"Unexpected member or corrupt ZIP: {url}")
        raw = pd.read_csv(archive.open(csv_name), header=None, names=COLUMNS, dtype=str)
    if len(raw) and raw.iloc[0, 0] in {"open_time", "openTime"}:
        raw = raw.iloc[1:]
    needed = ["open_ms", "close_ms", "open", "high", "low", "close", "quote", "taker_quote"]
    data = raw[needed].apply(pd.to_numeric, errors="raise")
    data.index = pd.DatetimeIndex(pd.to_datetime(data.pop("open_ms"), unit="ms", utc=True))
    month_start = pd.Timestamp(month, tz="UTC")
    hours = pd.date_range(month_start, month_start + pd.offsets.MonthBegin(1),
                          freq="h", inclusive="left")
    close_time = pd.DatetimeIndex(pd.to_datetime(data.pop("close_ms"), unit="ms", utc=True))
    if not data.index.equals(hours) or not close_time.equals(hours + HOUR
                                                            - pd.Timedelta(milliseconds=1)):
        raise ValueError(f"Unexpected hourly grid or close times: {url}")
    return symbol, data, {"symbol": symbol, "month": month, "url": url,
                          "sha256": expected[0].lower(), "rows": len(data)}


def build_panel(data, symbol):
    prices = data[["open", "high", "low", "close"]]
    valid_price = (np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
                   & prices.high.ge(prices[["open", "close"]].max(axis=1))
                   & prices.low.le(prices[["open", "close"]].min(axis=1)))
    prices = prices.where(valid_price)
    spread = (prices.high - prices.low).where(lambda x: x > 0)
    volume_ok = (np.isfinite(data.quote) & np.isfinite(data.taker_quote) & data.quote.gt(0)
                 & data.taker_quote.between(0, data.quote))
    sell_share = 1 - data.taker_quote.where(volume_ok) / data.quote.where(volume_ok)
    wick = (prices[["open", "close"]].min(axis=1, skipna=False) - prices.low) / spread
    close_location = (prices.close - prices.low) / spread
    selling_pressure = (2 * sell_share - 1).clip(lower=0)
    valid_open = data.open.where(np.isfinite(data.open) & data.open.gt(0))
    panel = pd.DataFrame({
        "symbol": symbol,
        "reversal": -np.log(prices.close / prices.close.shift(4)),
        "lower_wick": wick,
        "selling_absorption": wick * sell_share,
        "selling_absorption_clv": selling_pressure * close_location,
        "price_return": valid_open.shift(-26) / valid_open.shift(-2) - 1,
    })
    panel = panel.loc[panel.index.hour == 0].copy()
    panel.index = panel.index + HOUR
    return panel.rename_axis("decision").reset_index()


def evaluate(panel):
    base_columns = ["reversal", *CANDIDATES]
    downside = panel.loc[panel.reversal.gt(0) & panel[base_columns].notna().all(axis=1)]
    downside = downside.reset_index(drop=True)
    missing_labels = ~np.isfinite(downside.price_return)
    rows = []
    for decision, day in downside.groupby("decision"):
        if len(day) < 6 or missing_labels.loc[day.index].any():
            continue
        n_side = len(day) // 3
        day = day.copy()
        ranks = day[base_columns].rank(pct=True)
        outcome_rank = day.price_return.rank()
        daily = {"decision": decision, "universe_count": len(day), "side_count": n_side}
        for name in ["reversal", *CANDIDATES]:
            day["score"] = ranks.reversal if name == "reversal" else (
                ranks.reversal + ranks[name]
            ) / 2
            ranked = day.sort_values(["score", "symbol"])
            gross = (ranked.tail(n_side).price_return.mean()
                     - ranked.head(n_side).price_return.mean()) / 2
            daily[f"{name}_price_spread"] = gross
            score_rank = day.score.rank()
            daily[f"{name}_ic"] = (
                score_rank.corr(outcome_rank)
                if score_rank.nunique() > 1 and outcome_rank.nunique() > 1 else np.nan
            )
            if name != "reversal":
                daily[f"{name}_reversal_corr"] = (
                    ranks[name].corr(ranks.reversal) if ranks[name].nunique() > 1 else np.nan
                )
        rows.append(daily)
    if not rows:
        raise ValueError("No eligible decision has six or more matched outcomes")
    return pd.DataFrame(rows), int(missing_labels.sum())


def paired_ci(values, n_draws=5000, block=7):
    x = values.to_numpy()
    rng = np.random.default_rng(17)
    starts = rng.integers(0, len(x), (n_draws, (len(x) + block - 1) // block, 1))
    indices = ((starts + np.arange(block)) % len(x)).reshape(n_draws, -1)[:, :len(x)]
    return np.quantile(x[indices].mean(axis=1), [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/rebound_pilot"))
    parser.add_argument("--out", type=Path, default=Path("outputs/rebound_pilot"))
    args = parser.parse_args()
    jobs = [(symbol, month) for symbol in SYMBOLS for month in MONTHS]
    with ThreadPoolExecutor(max_workers=12) as executor:
        sources = list(executor.map(lambda job: load_archive(job, args.cache), jobs))
    panels = [
        build_panel(pd.concat([bars for asset, bars, _ in sources if asset == symbol]), symbol)
        for symbol in SYMBOLS
    ]
    panel = pd.concat(panels, ignore_index=True)
    daily, missing_label = evaluate(panel)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame([metadata for _, _, metadata in sources])
    manifest.to_csv(args.out / "source_manifest.csv", index=False)
    daily.to_csv(args.out / "daily.csv", index=False)
    eligible = panel.loc[
        panel.decision.isin(daily.decision) & panel.reversal.gt(0)
        & panel.loc[:, ["reversal", *CANDIDATES, "price_return"]].notna().all(axis=1)
    ].rename(columns={"decision": "decision_at", "reversal": "log_reversal_4h"})
    eligible = eligible.assign(label_end_at=eligible.decision_at + pd.Timedelta(hours=25))
    eligible.to_csv(args.out / "model_panel.csv", index=False)
    print(f"verified {len(manifest)} archives / {manifest.rows.sum()} bar rows")
    print(f"{len(daily)} eligible decisions, {daily.universe_count.sum()} matched coin-days, "
          f"{missing_label} downside features without a forward label (before min-count screen)")
    print(f"mean coins / day {daily.universe_count.mean():.2f}; "
          f"first {daily.decision.min()}; last {daily.decision.max()}")
    for name in ["reversal", *CANDIDATES]:
        series = daily[f"{name}_price_spread"]
        gross = series.mean() * 10000
        print(f"{name}: gross={gross:+.2f} bps; 10/30bps one-way price stress "
              f"{gross-20:+.2f}/{gross-60:+.2f}; rank IC={daily[f'{name}_ic'].mean():+.4f}")
        if name != "reversal":
            delta = series - daily.reversal_price_spread
            low, high = paired_ci(delta) * 10000
            print(f"  paired delta {delta.mean()*10000:+.2f} bps "
                  f"[{low:+.2f}, {high:+.2f}]; mean feature-versus-reversal rank "
                  f"correlation {daily[f'{name}_reversal_corr'].mean():+.4f}")


if __name__ == "__main__":
    main()
