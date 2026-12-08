from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
SYMBOLS_DEFAULT = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "number_of_trades", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore"]


def fetch(symbol: str, interval: str, month: str) -> pd.DataFrame:
    archive_path = DATA_DIR / f"{symbol}_{interval}_{month}.zip"
    if archive_path.exists():
        payload = archive_path.read_bytes()
    else:
        url = ("https://data.binance.vision/data/spot/monthly/klines/"
               f"{symbol}/{interval}/{symbol}-{interval}-{month}.zip")
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        payload = response.content
        archive_path.write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        df = pd.read_csv(archive.open(name), header=None, names=COLS)
    unit = "us" if df["open_time"].iloc[0] > 10**14 else "ms"
    for col in COLS:
        if col != "ignore":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["open_time"], unit=unit, utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df.drop(columns=["open_time", "close_time", "ignore"])
    df["symbol"] = symbol
    return df


def add_factors(panel: pd.DataFrame) -> pd.DataFrame:
    grouped = panel.groupby("symbol", group_keys=False)
    panel["return_1h"] = grouped["close"].pct_change(fill_method=None)
    for h in [1, 4, 24, 168]:
        panel[f"mom_{h}h"] = grouped["close"].pct_change(h, fill_method=None)
    panel["rev_4h"] = -panel["mom_4h"]
    panel["rv_24h"] = grouped["return_1h"].transform(lambda s: s.rolling(24, min_periods=12).std())
    log_volume = np.log(panel["quote_volume"].where(panel["quote_volume"] > 0))
    panel["vol_surprise"] = log_volume - log_volume.groupby(panel["symbol"]).transform(
        lambda s: s.rolling(24, min_periods=12).mean())
    panel["taker_buy_ratio"] = panel["taker_buy_quote_volume"] / panel["quote_volume"]
    panel["target_return_4h"] = grouped["close"].shift(-4) / panel["close"] - 1
    return panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", default="2025-01")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS_DEFAULT)
    args = parser.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    frames = []
    for symbol in args.symbols:
        print(f"Loading {symbol}...")
        frames.append(fetch(symbol, "1h", args.month))
    panel = add_factors(pd.concat(frames).sort_index())
    stem = f"crypto_panel_1h_{args.month}"
    parquet_path = DATA_DIR / f"{stem}.parquet"
    panel.to_parquet(parquet_path)

    valid = panel.dropna(subset=["mom_24h", "target_return_4h"])
    corr = valid[["mom_24h", "rev_4h", "rv_24h", "vol_surprise", "taker_buy_ratio", "target_return_4h"]].corr()["target_return_4h"].drop("target_return_4h")
    report = {
        "symbols": args.symbols,
        "rows": int(len(panel)),
        "rows_per_symbol": {k: int(v) for k, v in panel.groupby("symbol").size().items()},
        "start_utc": panel.index.min().isoformat(),
        "end_utc": panel.index.max().isoformat(),
        "factor_columns": [c for c in panel.columns if c not in COLS and c not in {"symbol"}],
        "factor_target_corr": {k: float(v) for k, v in corr.items()},
    }
    summary_path = OUTPUT_DIR / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(14, 5))
    for symbol, sub in panel.groupby("symbol"):
        ax.plot(sub.index, sub["close"] / sub["close"].iloc[0], label=symbol)
    ax.set_title(f"Normalized Crypto Prices ({args.month})")
    ax.set_ylabel("Normalized price")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    chart_path = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(json.dumps({"parquet": str(parquet_path), "chart": str(chart_path), "summary": str(summary_path), **report}, indent=2))


if __name__ == "__main__":
    main()
