from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "number_of_trades",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
URL_TEMPLATE = (
    "https://data.binance.vision/data/spot/monthly/klines/"
    "{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
)


def download_month(symbol: str, interval: str, month: str) -> bytes:
    url = URL_TEMPLATE.format(symbol=symbol, interval=interval, month=month)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


def load_klines(payload: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("The archive contains no CSV file")
        df = pd.read_csv(archive.open(csv_names[0]), header=None, names=RAW_COLUMNS)

    timestamp_unit = "us" if df["open_time"].iloc[0] > 10**14 else "ms"
    numeric_columns = [c for c in RAW_COLUMNS if c not in {"ignore"}]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["open_time"], unit=timestamp_unit, utc=True)
    df = df.set_index("timestamp").sort_index()
    df = df.drop(columns=["open_time", "close_time", "ignore"])
    df["return_1h"] = df["close"].pct_change(fill_method=None)
    return df


def quality_report(df: pd.DataFrame) -> dict:
    diffs = df.index.to_series().diff().dropna()
    expected = pd.Timedelta(hours=1)
    missing_intervals = int((diffs > expected).sum())
    return {
        "rows": int(len(df)),
        "start_utc": df.index.min().isoformat(),
        "end_utc": df.index.max().isoformat(),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "missing_hour_intervals": missing_intervals,
        "median_interval": str(diffs.median()) if not diffs.empty else None,
        "return_1h_mean": float(df["return_1h"].mean()),
        "return_1h_std": float(df["return_1h"].std()),
    }


def save_outputs(df: pd.DataFrame, symbol: str, interval: str, month: str) -> dict:
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    stem = f"{symbol}_{interval}_{month}"
    parquet_path = DATA_DIR / f"{stem}.parquet"
    chart_path = OUTPUT_DIR / f"{stem}.png"
    summary_path = OUTPUT_DIR / f"{stem}_summary.json"
    df.to_parquet(parquet_path)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(df.index, df["close"], linewidth=1, label=f"{symbol} close")
    axes[0].set_title(f"{symbol} {interval} Closing Price ({month})")
    axes[0].set_ylabel("Price")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(df.index, df["return_1h"], linewidth=0.7, color="tab:orange")
    axes[1].set_title("Hourly Returns")
    axes[1].set_ylabel("Return")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    report = quality_report(df)
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"parquet": str(parquet_path), "chart": str(chart_path), "summary": str(summary_path), **report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--month", default="2025-01", help="YYYY-MM")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    archive_path = DATA_DIR / f"{args.symbol}_{args.interval}_{args.month}.zip"
    if archive_path.exists():
        payload = archive_path.read_bytes()
        print(f"Using cached archive: {archive_path}")
    else:
        print("Downloading Binance public archive...")
        payload = download_month(args.symbol, args.interval, args.month)
        archive_path.write_bytes(payload)

    df = load_klines(payload)
    result = save_outputs(df, args.symbol, args.interval, args.month)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
