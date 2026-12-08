from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"


def month_range(start: str, end: str) -> list[str]:
    months = pd.period_range(start=start, end=end, freq="M")
    return [str(month) for month in months]


def download_one(symbol: str, interval: str, month: str, data_dir: Path) -> dict:
    target = data_dir / f"{symbol}_{interval}_{month}.zip"
    if target.exists() and target.stat().st_size > 0:
        return {"symbol": symbol, "month": month, "status": "cached", "bytes": target.stat().st_size}
    url = f"{BASE_URL}/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
    request = Request(url, headers={"User-Agent": "crypto-alpha-research/0.1"})
    try:
        with urlopen(request, timeout=90) as response:
            payload = response.read()
    except HTTPError as error:
        if error.code == 404:
            return {"symbol": symbol, "month": month, "status": "archive_unavailable", "bytes": 0}
        raise
    temporary = target.with_suffix(".zip.part")
    temporary.write_bytes(payload)
    temporary.replace(target)
    return {"symbol": symbol, "month": month, "status": "downloaded", "bytes": len(payload)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download reproducible Binance monthly archives")
    parser.add_argument("--config", default=str(ROOT / "config" / "research.json"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_dir = ROOT / "data"
    output_dir = ROOT / "outputs"
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    jobs = [
        (symbol, config["interval"], month, data_dir)
        for symbol in config["symbols"]
        for month in month_range(config["start_month"], config["end_month"])
    ]
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_one, *job): job for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{result['status']:>10} {result['symbol']} {result['month']}")
    manifest = pd.DataFrame(results).sort_values(["symbol", "month"])
    manifest_path = output_dir / "download_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
