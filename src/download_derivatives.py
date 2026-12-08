"""Download official monthly derivatives archives with checksum verification."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.binance.vision/data/futures/um/monthly"


def download(symbol, month, kind, folder_root=None):
    folder = (ROOT / "data" / "derivatives" if folder_root is None else Path(folder_root)) / kind
    folder.mkdir(parents=True, exist_ok=True)
    non_klines = kind in ("fundingRate", "metrics")
    name = f"{symbol}-{kind}-{month}.zip" if non_klines else f"{symbol}-1h-{month}.zip"
    path = folder / name
    base = BASE.replace("/monthly", "/daily") if len(month) == 10 else BASE
    url = f"{base}/{kind}/{symbol}/" + ("" if non_klines else "1h/") + name
    error = None
    for attempt in range(3):
        try:
            payload = path.read_bytes() if path.exists() else urlopen(url, timeout=45).read()
            checksum_path = path.with_suffix(".zip.CHECKSUM")
            checksum = (checksum_path.read_text() if checksum_path.exists()
                        else urlopen(url + ".CHECKSUM", timeout=45).read().decode())
            digest = hashlib.sha256(payload).hexdigest()
            if digest != checksum.split()[0]:
                raise ValueError(f"Checksum mismatch: {path.name}")
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                if archive.testzip() is not None:
                    raise ValueError("Bad ZIP CRC")
            if not path.exists():
                temporary = path.with_suffix(".zip.part")
                temporary.write_bytes(payload)
                temporary.replace(path)
            if not checksum_path.exists():
                checksum_path.write_text(checksum, encoding="ascii")
            return dict(symbol=symbol, month=month, kind=kind, status="verified", sha256=digest, bytes=len(payload))
        except HTTPError as exc:
            if exc.code == 404:
                return dict(symbol=symbol, month=month, kind=kind, status="unavailable", sha256="", bytes=0)
            error = str(exc)
        except Exception as exc:
            error = str(exc)
        time.sleep(attempt + 1)
    return dict(symbol=symbol, month=month, kind=kind, status="error", error=error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01")
    parser.add_argument("--end", default="2024-12")
    parser.add_argument("--manifest", default="derivatives_manifest.csv")
    parser.add_argument("--kinds", nargs="+", default=["fundingRate", "klines", "markPriceKlines"],
                        choices=["fundingRate", "klines", "markPriceKlines", "premiumIndexKlines",
                                 "indexPriceKlines"])
    args = parser.parse_args()
    config = json.loads((ROOT / "config/research.json").read_text())
    jobs = [(s, str(m), k) for s in config["symbols"]
            for m in pd.period_range(args.start, args.end, freq="M")
            for k in args.kinds]
    records = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(download, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            records.append(result)
            if i % 200 == 0 or result["status"] != "verified":
                print(i, len(jobs), result, flush=True)
    pd.DataFrame(records).to_csv(ROOT / "outputs" / args.manifest, index=False)
    print(pd.DataFrame(records).groupby(["kind", "status"]).size(), flush=True)
    if any(record["status"] == "error" for record in records):
        raise RuntimeError("Archive errors recorded in manifest")


if __name__ == "__main__":
    main()
