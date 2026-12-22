"""Verified daily-bar archive pilot for a disclosed, retrospective case sample."""
from __future__ import annotations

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
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"


def download_one(symbol, month):
    name = f"{symbol}-1d-{month}.zip"
    path = ROOT / "data/altcoin_daily" / name
    url = f"{BASE}/{symbol}/1d/{name}"
    for attempt in range(3):
        try:
            payload = path.read_bytes() if path.exists() else urlopen(url, timeout=40).read()
            checksum_path = path.with_suffix(".zip.CHECKSUM")
            checksum = (checksum_path.read_text(encoding="ascii") if checksum_path.exists()
                        else urlopen(url + ".CHECKSUM", timeout=40).read().decode("ascii"))
            digest = hashlib.sha256(payload).hexdigest()
            if digest != checksum.split()[0]:
                raise ValueError("Official checksum mismatch")
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                if archive.testzip() is not None or len(archive.namelist()) != 1:
                    raise ValueError("Invalid ZIP contents")
            if not path.exists():
                path.write_bytes(payload)
            if not checksum_path.exists():
                checksum_path.write_text(checksum, encoding="ascii")
            return {"symbol": symbol, "month": month, "status": "verified",
                    "sha256": digest, "bytes": len(payload)}
        except HTTPError as exc:
            if exc.code == 404:
                return {"symbol": symbol, "month": month, "status": "unavailable"}
            error = str(exc)
        except Exception as exc:
            error = str(exc)
        time.sleep(attempt + 1)
    return {"symbol": symbol, "month": month, "status": "error", "error": error}


def main():
    config = json.loads((ROOT / "config/altcoin_case_study.json").read_text())
    inventory = pd.read_csv(ROOT / "outputs/historical_universe_inventory.csv").set_index("symbol")
    months = [str(m) for m in pd.period_range(*config["period"], freq="M")]
    jobs = [(symbol, month) for symbol in config["symbols"] for month in months
            if inventory.at[symbol, "first_archive_month"] <= month <=
               inventory.at[symbol, "last_archive_month"]]
    folder = ROOT / "data/altcoin_daily"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(download_one, *job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if i % 100 == 0 or i == len(jobs):
                pd.DataFrame(rows).to_csv(ROOT / "outputs/altcoin_daily_downloads.csv", index=False)
                print(f"{i}/{len(jobs)} verified={sum(r['status']=='verified' for r in rows)}",
                      flush=True)
    manifest = pd.DataFrame(rows).sort_values(["symbol", "month"])
    manifest.to_csv(ROOT / "outputs/altcoin_daily_downloads.csv", index=False)
    print(manifest.status.value_counts().to_string(), flush=True)
    if not manifest.status.eq("verified").all():
        raise RuntimeError("Incomplete pilot source; inspect manifest")


if __name__ == "__main__":
    main()
