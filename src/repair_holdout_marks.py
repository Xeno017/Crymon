"""Repair missing event marks using official daily archives, before P&L evaluation."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from download_derivatives import ROOT, download
from research_derivatives import load_kind


def main():
    events = load_kind("fundingRate", "2025-12", "2026-11")
    marks = load_kind("markPriceKlines", "2025-12", "2026-11").pivot(columns="symbol", values="open")
    future = load_kind("klines", "2025-12", "2026-11").pivot(columns="symbol", values="open")
    jobs = set()
    for symbol, event in events.groupby("symbol"):
        missing = marks[symbol].reindex(event.index.floor("h")).isna().to_numpy()
        entry_t = (event.index - pd.Timedelta(hours=1)).floor("D") + pd.Timedelta(hours=1)
        tradable_day = future[symbol].reindex(entry_t).notna().to_numpy()
        for t in event.index[missing & tradable_day]:
            jobs.add((symbol, t.strftime("%Y-%m-%d"), "markPriceKlines"))
    print(f"Official daily repair requests: {len(jobs)}", flush=True)
    if not jobs:
        print("No missing event marks; existing repair manifest preserved", flush=True)
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda job: download(*job), sorted(jobs)))
    manifest_path = ROOT / "outputs/holdout_mark_repairs.csv"
    manifest = pd.DataFrame(rows)
    if manifest_path.exists() and manifest_path.stat().st_size > 1:
        manifest = pd.concat([pd.read_csv(manifest_path), manifest], ignore_index=True)
        manifest = manifest.drop_duplicates(["symbol", "month", "kind"], keep="last")
    manifest.to_csv(manifest_path, index=False)
    if any(row["status"] != "verified" for row in rows):
        raise RuntimeError("Official daily repair incomplete")
    print("Repair verified", flush=True)


if __name__ == "__main__":
    main()
