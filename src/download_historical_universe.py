"""Verify price archives for the complete retrospective instrument inventory.

Separate cache and manifests protect the frozen50-asset research from expansion.
No returns are evaluated; directory metadata is not accepted as content proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from download_derivatives import ROOT, download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("Invalid worker count")
    out = ROOT / "outputs"
    source = out / "historical_universe_objects.csv.gz"
    source_bytes = source.read_bytes()
    inventory = json.loads((out / "historical_universe_protocol.json").read_text())
    if (inventory["status"] != "completed" or inventory["scope"] != "all USDT archive prefixes" or
            not inventory["root_pagination_complete"] or not inventory["symbol_pagination_complete"]):
        raise ValueError("Historical directory inventory is not complete")
    objects = pd.read_csv(source)
    if objects.duplicated(["symbol", "month"]).any() or not objects.month.between("2023-01", "2024-12").all():
        raise ValueError("Unexpected or duplicate archive requests")
    expected = "data/futures/um/monthly/klines/" + objects.symbol + "/1h/" + objects.symbol + "-1h-" + objects.month + ".zip"
    if not objects.key.eq(expected).all() or not objects.symbol.str.fullmatch("[A-Z0-9]+USDT").all():
        raise ValueError("Unexpected archive object keys")
    record = {"status": "running", "type": "source verification only; no return evaluation",
        "objects_sha256": hashlib.sha256(source_bytes).hexdigest(), "requests": len(objects),
        "instruments": int(objects.symbol.nunique()), "period": "2023-2024",
        "integrity": "official per-archive SHA256 plus ZIP CRC; independent historical_universe cache",
        "limitations": "archive presence is not tradability; source schema, empty/stale/zero-volume bars, funding coverage and exit ownership still require audit; no joining renamed contracts"}
    protocol = out / "historical_prices_protocol.json"
    protocol.write_text(json.dumps(record, indent=2), encoding="utf-8")
    records = []
    destination = ROOT / "data/historical_universe"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(download, row.symbol, row.month, "klines", destination): row
                for row in objects.itertuples(index=False)}
        for i, job in enumerate(as_completed(jobs), 1):
            row = jobs[job]
            result = job.result()
            result["directory_bytes"] = int(row.size)
            result["directory_size_matches"] = result.get("bytes") == int(row.size)
            records.append(result)
            if i % 100 == 0 or i == len(jobs):
                pd.DataFrame(records).to_csv(out / "historical_prices_downloads.csv", index=False)
                print(f"Verified/downloaded {i}/{len(jobs)}; "
                      f"errors={sum(r['status']=='error' for r in records)}; "
                      f"unavailable={sum(r['status']=='unavailable' for r in records)}", flush=True)
    manifest = pd.DataFrame(records)
    manifest.to_csv(out / "historical_prices_downloads.csv", index=False)
    record.update({"verified": int((manifest.status == "verified").sum()),
        "unavailable": int((manifest.status == "unavailable").sum()),
        "errors": int((manifest.status == "error").sum()),
        "directory_size_disagreements": int((~manifest.directory_size_matches).sum())})
    record["status"] = "completed" if record["verified"] == len(objects) and not record["directory_size_disagreements"] else "incomplete"
    protocol.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    if record["status"] != "completed":
        raise RuntimeError("Archive-source reconciliation incomplete; inspect before research")


if __name__ == "__main__":
    main()
