"""Inventory every archived USDT instrument, including no-longer-current names.

This is retrospective source metadata. Archive existence is not proof of
historical listing status, publication timing or a fillable delisting exit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests

from crypto_alpha.archive_inventory import parse_listing, summarize_archives
from research_derivatives import ROOT

BASE = "https://s3.ap-northeast-1.amazonaws.com/data.binance.vision"
PREFIX = "data/futures/um/monthly/klines/"
LOCAL = threading.local()


def listing(prefix, cache):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    directories, objects, page_records = [], [], []
    token, seen_tokens = None, set()
    while True:
        params = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": 1000}
        if token:
            params["continuation-token"] = token
        for attempt in range(2):
            try:
                response = LOCAL.session.get(BASE, params=params, timeout=(8, 20))
                response.raise_for_status()
                payload = response.content
                subdirs, entries, next_token = parse_listing(payload, prefix)
                break
            except (requests.RequestException, ValueError):
                if attempt:
                    raise
                time.sleep(1)
        name = f"{hashlib.sha256(prefix.encode()).hexdigest()[:20]}_{len(page_records):03d}.xml"
        (cache / name).write_bytes(payload)
        page_records.append({"prefix": prefix, "page": len(page_records), "file": name,
            "sha256": hashlib.sha256(payload).hexdigest(), "url": response.url,
            "fetched_utc": datetime.now(timezone.utc).isoformat()})
        directories.extend(subdirs)
        objects.extend(entries)
        if not next_token:
            break
        if next_token in seen_tokens:
            raise ValueError("Repeated archive-directory pagination token")
        seen_tokens.add(next_token)
        token = next_token
    if len(set(directories)) != len(directories) or len({o["key"] for o in objects}) != len(objects):
        raise ValueError("Archive-directory records repeated across pages")
    return directories, objects, page_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Alphabetical pilot only; cannot establish full coverage")
    parser.add_argument("--tag", default="historical_universe")
    parser.add_argument("--start", default="2023-01")
    parser.add_argument("--end", default="2026-11")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16 or args.limit is not None and args.limit < 1:
        raise ValueError("Invalid worker or pilot limit")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.tag):
        raise ValueError("Invalid output tag")
    if not re.fullmatch(r"20\d{2}-(?:0[1-9]|1[0-2])", args.start) or not re.fullmatch(
        r"20\d{2}-(?:0[1-9]|1[0-2])", args.end
    ) or args.start > args.end:
        raise ValueError("Invalid monthly date range")
    out = ROOT / "outputs"
    cache = ROOT / "data/inventory" / args.tag
    cache.mkdir(parents=True, exist_ok=True)
    progress = {"status": "running", "endpoint": BASE, "root_prefix": PREFIX,
        "source": "endpoint bucket discovered from official data.binance.vision directory HTML; standard regional S3 hostname",
        "period": f"{args.start} through {args.end}",
        "study_start": args.start, "study_end": args.end,
        "scope": "pilot" if args.limit else "all Binance USDⓈ-M USDT hourly-klines prefixes",
        "limitations": "retrospective directory only; SHA covers fetched XML, not archive contents; ETag is not SHA256; names not joined across rebrands; archive dates are not listing/delisting dates; no new return holdout"}
    status_path = out / f"{args.tag}_protocol.json"
    status_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    try:
        prefixes, _, pages = listing(PREFIX, cache)
        all_symbols = sorted(p.removeprefix(PREFIX).rstrip("/") for p in prefixes
            if re.fullmatch(r"[A-Z0-9]+USDT", p.removeprefix(PREFIX).rstrip("/")))
        symbols = all_symbols[:args.limit] if args.limit else all_symbols
        progress.update({"usdt_archive_prefixes": len(all_symbols), "requested_symbols": len(symbols)})
        rows, objects, requests_log = [], [], []
        fixed = set(json.loads((ROOT / "config/research.json").read_text())["symbols"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(listing, f"{PREFIX}{s}/1h/", cache): s for s in symbols}
            for job in as_completed(jobs):
                symbol = jobs[job]
                try:
                    _, entries, source_pages = job.result()
                    summary, study = summarize_archives(symbol, entries, args.start, args.end)
                    rows.append({**summary, "in_fixed50": symbol in fixed})
                    objects.extend(study)
                    pages.extend(source_pages)
                    requests_log.append({"symbol": symbol, "status": "completed", "error": ""})
                except Exception as exc:
                    requests_log.append({"symbol": symbol, "status": "error", "error": str(exc)[:500]})
                if len(requests_log) % 25 == 0:
                    print(f"Inventoried {len(requests_log)}/{len(symbols)} symbol prefixes", flush=True)
                    pd.DataFrame(requests_log).to_csv(out / f"{args.tag}_requests.csv", index=False)
        pd.DataFrame(requests_log).to_csv(out / f"{args.tag}_requests.csv", index=False)
        pd.DataFrame(pages).to_csv(out / f"{args.tag}_pages.csv", index=False)
        progress["errors"] = sum(r["status"] == "error" for r in requests_log)
        if progress["errors"]:
            raise ValueError("Incomplete symbol inventory; no complete universe conclusion permitted")
        inventory = pd.DataFrame(rows).sort_values("symbol")
        inventory.to_csv(out / f"{args.tag}_inventory.csv", index=False)
        pd.DataFrame(objects, columns=["symbol", "month", "key", "size", "last_modified", "etag"]).sort_values(["symbol", "month"]).to_csv(
            out / f"{args.tag}_objects.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False)
        historical = inventory.loc[inventory.study_archive_months > 0]
        omitted = historical.loc[~historical.in_fixed50]
        progress.update({"status": "completed", "historical_instruments": len(historical),
            "omitted_from_fixed50": len(omitted), "verified_archive_contents": False,
            "root_pagination_complete": True, "symbol_pagination_complete": True})
        print(json.dumps(progress, indent=2), flush=True)
    except Exception as exc:
        progress.update({"status": "incomplete", "error": str(exc)[:500]})
        raise
    finally:
        status_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
