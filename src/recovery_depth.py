"""On-demand 1% bookDepth study. Store only signal-time summaries and public hashes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from minute_recovery import M
from recovery_events import OUT, PLAN, RESULTS, digest
from recovery_screen import contrast
from recovery_source import BASE, LOCAL

BOOK = PLAN.with_name("recovery_depth.json")
FOLDER = OUT / "depth"


def bands(raw, day):
    subset = raw.loc[raw.percentage.isin([-1, 1])].copy()
    subset["timestamp"] = pd.to_datetime(subset.timestamp, utc=True)
    if not subset.timestamp.dt.floor("D").eq(day).all():
        raise ValueError("Wrong UTC day")
    subset["vwap"] = subset.notional / subset.depth.where(subset.depth > 0)
    subset.loc[subset.duplicated(["timestamp", "percentage"], keep=False), "vwap"] = np.nan
    table = subset.drop_duplicates(["timestamp", "percentage"]).pivot(
        index="timestamp", columns="percentage", values=["notional", "vwap"])
    table = table.reindex(columns=pd.MultiIndex.from_product([["notional", "vwap"], [-1, 1]]))
    table.columns = ["bid", "ask", "bid_avg", "ask_avg"]
    table["valid"] = (np.isfinite(table).all(axis=1) & table.gt(0).all(axis=1)
                      & (table.bid_avg < table.ask_avg))
    return table.sort_index()


def fetch_day(symbol, day):
    if not hasattr(LOCAL, "book"):
        LOCAL.book = requests.Session()
    session = LOCAL.book
    name = f"{symbol}-bookDepth-{day.date()}.zip"
    url = BASE.replace("/monthly", "/daily") + f"/bookDepth/{symbol}/{name}"
    for attempt in range(4):
        try:
            check = session.get(url + ".CHECKSUM", timeout=(7, 20))
            check.raise_for_status()
            sha, filename = check.text.strip().split()
            z = session.get(url, timeout=(7, 35))
            z.raise_for_status()
            if sha != hashlib.sha256(z.content).hexdigest() or filename.lstrip("*") != name:
                raise ValueError(f"Digest or name mismatch {url}")
            with zipfile.ZipFile(io.BytesIO(z.content)) as f:
                if f.namelist() != [name[:-3]+"csv"]:
                    raise ValueError(f"Unexpected ZIP {url}")
                raw = pd.read_csv(io.BytesIO(f.read(f.namelist()[0])))
            return bands(raw, day), sha
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None, "unavailable"
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def book_signal(snapshots, t):
    before = snapshots[(snapshots.index >= t-35*M) & (snapshots.index < t-5*M)]
    after = snapshots[(snapshots.index >= t) & (snapshots.index < t+5*M)]
    values = dict(pre=len(before), post=len(after))
    if t+5*M >= pd.Timestamp("2026-09-03", tz="UTC") and t-35*M < pd.Timestamp("2026-09-07", tz="UTC"):
        return dict(**values, reason="disputed")
    if len(before) < 12 or len(after) < 3:
        return dict(**values, reason="thin_samples")
    for window in (before, after):
        if not window.valid.all():
            return dict(**values, reason="inconsistent")
        if window.bid.nunique() < 2 or window.ask.nunique() < 2:
            return dict(**values, reason="static")
    age = (t+5*M-after.index[-1]).total_seconds()
    if age > 90:
        return dict(**values, reason="old")
    ratio = after.bid.median()/before.bid.median()
    return dict(**values, reason="ok", age=age, bid_ratio=ratio,
                ask_ratio=after.ask.median()/before.ask.median(),
                recovered=float(ratio >= 1), latest_bid=after.bid.iloc[-1],
                capacity=float(after.bid.iloc[-1] >= 1e6))


def day_study(job):
    symbol, day, stamps = job
    filename = FOLDER / f"{symbol}-{day.date()}.json"
    cfg = digest(BOOK)
    if filename.is_file():
        cache = json.loads(filename.read_text())
        if cache["plan"] == cfg and cache["stamps"] == [t.isoformat() for t in stamps]:
            return cache
    needed = pd.date_range((min(stamps)-35*M).floor("D"), (max(stamps)+5*M-pd.Timedelta(seconds=1)).floor("D"))
    tables, sources = [], []
    for date in needed:
        data, sha = fetch_day(symbol, date)
        sources.append(dict(symbol=symbol, date=str(date.date()), sha256=sha,
                            snapshots=0 if data is None else len(data),
                            invalid=0 if data is None else int((~data.valid).sum())))
        if data is not None:
            tables.append(data)
    rows = []
    for t in stamps:
        required = [date for date in needed if date < t+5*M and date+pd.Timedelta(days=1) > t-35*M]
        if any(s["sha256"] == "unavailable" and pd.Timestamp(s["date"], tz="UTC") in required
               for s in sources):
            result = dict(reason="missing_day")
        else:
            result = book_signal(pd.concat(tables), t)
        rows.append(dict(symbol=symbol, detected=t.isoformat(), **result))
    cache = dict(plan=cfg, stamps=[t.isoformat() for t in stamps], sources=sources, rows=rows)
    filename.write_text(json.dumps(cache))
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation", action="store_true")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    cohorts = ["rotation"] if args.rotation else ["minutes", "replicas", "challenges"]
    name = "rotation" if args.rotation else "fixed"
    sample = pd.concat([pd.read_parquet(OUT / f"{key}.parquet") for key in cohorts], ignore_index=True)
    subset = sample.loc[(sample.arm == "ordinary") & (sample.basis <= -.002)
                        & (sample.year >= (2024 if args.rotation else 2025))].copy()
    subset["day"] = subset.detected.dt.floor("D")
    jobs = [(sym, day, sorted(g.detected)) for (sym, day), g in subset.groupby(["symbol", "day"])]
    print("Selected", len(subset), "events and", len(jobs), "daily groups", flush=True)
    if not jobs:
        return
    records, sources = [], []
    with ThreadPoolExecutor(4) as pool:
        for i, result in enumerate(pool.map(day_study, jobs), 1):
            records.extend(result["rows"])
            sources.extend(result["sources"])
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    frame = pd.DataFrame(records)
    frame["detected"] = pd.to_datetime(frame.detected, utc=True)
    x = subset.merge(frame, on=["symbol", "detected"], how="left", validate="1:1")
    if x.reason.isna().any():
        raise ValueError("Unmapped trigger")
    pd.DataFrame(sources).drop_duplicates().to_csv(RESULTS / f"depth_{name}_sources.csv", index=False)
    x.to_parquet(OUT / f"depth_{name}.parquet", index=False)
    print(x.reason.value_counts())
    rows = []
    for period, z in [*x.groupby("year"), ("all", x)]:
        valid = z[z.reason.eq("ok")].dropna(subset=["net10"])
        for metric in ("net10", "net30", "tail", "pnl10_11"):
            g = valid.dropna(subset=[metric])
            row = dict(period=period, n=len(z), measured=int(z.reason.eq("ok").sum()),
                       outcome=metric, capacity=g.capacity.mean(), **contrast(g, "recovered", metric))
            rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS / f"depth_{name}.csv", index=False)
    print(report.tail(4).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
