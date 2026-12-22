"""Point-in-time weekly positioning snapshots. Validate and cache only requested archives."""
import io
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from net_alpha_data import CACHE, RESULTS
from recovery_events import ROOT, digest
from recovery_settlements import check
from recovery_source import BASE, LOCAL

METRICS = CACHE/"positioning.sqlite"
COLUMNS = ["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
           "sum_toptrader_long_short_ratio", "count_long_short_ratio"]


def download(pair):
    s, d = pair
    name = f"{s}-metrics-{d}.zip"
    path = ROOT/"data/derivatives/metrics"/name
    side = Path(str(path)+".CHECKSUM")
    if path.exists() and side.exists():
        blob, sha = path.read_bytes(), side.read_text().split()[0]
        check(blob, sha, name)
        return s, d, sha, blob
    url = BASE.replace("/monthly", "/daily")+f"/metrics/{s}/{name}"
    if not hasattr(LOCAL, "metrics"):
        LOCAL.metrics = requests.Session()
    for attempt in range(5):
        time.sleep(.25)
        try:
            sep = LOCAL.metrics.get(url+".CHECKSUM", timeout=(6, 20))
            sep.raise_for_status()
            sha, listed = sep.text.strip().split()
            if listed.lstrip("*") != name:
                raise ValueError(name)
            raw = LOCAL.metrics.get(url, timeout=(6, 20))
            raw.raise_for_status()
            check(raw.content, sha, name)
            return s, d, sha, raw.content
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return s, d, "absent", b""
            if attempt == 4:
                return s, d, "retry", b""
            time.sleep(2**attempt)


def observe(b, s, day):
    t = pd.to_datetime(b.create_time, utc=True, format="mixed")
    cutoff = day-pd.Timedelta(minutes=65)
    start = day-pd.Timedelta(days=1)
    f = b.loc[t.between(start, cutoff) & b.symbol.eq(s), COLUMNS].astype(float)
    f.index = pd.DatetimeIndex(t.loc[f.index])
    if f.index.has_duplicates:
        return {"reason": "duplicate"}
    f = f.sort_index()
    f = f[(f > 0).all(axis=1) & np.isfinite(f).all(axis=1)]
    if len(f) < 200 or cutoff-f.index[-1] > pd.Timedelta(hours=1) or f.index[0]-start > pd.Timedelta(hours=1):
        return {"reason": "stale_or_short"}
    old, last = f.iloc[0], f.iloc[-1]
    oi, notional, large, size, all_ratio = last.to_numpy()
    def gap(row):
        return np.log(row.sum_toptrader_long_short_ratio/row.count_long_short_ratio)
    return dict(reason="ok", timestamp=f.index[-1].isoformat(), rows=len(f),
                open_interest=oi, open_notional=notional, top_count=large, top_size=size, retail=all_ratio,
                oi_delta=np.log(oi/old.sum_open_interest), disagreement=gap(last),
                shift_gap=gap(last)-gap(old), age_min=(day-f.index[-1]).total_seconds()/60)


def load():
    signals = pd.read_parquet(CACHE/"signals.parquet", columns=["symbol", "day", "eligible"])
    z = signals[signals.eligible & signals.day.dt.dayofweek.eq(6)]
    return sorted(zip(z.symbol, (z.day-pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")))


def fetch(pairs):
    with sqlite3.connect(METRICS) as db:
        db.execute("create table if not exists items(symbol text, dt text, sha text, zip blob, "
                   "primary key(symbol,dt))")
        existing = set(db.execute("select symbol,dt from items"))
        jobs = [k for k in pairs if k not in existing]
        print(len(jobs), "needed", flush=True)
        failures = []
        with ThreadPoolExecutor(4) as pool:
            for i, row in enumerate(pool.map(download, jobs), 1):
                if row[2] == "retry":
                    failures.append(row[:2])
                else:
                    db.execute("insert into items values (?,?,?,?)", row)
                if i % 50 == 0:
                    db.commit()
                if i % 1000 == 0:
                    print(i, len(failures), flush=True)
        db.commit()
        if failures:
            raise RuntimeError(f"Retry {len(failures)} missing daily files")


def calculate(pairs):
    records = []
    with sqlite3.connect(METRICS) as db:
        for i, (s, d) in enumerate(pairs, 1):
            day = pd.Timestamp(d, tz="UTC")+pd.Timedelta(days=1)
            sha, blob = db.execute("select sha,zip from items where symbol=? and dt=?", (s, d)).fetchone()
            record = dict(symbol=s, day=day, sha=sha)
            if sha != "absent":
                check(blob, sha, f"{s}-metrics-{d}.zip")
                raw = pd.read_csv(io.BytesIO(blob), compression="zip")
                record.update(observe(raw, s, day))
            else:
                record["reason"] = "absent"
            records.append(record)
            if i % 4000 == 0:
                print("parsed", i, flush=True)
    panel = pd.DataFrame(records)
    panel.to_parquet(CACHE/"positioning.parquet", index=False, compression="zstd")
    panel.to_csv(RESULTS/"positioning.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    print(panel.reason.value_counts(), digest(CACHE/"positioning.parquet"))


if __name__ == "__main__":
    pairs = load()
    fetch(pairs)
    calculate(pairs)
