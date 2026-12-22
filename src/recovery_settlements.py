"""Retrieve only required UM funding archives. Resume using a compact, verified cache."""
import hashlib
import io
import sqlite3
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from recovery_events import OUT, ROOT
from recovery_peers import build_panel
from recovery_screen import read_events
from recovery_source import BASE, LOCAL

DB = OUT / "funding.sqlite"


def orders(factor="overhang", events=None):
    x = build_panel(read_events() if events is None else events)
    x = x[x.decision.dt.year >= 2025].copy()
    r = (-x[factor]).groupby(x.decision).rank(method="first")
    x["side"] = (r > x.n-x.n//5).astype(int) - (r <= x.n//5).astype(int)
    x = x[x.side != 0].copy()
    x["start"] = x.decision + pd.Timedelta(hours=1)
    return x


def months(x):
    pairs = set()
    for hours in (0, 24):
        month = (x.start + pd.Timedelta(hours=hours)).dt.strftime("%Y-%m")
        pairs.update(zip(x.symbol, month))
    return sorted((s, m) for s, m in pairs if m <= "2026-11")


def check(payload, sha, name):
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("Invalid funding archive checksum")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if z.namelist() != [name[:-3]+"csv"] or z.testzip() is not None:
            raise ValueError("Invalid archive member")


def get(pair):
    s, m = pair
    name = f"{s}-fundingRate-{m}.zip"
    url = f"{BASE}/fundingRate/{s}/{name}"
    local = ROOT / "data/derivatives/fundingRate" / name
    sidecar = local.with_suffix(".zip.CHECKSUM")
    if local.exists() and sidecar.exists():
        sha, listed = sidecar.read_text().strip().split()
        if listed.lstrip("*") == name:
            payload = local.read_bytes()
            check(payload, sha, name)
            return s, m, sha, payload
    if not hasattr(LOCAL, "settle"):
        LOCAL.settle = requests.Session()
    for k in range(5):
        try:
            time.sleep(.15)
            res = LOCAL.settle.get(url + ".CHECKSUM", timeout=(5, 15))
            res.raise_for_status()
            sha, listed = res.text.strip().split()
            if listed.lstrip("*") != name:
                raise ValueError("Unexpected checksum path")
            res = LOCAL.settle.get(url, timeout=(5, 15))
            res.raise_for_status()
            check(res.content, sha, name)
            return s, m, sha, res.content
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return s, m, "unavailable", b""
            if k == 4:
                return s, m, "retry", b""
            time.sleep(2**k)


def main(factor="overhang", orders_frame=None):
    with sqlite3.connect(DB) as db:
        db.execute("create table if not exists files (symbol text, month text, sha text, payload blob,"
                   "primary key(symbol,month))")
        done = set(db.execute("select symbol,month from files"))
        needed = months(orders(factor) if orders_frame is None else orders_frame)
        jobs = [pair for pair in needed if pair not in done]
        print(len(needed), "total", len(jobs), "pending", flush=True)
        with ThreadPoolExecutor(5) as pool:
            for i, result in enumerate(pool.map(get, jobs), 1):
                if result[2] != "retry":
                    db.execute("insert into files values (?,?,?,?)", result)
                if i % 50 == 0:
                    db.commit()
                if i % 500 == 0:
                    print(i, "/", len(jobs), flush=True)
        db.commit()
        print(db.execute("select count(*),sum(sha='unavailable') from files").fetchone())


if __name__ == "__main__":
    main()
