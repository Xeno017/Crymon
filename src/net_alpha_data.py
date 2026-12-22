"""Bounded, resumable source cache for Crymon net-return studies."""
import hashlib
import io
import os
import sqlite3
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from recovery_events import ROOT, inventory
from recovery_settlements import DB, check
from recovery_source import BASE, LOCAL

CACHE = Path(os.environ.get("CRYMON_CACHE", "D:/Codex_Storage/CrymonResearchCache" if os.name == "nt"
                             else ROOT / "outputs/net_alpha_cache"))
RESULTS = ROOT / "docs/results/net_alpha"
SOURCE = CACHE / "settlement.sqlite"


def universe():
    inv = inventory("binance_usdt_2023_2026")
    origin = inv.groupby("symbol").month.min()
    # Do not select on survival. The two historical cohorts are defined independently of later activity.
    old = set(pd.read_csv(ROOT / "docs/results/recovery/legacy_symbols.csv").symbol)
    new = set(origin[(origin >= "2025-01") & (origin < "2025-11")].index)
    inv["cohort"] = inv.symbol.map({**dict.fromkeys(old, "legacy"), **dict.fromkeys(new, "later")})
    return inv[inv.cohort.notna()].copy()


def local_data(s, m, kind):
    tag = "fundingRate" if kind == "fundingRate" else "1h"
    name = f"{s}-{tag}-{m}.zip"
    p = ROOT / "data/derivatives" / kind / name
    if p.exists() and Path(str(p)+".CHECKSUM").exists():
        data = p.read_bytes()
        sha = Path(str(p)+".CHECKSUM").read_text().split()[0]
        check(data, sha, name)
        return sha, data
    return None


def retrieve(args):
    s, m, kind = args
    stored = local_data(s, m, kind)
    if stored:
        return s, m, kind, *stored
    tag = "fundingRate" if kind == "fundingRate" else "1h"
    name = f"{s}-{tag}-{m}.zip"
    url = f"{BASE}/{kind}/{s}/"+("1h/" if tag == "1h" else "")+name
    if not hasattr(LOCAL, "fetch"):
        LOCAL.fetch = requests.Session()
    for attempt in range(5):
        try:
            time.sleep(.12)
            side = LOCAL.fetch.get(url+".CHECKSUM", timeout=(6, 18))
            side.raise_for_status()
            sha, listed = side.text.strip().split()
            if listed.lstrip("*") != name:
                raise ValueError(name)
            r = LOCAL.fetch.get(url, timeout=(6, 25))
            r.raise_for_status()
            check(r.content, sha, name)
            return s, m, kind, sha, r.content
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return s, m, kind, "absent", b""
            if attempt == 4:
                return s, m, kind, "retry", b""
            time.sleep(2**attempt)


def fetch():
    CACHE.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    inv = universe()
    with sqlite3.connect(SOURCE) as db:
        db.execute("create table if not exists items(symbol text, month text, kind text, sha text, "
                   "zip blob, primary key(symbol,month,kind))")
        if DB.exists():
            with sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True) as old:
                for s, m, sha, payload in old.execute("select * from files where length(payload)>0"):
                    db.execute("insert or ignore into items values (?,?,?, ?,?)", (s, m, "fundingRate", sha, payload))
            db.commit()
        for kind in ("fundingRate", "markPriceKlines"):
            done = set(db.execute("select symbol,month from items where kind=?", (kind,)))
            need = [(s, m, kind) for s, m in zip(inv.symbol, inv.month) if (s, m) not in done]
            print(kind, "needed", len(need), flush=True)
            fails = []
            with ThreadPoolExecutor(6) as pool:
                for i, row in enumerate(pool.map(retrieve, need), 1):
                    if row[3] != "retry":
                        db.execute("insert into items values (?,?,?,?,?)", row)
                    else:
                        fails.append(row[:3])
                    if not i % 50:
                        db.commit()
                    if not i % 1000:
                        print(kind, i, len(fails), flush=True)
            db.commit()
            print(kind, "unfinished", len(fails), flush=True)
        files = pd.read_sql_query("select symbol,month,kind,sha from items", db)
        summary = inv[["symbol", "month", "cohort", "sha256"]].merge(
            files.pivot(index=["symbol", "month"], columns="kind", values="sha").reset_index(),
            how="left", on=["symbol", "month"], validate="1:1")
        summary.to_csv(RESULTS/"sources.csv.gz", index=False, compression={"method":"gzip","mtime":0})
        if summary.isna().any().any():
            raise ValueError("Missing source. Rerun after network recovers")
        print("Verified", len(summary), "symbol months")


def frames(db, symbol, kind):
    for m, sha, blob in db.execute("select month,sha,zip from items where symbol=? and kind=? order by month",
                                   (symbol, kind)):
        if sha == "absent":
            continue
        if hashlib.sha256(blob).hexdigest() != sha:
            raise ValueError("Corrupt source")
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            yield m, pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))


if __name__ == "__main__":
    fetch()
