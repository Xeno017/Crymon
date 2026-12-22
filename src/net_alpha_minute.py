"""Extract only minute participation windows. Source ZIPs are verified in memory."""
import hashlib
import io
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from net_alpha_data import CACHE, RESULTS, universe
from recovery_events import digest
from recovery_source import archive

DB = CACHE/"execution_minute.sqlite"


def jobs():
    f = pd.read_parquet(CACHE/"signals.parquet", columns=["symbol","day","eligible"])
    f = f[f.day.between("2025-01-01", "2026-11-30") & f.eligible]
    a = set(zip(f.symbol, f.day.dt.strftime("%Y-%m")))
    b = set(zip(f.symbol, (f.day+pd.Timedelta(days=30)).dt.strftime("%Y-%m")))
    source = universe()
    coverage = set(zip(source.symbol, source.month))
    return sorted((a | b) & coverage)


def extract(b, month):
    t = pd.to_datetime(b.open_time, unit="ms", utc=True)
    focus = (t.dt.hour == 1) & t.dt.minute.between(1,30)
    x = b[focus].set_index(pd.DatetimeIndex(t[focus]))
    if x.index.has_duplicates or not x.index.strftime("%Y-%m").isin([month]).all():
        raise ValueError("Duplicate or incorrect time")
    vol, buy = x.volume, x.taker_buy_volume
    quote, bq = x.quote_volume, x.taker_buy_quote_volume
    good = ((x.close_time-x.open_time == 59999) & (x.low > 0) & x.high.ge(x.low)
            & x["count"].gt(0) & (vol > 0) & (quote > 0) & buy.between(0,vol) & bq.between(0,quote))
    f = pd.DataFrame(dict(bvol=buy, svol=vol-buy, bq=bq, sq=quote-bq), index=x.index)
    for side in ["b", "s"]:
        px = f[side+"q"]/f[side+"vol"].replace(0, np.nan)
        consistent = px.between(x.low*.99999, x.high*1.00001) & np.isfinite(px)
        f.loc[~consistent,[side+"vol",side+"q"]] = 0.
    return f.loc[good].rename_axis("t").reset_index()


def get(pair):
    symbol, month = pair
    time.sleep(.15)
    try:
        raw, sha = archive(symbol, month, "klines")
    except requests.RequestException as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return symbol, month, "absent", "", b""
        return None
    f = extract(raw, month)
    p = f.to_parquet(index=False, compression="zstd")
    return symbol, month, sha, hashlib.sha256(p).hexdigest(), p


def cache():
    pairs = jobs()
    with sqlite3.connect(DB) as db:
        db.execute("create table if not exists items(symbol text, month text, sha text, checksum text, data blob,"
                   "primary key(symbol,month))")
        completed = set(db.execute("select symbol,month from items"))
        pending = [k for k in pairs if k not in completed]
        print("minute months", len(pairs), "pending", len(pending), flush=True)
        errors = 0
        with ThreadPoolExecutor(3) as pool:
            for k, row in enumerate(pool.map(get, pending), 1):
                if row:
                    db.execute("insert into items values (?,?,?,?,?)",row)
                else:
                    errors += 1
                if k % 20 == 0:
                    db.commit()
                if k % 250 == 0:
                    print(k, errors, flush=True)
        db.commit()
        if errors:
            raise RuntimeError("Retry missing files")
        manifest = pd.read_sql_query("select symbol,month,sha,checksum from items", db)
        manifest["script"] = digest(Path(__file__))
        manifest.to_csv(RESULTS/"minute_months.csv.gz", index=False, compression={"method":"gzip","mtime":0})
        print("Absent", manifest.sha.eq("absent").sum(), flush=True)


def load_days(symbols, year):
    out = {}
    with sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True) as db:
        for s in symbols:
            parts = []
            for check, data in db.execute("select checksum,data from items where symbol=? and month like ? "
                                          "and sha!='absent' order by month",(s,f"{year}-%")):
                if hashlib.sha256(data).hexdigest() != check:
                    raise ValueError("Corrupt cached window")
                parts.append(pd.read_parquet(io.BytesIO(data)))
            if parts:
                out[s] = pd.concat(parts, ignore_index=True)
    return out


if __name__ == "__main__":
    cache()
