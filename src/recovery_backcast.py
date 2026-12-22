"""Older-cycle robustness for the fixed reversal ranking. Stream one name at a time."""
import hashlib
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from recovery_events import FIELDS, OUT, PLAN, RESULTS, ROOT, detect, digest, paths, rms
from recovery_peers import build_panel, estimate, spread
from recovery_source import BASE, LOCAL

DIR = OUT / "prior_cycle"
GRID = pd.date_range("2022-01-01", "2023-01-01", inclusive="left", freq="h", tz="UTC")
PLAN_DATA = json.loads(PLAN.read_text())


def universe():
    root = ROOT / "data/inventory" / PLAN_DATA["source"]
    keys = [k for f in root.glob("*.xml") for k in
            re.findall(r"<Key>([^<]+-1h-2022-..\.zip)</Key>", f.read_text(encoding="utf-8"))]
    if not keys:
        return pd.read_csv(RESULTS / "prior_sources.csv")[["symbol", "key"]]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicated 2022 source")
    records = []
    for k in sorted(keys):
        s = k.split("/")[-3]
        if not re.fullmatch("[A-Z0-9]+USDT", s) or not k.startswith(
                f"data/futures/um/monthly/klines/{s}/1h/{s}-1h-2022-"):
            raise ValueError(k)
        records.append(dict(symbol=s, key=k))
    return pd.DataFrame(records)


def stream(key):
    url = BASE + "/" + key.split("/monthly/")[1]
    name = key.split("/")[-1]
    if not hasattr(LOCAL, "prior"):
        LOCAL.prior = requests.Session()
    for attempt in range(4):
        try:
            side = LOCAL.prior.get(url+".CHECKSUM", timeout=(6, 15))
            side.raise_for_status()
            sha, listed = side.text.split()
            response = LOCAL.prior.get(url, timeout=(6, 25))
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    if listed.lstrip("*") != name or hashlib.sha256(response.content).hexdigest() != sha:
        raise ValueError(name)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        if z.namelist() != [name[:-3]+"csv"]:
            raise ValueError("Unexpected member")
        raw = z.read(z.namelist()[0])
    data = parse(raw)
    data.index = pd.to_datetime(data.pop("open_time"), unit="ms", utc=True)
    if not data.index.strftime("%Y-%m").isin([name[-11:-4]]).all():
        raise ValueError("Timestamp outside archive month")
    return data, sha


def parse(raw):
    columns = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
               "taker_buy_volume,taker_buy_quote_volume,ignore").split(",")
    header = raw.splitlines()[0].decode("utf-8-sig").split(",")
    if len(header) != 12 or (header != columns and not header[0].isdigit()):
        raise ValueError("Unrecognized hourly archive")
    data = pd.read_csv(io.BytesIO(raw), names=columns, header=0 if header == columns else None)
    if not (data.close_time-data.open_time).eq(3599999).all():
        raise ValueError("Unexpected duration")
    return data[["open_time", *FIELDS]]


def series(group):
    rows, frames = [], []
    for row in group.itertuples():
        part, sha = stream(row.key)
        rows.append(dict(symbol=row.symbol, key=row.key, sha=sha, rows=len(part)))
        frames.append(part)
    f = pd.concat(frames)
    if f.index.has_duplicates or not f.index.isin(GRID).all():
        raise ValueError("Clock mismatch")
    valid = ((f["count"] > 0) & (f.quote_volume > 0) & f.taker_buy_quote_volume.between(0, f.quote_volume)
             & np.isfinite(f).all(axis=1) & (f.low > 0) & (f.high >= f.low))
    return f[valid].reindex(GRID), rows


def fetch(group, btc, source, key):
    file = DIR / (group + ".parquet")
    meta = file.with_suffix(".json")
    if meta.exists() and file.exists():
        m = json.loads(meta.read_text())
        if m["key"] == key and m["sha"] == digest(file):
            return pd.read_parquet(file), m["rows"]
    b, rows = series(source)
    f = detect(b, btc, PLAN_DATA)
    z = paths(f, b).assign(symbol=group).reset_index() if len(f) else pd.DataFrame()
    z.to_parquet(file, index=False, compression="zstd")
    meta.write_text(json.dumps(dict(key=key, sha=digest(file), rows=rows)))
    return z, rows


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    items = universe()
    key = [digest(PLAN), digest(Path(__file__)), digest(PLAN.parents[1] / "src/recovery_events.py"),
           hashlib.sha256(items.to_csv(index=False).encode()).hexdigest()]
    btc, _ = series(items[items.symbol == "BTCUSDT"])
    btc["fast"], btc["slow"] = rms(btc, 24), rms(btc, 168)
    rows, parts, failures = [], [], []
    with ThreadPoolExecutor(3) as pool:
        jobs = {s: pool.submit(fetch, s, btc, g, key) for s, g in items.groupby("symbol")}
        for i, (s, job) in enumerate(jobs.items(), 1):
            try:
                f, details = job.result()
                if len(f):
                    parts.append(f)
                rows.extend(details)
            except Exception as exc:
                failures.append((s, str(exc)))
            if i % 20 == 0:
                print(i, len(failures), flush=True)
    if failures:
        raise RuntimeError(failures[:8])
    pd.DataFrame(rows).to_csv(RESULTS / "prior_sources.csv", index=False)
    x = build_panel(pd.concat(parts, ignore_index=True))
    clocks, summary = [], []
    for name in ["overhang", "pre_ret"]:
        g = spread(x, name, -1)
        clocks.append(g.assign(factor=name))
        summary.append(dict(factor=name, symbols=x.symbol.nunique(), clocks=len(g), pairs=g.ic.count(),
                            **g.drop(columns="decision").mean().to_dict(),
                            **estimate(g, "ic"), **estimate(g, "net_24")))
    pd.concat(clocks).to_csv(RESULTS / "prior_clocks.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(RESULTS / "prior.csv", index=False)
    print(table.round(5).T.to_string())


if __name__ == "__main__":
    main()
