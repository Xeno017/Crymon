"""Score daily archives with immutable pre-2026 risk coefficients; no December PnL."""
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from minute_recovery import M, replay, version
from recovery_card import CARD, DEC, probability
from recovery_events import OUT, RESULTS, digest
from recovery_forecast import auc, features
from recovery_source import BASE, LOCAL, MINUTE, clean

DIR = OUT / "december"


def get(symbol, day, kind):
    name = f"{symbol}-1m-{day}.zip"
    url = BASE.replace("/monthly", "/daily") + f"/{kind}/{symbol}/1m/{name}"
    if not hasattr(LOCAL, "daily"):
        LOCAL.daily = requests.Session()
    for k in range(4):
        try:
            side = LOCAL.daily.get(url+".CHECKSUM", timeout=(6, 20))
            side.raise_for_status()
            sha, listed = side.text.strip().split()
            data = LOCAL.daily.get(url, timeout=(6, 25))
            data.raise_for_status()
            if listed.lstrip("*") != name or hashlib.sha256(data.content).hexdigest() != sha:
                raise ValueError(url)
            with zipfile.ZipFile(io.BytesIO(data.content)) as z:
                if z.namelist() != [name[:-3]+"csv"]:
                    raise ValueError(name)
                return pd.read_csv(io.BytesIO(z.read(z.namelist()[0]))), sha
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None, "unavailable"
            if k == 3:
                raise
            time.sleep(2**k)


def score_name(symbol):
    cache = DIR / f"{symbol}.json"
    ledger = cache.with_suffix(".parquet")
    key = version()+[digest(CARD), digest(Path(__file__))]
    if cache.exists() and ledger.exists():
        meta = json.loads(cache.read_text())
        if key == meta["key"] and meta["hash"] == digest(ledger):
            return pd.read_parquet(ledger), meta["sources"]
    frames, sources = [], []
    for t in pd.date_range("2026-12-01", "2026-12-18", tz="UTC"):
        grid = pd.date_range(t, freq="min", periods=1440)
        table = pd.DataFrame(index=grid, columns=["open", "high", "low", "close", "quote_volume",
                             "taker_buy_quote_volume", "count", "mo", "mc", "cash"], dtype=float)
        record = dict(symbol=symbol, day=str(t.date()))
        for kind in ["klines", "markPriceKlines"]:
            raw, record[kind] = get(symbol, t.date(), kind)
            if raw is not None:
                f = clean(raw, grid, mark=kind == "markPriceKlines")
                table[f.columns] = f
        record.update(active=int(table.close.count()), marks=int(table.mc.count()))
        sources.append(record)
        frames.append(table)
    bars = pd.concat(frames)
    x, _ = replay(bars, bars.index[0], bars.index[-1]+M)
    x = x[x.index >= bars.index[0]+195*M].reset_index().assign(symbol=symbol)
    x.to_parquet(ledger, index=False, compression="zstd")
    cache.write_text(json.dumps(dict(sources=sources, hash=digest(ledger), key=key)))
    print(symbol, len(x), flush=True)
    return x, sources


def summarize(z, threshold):
    flag = z["range"] >= threshold
    y = z.adverse.to_numpy()
    row = dict(n=len(z), days=z.day.nunique(), assets=z.symbol.nunique(), actual=y.mean(),
               high_n=int(flag.sum()), high_rate=z.loc[flag, "adverse"].mean(),
               low_rate=z.loc[~flag, "adverse"].mean(), discount5=int((z.basis <= -.0005).sum()),
               discount20=int((z.basis <= -.002).sum()))
    for name in ("range", "baseline"):
        row[name+"_auc"] = auc(y, z[name])
        row[name+"_brier"] = ((y - z[name])**2).mean()
        row[name+"_mean"] = z[name].mean()
    return dict(**row, gain=row["baseline_brier"]-row["range_brier"])


def main():
    card = json.loads(CARD.read_text())
    if digest(DEC) != card["protocol"]:
        raise ValueError("Protocol changed after model freeze")
    DIR.mkdir(exist_ok=True, parents=True)
    annual = pd.read_csv(RESULTS / "rotation_names.csv")
    groups = {"minute": json.loads(MINUTE.read_text())["symbols"],
              "replica": json.loads(MINUTE.with_name("recovery_replication.json").read_text())["symbols"],
              "challenge": json.loads(MINUTE.with_name("recovery_challenge.json").read_text())["symbols"],
              "rotation": list(annual.loc[annual.year == 2026, "symbol"])}
    names = {sym: name for name, symbols in groups.items() for sym in symbols}
    if len(names) != 50:
        raise ValueError("Unexpected overlap")
    frames, sources = [], []
    with ThreadPoolExecutor(5) as pool:
        for f, rows in pool.map(score_name, names):
            if not f.empty:
                frames.append(f)
            sources.extend(rows)
    pd.DataFrame(sources).to_csv(RESULTS / "december_sources.csv", index=False)
    x = features(pd.concat(frames, ignore_index=True), True)
    x["sample"] = x.symbol.map(names)
    x["adverse"] = x.mae_6.le(-.01).astype(float).where(x.mae_6.notna())
    valid = (x.arm == "ordinary") & x.confirmed & np.isfinite(x[card["range"]["fields"]]).all(axis=1)
    for key in ("baseline", "range"):
        x.loc[valid, key] = probability(x.loc[valid], card[key])
    x["path_valid"] = x.adverse.notna()
    x.to_parquet(OUT / "december.parquet", index=False, compression="zstd")
    observed = x[valid & x.path_valid].copy()
    cut = card["range"]["cutoff"]
    rows = [dict(sample=name, **summarize(z, cut)) for name, z in [("all", observed),
            *observed.groupby("sample")]]
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "december.csv", index=False)
    leave = [dict(omitted=str(day.date()), **summarize(observed.loc[observed.day != day], cut))
             for day in pd.date_range("2026-12-01", "2026-12-18", tz="UTC")]
    pd.DataFrame(leave).to_csv(RESULTS / "december_loo.csv", index=False)
    print("all, ordinary, scored, observed", len(x), int((x.arm == "ordinary").sum()), valid.sum(), len(observed))
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
