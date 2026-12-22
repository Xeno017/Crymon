"""Midnight snapshots. Features end strictly before the first possible fill."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from net_alpha_data import CACHE, RESULTS, universe
from recovery_events import ROOT, digest, load_bars

PLAN = ROOT / "config/net_alpha_v1.json"
CFG = json.loads(PLAN.read_text())
BARS = CACHE / "hourly"
FIRST = pd.Timestamp("2023-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
GRID = pd.date_range(FIRST, END, freq="h", inclusive="left")
DAYS = pd.date_range(FIRST, END, freq="D", inclusive="left")


def daily_features(b, btc):
    n = len(b)//24
    if not b.index.equals(btc.index) or n*24 != len(b) or b.index[0].hour != 0:
        raise ValueError("Misaligned daily grid")
    idx = b.index[::24]
    def day(a):
        return pd.DataFrame(np.asarray(a, dtype=float).reshape(n, 24), index=idx)
    def total(a):
        return day(a).sum(axis=1, min_count=24)
    def roll(a, k):
        return a.rolling(k).sum()
    q, cnt = b.quote_volume, b["count"]
    r = np.log(b.close/b.close.shift())
    m = np.log(btc.close/btc.close.shift())
    active = day(b.close).notna().all(axis=1)
    buy = b.taker_buy_quote_volume
    flow = 2*buy/q-1
    v, count = total(q), total(cnt)
    d = pd.DataFrame(index=idx)
    d["valid"] = active
    d["volume"] = v
    d["volume28"] = v.rolling(28).median()
    d["volume_hour"] = day(q).median(axis=1).rolling(7).median()
    d["r3"] = roll(total(r), 3)
    d["r7"] = roll(total(r), 7)
    d["r28"] = roll(total(r), 28)
    d["r1"] = total(r)
    d["vol14"] = np.sqrt(roll(total(r*r), 14)/(14*24))
    d["vol3"] = np.sqrt(roll(total(r*r), 3)/(3*24))
    d["prev_high"] = day(b.high).max(axis=1)
    d["prev_low"] = day(b.low).min(axis=1)
    d["peak"] = day(r).max(axis=1).rolling(14).max()
    d["shock"] = day(r).min(axis=1).rolling(3).min()
    d["asym"] = roll(total(r.clip(lower=0)**2), 14)/roll(total(r*r), 14).replace(0, np.nan)
    d["positive"] = roll(total((r > 0).astype(float).where(r.notna())), 28)/(28*24)
    d["flow7"] = roll(total(2*buy-q), 7)/roll(v, 7)
    d["flow1"] = total(2*buy-q)/v
    d["flow3"] = roll(total(2*buy-q), 3)/roll(v, 3)
    d["shock_volume"] = np.log(roll(v, 3)/3/(roll(v, 21).shift(3)/21))
    d["activity"] = np.log(roll(v, 7)/7/(roll(v, 21).shift(7)/21))
    d["count_growth"] = np.log(roll(count, 7)/7/(roll(count, 21).shift(7)/21))
    d["size_growth"] = d.activity-d.count_growth
    d["logliq"] = np.log(d.volume28)
    d["change7"] = d.r7 / (d.vol14*np.sqrt(168))
    d["beta"] = roll(total(r*m), 28)/roll(total(m*m), 28)
    d["weak"] = roll(total(r.where(m < 0, 0)), 28)-d.beta*roll(total(m.clip(upper=0)), 28)
    up, down = flow.clip(lower=0), (-flow).clip(lower=0)
    d["efficiency"] = (roll(total(r*up), 7)/roll(total(up*up), 7).replace(0, np.nan)
                       + roll(total(r*down), 7)/roll(total(down*down), 7).replace(0, np.nan))
    d["eligible"] = ((roll(active.astype(float), 28) == 28) & (v >= 5e6) & (d.volume28 >= 10e6)
                     & (d.vol14 > 0) & (d.volume_hour > 0))
    # All indexing below is decision time. Nothing computed above uses the decision day's rows.
    d.index = d.index+pd.Timedelta(days=1)
    return d


def build(s, g, btc, key):
    file = BARS / f"{s}.parquet"
    if file.exists() and file.with_suffix(".sha").exists():
        a, sha = file.with_suffix(".sha").read_text().split()
        if a == key and digest(file) == sha:
            b = pd.read_parquet(file).reindex(GRID)
        else:
            b = None
    else:
        b = None
    if b is None:
        b = load_bars(g, GRID)
        valid = (b.low.gt(0) & b.open.between(b.low, b.high) & b.close.between(b.low, b.high))
        b = b.where(valid, np.nan)
        b.dropna().to_parquet(file, compression="zstd")
        file.with_suffix(".sha").write_text(key+" "+digest(file))
    z = daily_features(b, btc)
    z["symbol"], z["cohort"] = s, g.cohort.iloc[0]
    return z[z.valid].rename_axis("day").reset_index()


def main():
    BARS.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    inv = universe()
    inv = inv[inv.symbol != "PAXGUSDT"]
    btc = load_bars(inv[inv.symbol == "BTCUSDT"], GRID)
    key = digest(ROOT/"outputs/historical_prices_binance_usdt_2023_2026_content.csv")
    rows = []
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(build, s, g, btc, key) for s, g in inv.groupby("symbol")]
        for i, job in enumerate(jobs, 1):
            rows.append(job.result())
            if i % 75 == 0:
                print("symbols", i, flush=True)
    all_days = pd.concat(rows, ignore_index=True)
    dest = CACHE/"signals.parquet"
    all_days.to_parquet(dest, compression="zstd", index=False)
    audit = dict(signals=digest(dest), source=key, script=digest(Path(__file__)), plan=digest(PLAN),
                 symbols=int(all_days.symbol.nunique()), rows=len(all_days), active=int(all_days.eligible.sum()))
    (RESULTS/"signals.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    main()
