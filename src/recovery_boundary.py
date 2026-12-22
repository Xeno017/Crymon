"""Follow censored November positions through Dec 1. Never use new bars for ranking."""
import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from recovery_account import allocate
from recovery_backcast import parse
from recovery_events import OUT, RESULTS
from recovery_screen import read_events
from recovery_source import BASE

END = pd.Timestamp("2026-12-01", tz="UTC")


def extra(s):
    name = f"{s}-1h-2026-12-01.zip"
    url = BASE.replace("/monthly", "/daily")+f"/klines/{s}/1h/{name}"
    with requests.Session() as session:
        side = session.get(url+".CHECKSUM", timeout=20)
        if side.status_code == 404:
            return s, "unavailable", pd.DataFrame()
        side.raise_for_status()
        sha, listed = side.text.split()
        result = session.get(url, timeout=25)
        result.raise_for_status()
        if hashlib.sha256(result.content).hexdigest() != sha or listed.lstrip("*") != name:
            raise ValueError(name)
        with zipfile.ZipFile(io.BytesIO(result.content)) as z:
            if z.namelist() != [name[:-3]+"csv"]:
                raise ValueError("Unexpected ZIP")
            f = parse(z.read(z.namelist()[0]))
    f.index = pd.to_datetime(f.open_time, unit="ms", utc=True)
    if f.index.has_duplicates or not f.index.isin(pd.date_range(END, periods=24, freq="h")).all():
        raise ValueError("Boundary mismatch")
    good = ((f["count"] > 0) & (f.quote_volume > 0) & (f.low > 0)
            & f.open.between(f.low, f.high) & f.close.between(f.low, f.high)
            & f.taker_buy_quote_volume.between(0, f.quote_volume))
    return s, sha, f.loc[good]


def adjust(orders, sources):
    out = []
    for _, r in orders[orders.start >= END-pd.Timedelta(hours=24)].iterrows():
        until = r.start+pd.Timedelta(hours=24)
        sha, f = sources[r.symbol]
        times = pd.date_range(END, until, freq="h")
        hours = int((END-r.start)/pd.Timedelta(hours=1))
        before = r[[f"h{k}" for k in range(hours)]].notna().all()
        ret = np.nan
        if before and len(f) and times.isin(f.index).all():
            ret = f.loc[until, "open"]/r.h0-1
        out.append(dict(symbol=r.symbol, start=r.start, sha256=sha, recovered_ret=ret))
    return pd.DataFrame(out)


def sensitivity(name, corrected, features):
    x = pd.read_csv(RESULTS / f"{name}_window_legs.csv.gz", parse_dates=["start"])
    full = x.merge(corrected, how="left", on=["symbol", "start"], validate="1:1")
    z, _ = allocate(full.merge(features, how="left", on=["symbol", "start"], validate="1:1"))
    ret = z.ret_24.fillna(z.recovered_ret)
    missing = ret.isna()
    uncertain = ret.notna() & z.cash.isna()
    report = []
    for fee in [10, 30]:
        for charge in [0, 30, 100]:
            pnl = z.side*ret-fee/1e4*(2+ret)-(z.side*z.cash).fillna(charge/1e4)
            for loss in [0., -.1, -1.]:
                total = pnl.fillna(loss)*z.usd
                report.append(dict(model=name, fee=fee, unknown_funding_bp=charge, no_price_return=loss,
                                   boundary=len(corrected), recovered=int(z.recovered_ret.notna().sum()),
                                   missing_price=int(missing.sum()), missing_funding=int(uncertain.sum()),
                                   missing_price_usd=z.usd[missing].sum(),
                                   missing_funding_usd=z.usd[uncertain].sum(),
                                   net_usd=total.sum(), return_initial=total.sum()/10000,
                                   unknown_price_breakeven=-total[~missing].sum()/z.usd[missing].sum()))
    return report


def main():
    plans = {s: pd.read_parquet(OUT / f"{s}_orders.parquet") for s in ["plain", "peer", "legacy"]}
    names = sorted(set().union(*(set(f[f.start >= END-pd.Timedelta(hours=24)].symbol) for f in plans.values())))
    with ThreadPoolExecutor(3) as pool:
        sources = {s: (sha, z) for s, sha, z in pool.map(extra, names)}
    signals = read_events()[["symbol", "decision", "turnover"]].copy()
    signals["start"] = signals.decision+pd.Timedelta(hours=1)
    summaries, details = [], []
    for name, f in plans.items():
        corrected = adjust(f, sources)
        summaries.extend(sensitivity(name, corrected, signals))
        details.append(corrected.assign(model=name))
    pd.concat(details).to_csv(RESULTS / "boundary_exits.csv", index=False)
    x = pd.DataFrame(summaries)
    x.to_csv(RESULTS / "boundary.csv", index=False)
    print(x[(x.fee == 10) & (x.unknown_funding_bp == 30)].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
