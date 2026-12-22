"""Rolling age groups and spot-confirmed additional archive names. All results exploratory."""
import argparse

import numpy as np
import pandas as pd

from net_alpha_audit import scores
from net_alpha_data import CACHE, RESULTS, universe
from net_alpha_engine import account, book_weights, market, panels, spread_frame, summarize
from net_alpha_execution import one
from net_alpha_features import GRID, ROOT, build, digest, load_bars
from net_alpha_flow import extend
from net_alpha_screen import intervals
from recovery_events import inventory


def extra():
    import net_alpha_execution
    import net_alpha_features
    folder = ROOT/"outputs/net_alpha/hourly"
    folder.mkdir(parents=True, exist_ok=True)
    net_alpha_features.BARS = net_alpha_execution.BARS = folder
    roster = pd.read_csv(RESULTS/"debut.csv")
    inv = inventory("binance_usdt_2023_2026")
    inv = inv[inv.symbol.isin(roster[roster.spot_month.notna()].symbol)].copy()
    inv["cohort"] = "extra"
    old = universe()
    btc = load_bars(old[old.symbol == "BTCUSDT"], GRID)
    key = digest(ROOT/"outputs/historical_prices_binance_usdt_2023_2026_content.csv")
    fs, ts = [], []
    for s, g in inv.groupby("symbol"):
        fs.append(build(s, g, btc, key))
        ts.append(one(s, False))
    if fs:
        pd.concat(fs, ignore_index=True).to_parquet(ROOT/"outputs/net_alpha/new_features.parquet", index=False)
        pd.concat(ts, ignore_index=True).to_parquet(ROOT/"outputs/net_alpha/new_quotes.parquet", index=False)
    print(len(fs), "extra reconstructed")


def dataset(early):
    if early:
        x = pd.read_parquet(CACHE/"early_signals.parquet")
        y = pd.read_parquet(CACHE/"early_execution.parquet")
    else:
        x, y = panels()
        if (ROOT/"outputs/net_alpha/new_features.parquet").exists():
            x = pd.concat([x, pd.read_parquet(ROOT/"outputs/net_alpha/new_features.parquet")], ignore_index=True)
            y = pd.concat([y, pd.read_parquet(ROOT/"outputs/net_alpha/new_quotes.parquet")], ignore_index=True)
    x = extend(x, y)
    roster = pd.read_csv(RESULTS/"debut.csv")
    z = x.merge(roster, on="symbol", validate="m:1", how="left")
    if z.debut.isna().any():
        raise ValueError("Unmapped contract histories")
    start = pd.to_datetime(z.debut, format="%Y-%m", utc=True)
    z["age"] = (z.day.dt.year-start.dt.year)*12+z.day.dt.month-start.dt.month
    authorized = z.day.dt.strftime("%Y-%m") > z.spot_month.fillna("9999-12")
    z.loc[z.cohort.eq("extra") & ~authorized, "eligible"] = False
    return z, y


def book(m, f, name, group, cutoff=25):
    if group == "age_split":
        return .5*book(m, f, name, "young")+.5*book(m, f, name, "established")
    if group == "young":
        g = f[f.age < 24]
    elif group == "established":
        g = f[f.age >= 24]
    elif group == "first_year":
        g = f[f.age < 12]
    elif group == "extra_only":
        g = f[f.cohort == "extra"]
        cutoff = 10
    elif group == "all":
        g = f
    else:
        raise ValueError(group)
    if g.empty:
        return np.zeros(m.shape())
    return book_weights(spread_frame(m,g,scores(g,name)),min_names=cutoff)


def compare(early):
    x, y = dataset(early)
    years = [2021,2022] if early else [2023,2024,2025,2026]
    results, ledger, attributes = [], [], []
    for year in years:
        m, f = market(x, y, "all", year)
        for name in ["persistent","nonlottery"]:
            groups = ["all","age_split","young","established","first_year"]
            if year == 2026:
                groups += ["extra_only"]
            for group in groups:
                w = book(m,f,name,group)
                if not np.any(w):
                    continue
                d, info = account(m,w,detail=True)
                actual = np.abs(info["notional"])
                c = info["pnl"].sum(axis=0)
                clipped = account(m,np.clip(w,-.01,.01))
                key = dict(year=year, factor=name, pool=group)
                result = dict(**key, **summarize(d), **intervals(d,35),
                              max_name=actual.max(), peak=actual.sum(axis=1).max(),
                              clipped=clipped.net.sum(), stress30=(d.net-d.turnover*.002).sum(),
                              ex_top5=c.sum()-np.sort(c)[-5:].sum(), no_carry=d.net.sum()+d.paid.sum())
                results.append(result)
                d["clipped"] = clipped.net
                ledger.append(d.reset_index(names="day").assign(**key))
                attrib = pd.DataFrame(dict(symbol=m.symbols,net=c,price=info["price"].sum(axis=0),
                                           signed_funding=-info["paid"].sum(axis=0),
                                           peak=actual.max(axis=0)))
                attributes.append(attrib[attrib.peak.gt(0)].assign(**key))
    prefix = "age_early" if early else "age"
    pd.DataFrame(results).to_csv(RESULTS/f"{prefix}.csv", index=False)
    pd.concat(ledger).to_csv(RESULTS/f"{prefix}_daily.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    pd.concat(attributes).to_csv(RESULTS/f"{prefix}_names.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    d = pd.DataFrame(results)
    print(d.pivot(index=["factor","pool"], columns="year",values="net").round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--early", action="store_true")
    args = p.parse_args()
    if not args.early:
        extra()
    compare(args.early)
