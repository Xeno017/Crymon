"""Exploratory unified books with actual minute activity vs theoretical hourly orders."""
import numpy as np
import pandas as pd

from net_alpha_audit import portfolio, source
from net_alpha_data import RESULTS
from net_alpha_engine import account, market, summarize
from net_alpha_fills import capacities, simulate
from net_alpha_screen import intervals


def annual(z):
    x = summarize(z)
    x.update(intervals(z, 35, draws=10000))
    x["lo56"] = intervals(z, 35, block=56, draws=10000)["lo"]
    x["stress30"] = z.net.sum()-.002*z.turnover.sum()
    x["no_funding"] = z.net.sum()+z.paid.sum()
    x["peak"] = z.gross_exposure.max()
    x["worst_quarter"] = z.net.groupby(z.index.strftime("%Y")+z.index.quarter.astype(str)).sum().min()
    if "drift" in z and z.requested.sum() > 0:
        x["drift"] = z.drift.sum()
        x["fill"] = 1-z.unfilled.sum()/z.requested.sum()
        x["forced"] = z.forced.sum()
        x["orders"] = z.orders.sum()
        x["partial"] = z.partial.sum()
    return x


def main():
    summary, ledger, attr = [], [], []
    for year in [2021, 2022, 2023, 2024, 2025, 2026]:
        if year == 2021:
            signals, trades = source(True)
        if year == 2023:
            signals, trades = source()
        m, f = market(signals, trades, "all", year)
        alt, _ = market(signals, trades, "all", year, clock=5)
        tape = capacities(m, year) if year >= 2025 else None
        weights = {name: portfolio(m, f, name)[1] for name in
                   ("persistent", "nonlottery", "flow_liquid")}
        weights["equal_mix"] = (weights["persistent"] + weights["nonlottery"])/2
        for name, w in weights.items():
            base, d = account(m,w,detail=True)
            syms = pd.DataFrame(dict(symbol=m.symbols, gain=d["pnl"].sum(axis=0),
                                     peak=np.abs(d["notional"]).max(axis=0),
                                     price=d["price"].sum(axis=0), paid=d["paid"].sum(axis=0)))
            attr.append(syms[syms.peak > 0].assign(year=year, factor=name))
            table = dict(hour=base, late4=account(alt,w), late24=account(m,w,delay=1),
                         loss100=account(m,w,gap_loss=1), capped=account(m,np.clip(w,-.01,.01)),
                         cashlate=account(m,w,late=True))
            if tape is not None:
                for tag, size, window, frac in [("minute",10000,5,.1),("thin",10000,5,.01),
                                                ("large",100000,5,.1),("patient",10000,30,.1)]:
                    table[tag] = simulate(m,w,tape,size,window,frac)
            for tag, z in table.items():
                key = dict(year=year, factor=name, scenario=tag)
                row = annual(z)
                if tag == "hour":
                    row["ex5"] = row["net"]-syms.gain.nlargest(5).sum()
                    row["no_receipts"] = row["net"]+np.minimum(d["paid"],0.).sum()
                summary.append(dict(**key, **row))
                if tag in ["minute","hour"]:
                    ledger.append(z.reset_index(names="day").assign(**key))
        del tape
        print(year,flush=True)
    paths = pd.concat(ledger,ignore_index=True)
    for (scenario,name), g in paths[paths.year >= 2025].groupby(["scenario","factor"]):
        z = g.set_index("day").sort_index()
        summary.append(dict(factor=name, year="pooled", scenario=scenario, **annual(z)))
    pd.DataFrame(summary).to_csv(RESULTS/"unified.csv",index=False)
    paths.to_csv(RESULTS/"unified_daily.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(attr).to_csv(RESULTS/"unified_assets.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    main()