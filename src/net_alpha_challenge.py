"""Adversarial checks for the exploratory mix, retaining the original minute execution rules."""
import hashlib

import numpy as np
import pandas as pd

from net_alpha_audit import source
from net_alpha_diversify import metrics
from net_alpha_engine import market, spread_frame
from net_alpha_fills import capacities, simulate
from net_alpha_limits import directional
from net_alpha_transfer import DEST, models


def add_windows(x):
    x = x.sort_values(["symbol", "day"]).copy()
    g = x.groupby("symbol")
    for n in [21, 35]:
        ok = (x.day - g.day.shift(n-1)).eq(pd.Timedelta(days=n-1))
        x[f"ret{n}"] = g.r1.rolling(n).sum().reset_index(level=0, drop=True).where(ok)
    return x


def main():
    x, t = source()
    x = add_windows(x)
    rows = []
    history = pd.read_csv(DEST/"minute.csv")
    archive = pd.read_csv(DEST/"assets.csv.gz")
    for yr in (2025, 2026):
        m, f = market(x, t, "all", yr)
        cube = capacities(m, yr)
        weights = models(m, f)
        ref = simulate(m, weights["persistent"], cube, 10000).net
        def record(label, name, w, cap):
            trace = []
            z = simulate(m, w, cube, 10000, cap=cap, attribution=trace)
            a = np.stack(trace)
            rows.append(dict(year=yr, case=label, name=name, peak=abs(a[:, 1]).max(),
                             **metrics(z, a[:, 0], ref, m.symbols)))
        record("scale75", "persistent", .75*weights["persistent"], None)
        for n in [21, 35]:
            trend = directional(spread_frame(m, f, f[f"ret{n}"]), m.sigma)
            record(f"window{n}", "trend", trend, None)
            record(f"window{n}", "mix", .75*weights["spread"]+.25*trend, .0125)
        for v in [.15, .35]:
            record(f"trend{int(100*v)}pct", "mix", (1-v)*weights["spread"]+v*weights["trend28"], .0125)
        for v in [.01, .015]:
            record(f"cap{int(10000*v)}bp", "mix", weights["mix75"], v)
        groups = {}
        for seed in range(3):
            ids = {s: int.from_bytes(hashlib.sha256(f"transfer/{seed}/{s}".encode()).digest()[:8],
                                     "big") % 5 for s in m.symbols}
            for k in range(5):
                groups[f"omit_{seed}_{k}"] = [s for s in m.symbols if ids[s] == k]
        for name in ["persistent", "mix75"]:
            top = history[(history.year == yr) & (history.name == name)].top5.item()
            groups["hindsight_"+name] = top.split()
        if yr == 2026:
            past = archive[(archive.year == 2025) & (archive.name == "mix75")]
            groups["prior5"] = past.nlargest(5, "net").symbol.tolist()
        for label, excluded in groups.items():
            books = models(m, f[~f.symbol.isin(excluded)])
            for name in ("persistent", "trend28", "mix75"):
                if np.any(books[name][:, np.isin(m.symbols, excluded)]):
                    raise ValueError("Excluded asset in target")
                record(label, name, books[name], .0125 if name == "mix75" else None)
        pd.DataFrame(rows).to_csv(DEST/"challenge.csv", index=False)
        cube = None
        print(yr, flush=True)


if __name__ == "__main__":
    main()

