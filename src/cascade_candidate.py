"""Post hoc asymmetric allocation. Two separately charged sleeves, no internal crossing."""

import numpy as np
import pandas as pd

from cascade_test import BEGIN, OUT, STOP, execute, load, reference, select, summary
from net_alpha_pairs import interval


def replay(cut, hold, output):
    frames, rows = [], []
    for src, x in [("history", load()), ("snapshot", pd.read_parquet(OUT / "events.parquet"))]:
        ref = reference().loc[BEGIN:STOP]
        if src == "snapshot":
            ref = ref.loc["2026-07-13":"2026-08-06"]
        x = x[
            x.t.between(
                ref.index[0] + pd.Timedelta(hours=1),
                ref.index[-1] + pd.Timedelta(hours=22, minutes=49),
            )
        ].reset_index(drop=True)
        hit = (x.ret.abs() >= cut) & (x.ret.abs() >= 4 * x.sigma) & (x.ratio >= 4)
        v = dict(
            dip=(hit & (x.ret < 0)).astype(float), upside_follow=(hit & (x.ret > 0)).astype(float)
        )
        for lag in [6, 8]:
            fills = []
            for name in ["dip", "upside_follow"]:
                y = select(x, v[name]).assign(budget=50.0)
                z = execute(y, lag, hold)
                fills.append(z.assign(leg=name))
            z = pd.concat(fills).sort_values("t")
            frames.append(z.assign(source=src, delay=lag - 5))
            periods = {"all": ref}
            if src == "history":
                periods.update({str(k): p for k, p in ref.groupby(ref.index.year)})
                periods["recent"] = ref[ref.index.year >= 2025]
            for period, g in periods.items():
                a = z[z.day.isin(g.index)]
                pnl = a.groupby("day").net.sum() / 10000
                lo, hi = interval(
                    pnl.reindex(g.index, fill_value=0.0).to_numpy(), min(14, len(g) // 3)
                )
                path = np.r_[0.0, a.groupby("t").net.sum().cumsum() / 10000]
                rows.append(
                    dict(
                        exit_dd=(path - np.maximum.accumulate(path)).min(),
                        source=src,
                        delay=lag - 5,
                        period=period,
                        lo=lo,
                        hi=hi,
                        active_pressure=pnl.corr(g.persistent),
                        active_trend=pnl.corr(g.trend28),
                        joint=(a.net + a.paid - 0.001 * a.turnover).sum() / 10000,
                        **summary(a, g),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / f"{output}.csv", index=False)
    pd.concat(frames).to_csv(
        OUT / f"{output}_fills.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    replay(0.05, 60, "candidate")
