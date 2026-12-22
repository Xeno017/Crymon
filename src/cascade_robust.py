"""Tail audit. All specifications here were designed after the first screen."""

import numpy as np
import pandas as pd

from cascade_test import BEGIN, OUT, STOP, execute, load, reference, select, summary
from net_alpha_pairs import interval


def variants(x):
    side = np.sign(x.ret)
    big = (x.ret.abs() >= 4 * x.sigma) & (x.ratio >= 4)
    base = big & (x.ret.abs() >= 0.04)
    simultaneous = base.groupby(x.t).transform("sum")
    # Sum entry budgets across coincident signals before seeing execution.
    extreme = -side.where(base)
    return dict(
        base=extreme,
        lower=-side.where(big & (x.ret.abs() >= 0.03)),
        higher=-side.where(big & (x.ret.abs() >= 0.05)),
        dip=extreme.where(side < 0),
        spike=extreme.where(side > 0),
        isolated=extreme.where(simultaneous == 1),
        many=extreme.where(simultaneous >= 3),
        recovery=extreme.where((x.recovery - 0.5) * side < 0.15),
        near_edge=extreme.where((x.recovery - 0.5) * side >= 0.15),
        stretched=extreme.where(x.past * side > 0.01),
        counter=extreme.where(x.past * side < 0),
        liquid=extreme.where(x.volume / x.ratio >= 100000),
        capped=extreme,
        buy_both=extreme.abs(),
        upside_follow=-extreme.where(side > 0),
        buy_lower=side.abs().where(big & (x.ret.abs() >= 0.03)),
        buy_higher=side.abs().where(big & (x.ret.abs() >= 0.05)),
    )


def audit(x, real):
    ref = reference().loc[BEGIN:STOP]
    if real:
        ref = ref.loc["2026-07-13":"2026-08-06"]
    x = x[
        x.t.between(
            ref.index[0] + pd.Timedelta(hours=1), ref.index[-1] + pd.Timedelta(hours=22, minutes=49)
        )
    ].reset_index(drop=True)
    rows, fills = [], []
    for name, sig in variants(x).items():
        y = select(x, sig)
        if name == "capped":
            y = y.assign(budget=100 / y.groupby("t").symbol.transform("size"))
        for lag in [6, 8]:
            z = execute(y, lag, 15)
            if name in ("base", "dip", "buy_both", "upside_follow"):
                fills.append(z.assign(name=name, delay=lag - 5))
            for key, g in [("all", ref), *ref.groupby(ref.index.year)]:
                if real and key != "all":
                    continue
                a = z[z.day.isin(g.index)]
                stats = summary(a, g)
                daily = a.groupby("day").net.sum().reindex(g.index, fill_value=0.0) / 10000
                lo, hi = interval(daily.to_numpy(), min(14, len(g) // 3))
                rows.append(
                    dict(
                        period=key,
                        name=name,
                        delay=lag - 5,
                        lo=lo,
                        hi=hi,
                        months=(daily.resample("ME").sum() > 0).sum(),
                        worst_day=daily.min(),
                        **stats,
                    )
                )
    label = "recent" if real else "long"
    pd.DataFrame(rows).to_csv(OUT / f"{label}_audit.csv", index=False)
    pd.concat(fills).to_csv(
        OUT / f"{label}_fills.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    audit(pd.read_parquet(OUT / "events.parquet"), True)
    audit(load(), False)
