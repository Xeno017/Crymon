"""Check synchronized exposure, turnover, timing and transfer across rank slices."""

import numpy as np
import pandas as pd

from cascade_test import BEGIN, OUT, STOP, execute, load, reference, select, summary


def main():
    x = load()
    x = x[x.t.between(BEGIN + pd.Timedelta(hours=1), STOP + pd.Timedelta(hours=22, minutes=49))]
    manifest = pd.read_csv(OUT / "history_sources.csv")
    manifest["slot"] = manifest.groupby("month").cumcount() + 1
    x = x.assign(month=x.t.dt.strftime("%Y-%m")).merge(
        manifest, on=["month", "symbol"], validate="m:1"
    )
    ref = reference().loc[BEGIN:STOP]
    rows = []
    for cut in [0.03, 0.04, 0.05]:
        shock = (x.ret.abs() >= cut) & (x.ret.abs() >= 4 * x.sigma) & (x.ratio >= 4)
        for leg, mask in [("all", True), ("top12", x.slot <= 12), ("other4", x.slot > 12)]:
            a = x[shock & mask]
            for lag in [6, 8]:
                for hold in [5, 15, 60]:
                    sides = []
                    for s in [-1, 1]:
                        y = select(a, a.ret.mul(s).gt(0).astype(float)).assign(budget=50.0)
                        sides.append(execute(y, lag, hold))
                    z = pd.concat(sides)
                    for k, dates in [("all", ref), *ref.groupby(ref.index.year)]:
                        g = z[z.day.isin(dates.index)]
                        path = np.r_[0.0, g.groupby("t").net.sum().cumsum() / 10000]
                        rows.append(
                            dict(
                                period=k,
                                threshold=cut,
                                roster=leg,
                                hold=hold,
                                delay=lag - 5,
                                exit_dd=(path - np.maximum.accumulate(path)).min(),
                                **summary(g, dates),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "validation.csv", index=False)


if __name__ == "__main__":
    main()
