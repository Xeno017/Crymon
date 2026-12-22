"""Resample entire UTC entry days together, including idle days."""

import numpy as np
import pandas as pd

from cascade_test import OUT, TRUE_START, TRUE_STOP


def compare(x, days):
    rng = np.random.default_rng(20261222)
    samples = rng.integers(0, len(days), (10000, len(days)))

    def bp(mask):
        daily = x[mask].groupby("date")[["net", "size"]].sum().reindex(days, fill_value=0)
        money = daily.to_numpy()[samples].sum(axis=1)
        return np.divide(
            10000 * money[:, 0],
            money[:, 1],
            out=np.full(len(samples), np.nan),
            where=money[:, 1] > 0,
        )

    a = bp((x.rise > 0) & (x.follow < 0))
    b = bp((x.rise > 0) & (x.follow >= 0))
    result = {}
    for name, v in [("cool", a), ("other", b), ("difference", a - b)]:
        result[name + "_lo"], result[name + "_hi"] = np.nanquantile(v, [0.025, 0.975])
        result[name + "_valid"] = np.isfinite(v).sum()
    return result


if __name__ == "__main__":
    orders = pd.read_csv(OUT / "wait_orders.csv.gz")
    orders["date"] = pd.to_datetime(orders.entry, utc=True).dt.floor("D")
    days = pd.date_range(TRUE_START, TRUE_STOP)
    rows = [
        dict(pool=p, hold=h, rule=r, **compare(x, days))
        for (p, h, r), x in orders.groupby(["pool", "hold", "rule"])
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "wait_intervals.csv", index=False)
    print(out[out.hold == 60].round(2).to_string(index=False))
