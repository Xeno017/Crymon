"""Matched-day comparisons with joint cost stress and circular block resampling."""
import numpy as np
import pandas as pd

from net_alpha_report import RESULTS


def interval(values, block, seed=204803, draws=10000):
    """Bootstrap the sample total, preserving complete adjacent blocks within the window."""
    n = len(values)
    rng = np.random.default_rng(seed)
    prefix = np.r_[0., np.cumsum(np.tile(values, 2))]
    size, tail = divmod(n, block)
    starts = rng.integers(0, n, size=(draws, size + 1))
    lengths = np.r_[np.full(size, block), tail]
    return np.quantile((prefix[starts + lengths] - prefix[starts]).sum(axis=1), [.025, .975])


def main():
    x = pd.read_csv(RESULTS / "unified_daily.csv.gz").query("scenario == 'minute'").copy()
    x["day"] = pd.to_datetime(x.day, utc=True)
    x["no_funding"] = x.net + x.paid
    x["joint"] = x.no_funding - .001 * x.turnover
    stats = []
    for mode in ["net", "no_funding", "joint"]:
        panel = x.pivot(index="day", columns="factor", values=mode)
        if panel.isna().any().any() or len(panel) != 699:
            raise ValueError("Missing matched days")
        for name in panel:
            for ref in ["cash", "persistent"]:
                if ref == name:
                    continue
                v = panel[name] - (panel[ref] if ref != "cash" else 0)
                monthly = v.resample("ME").sum()
                a, b = interval(v.to_numpy(), 28)
                c, d = interval(v.to_numpy(), 56)
                stats.append(dict(mode=mode, factor=name, reference=ref, total=v.sum(),
                                  first=v.loc["2025"].sum(), second=v.loc["2026"].sum(),
                                  positive_months=(monthly > 0).sum(), worst90=v.rolling(90).sum().min(),
                                  without_best_month=v.sum() - monthly.max(),
                                  lo28=a, hi28=b, lo56=c, hi56=d))
    pd.DataFrame(stats).to_csv(RESULTS / "paired.csv", index=False)


if __name__ == "__main__":
    main()
