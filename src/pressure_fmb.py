"""Daily Fama-MacBeth diagnostic for 14-day buy pressure."""
import numpy as np
import pandas as pd

from net_alpha_data import CACHE

CONTROLS = ["r1", "r7", "r28", "logliq", "vol14", "beta"]


def nw(x, lag=14):
    x = np.asarray(x, dtype=float)
    a = x - x.mean()
    var = a @ a
    for i in range(1, min(lag + 1, len(a))):
        var += 2 * (1 - i / (lag + 1)) * (a[i:] @ a[:-i])
    return x.mean() / (np.sqrt(var) / len(a)) if var > 0 else np.nan


def study():
    keys = ["symbol", "day"]
    cols = keys + ["flow1", "eligible", "volume28"] + CONTROLS
    x = pd.read_parquet(CACHE / "signals.parquet", columns=cols).sort_values(keys)
    g = x.groupby("symbol")
    x["pressure"] = g.flow1.transform(lambda a: a.rolling(14).mean())
    valid = g.day.diff(13).eq(pd.Timedelta(days=13))
    x = x[valid & x.eligible & x.volume28.ge(1e7) & x.day.ge("2025-01-01")].copy()
    y = pd.read_parquet(CACHE / "execution.parquet", columns=keys + ["lag", "px"])
    y = y[y.lag.eq(1)].set_index(keys).px
    factors = ["pressure"] + CONTROLS
    ix = pd.MultiIndex.from_frame(x[keys])
    x["price"] = y.reindex(ix).to_numpy()
    rows = []
    for h in (1, 7):
        end = x.day + pd.Timedelta(days=h)
        future = y.reindex(pd.MultiIndex.from_arrays([x.symbol, end])).to_numpy()
        x["ret"] = (future / x.price - 1) * 10000
        z = x[end.le("2026-11-30")].replace([np.inf, -np.inf], np.nan)
        for day, a in z.groupby("day"):
            b = a.dropna(subset=factors + ["ret"])
            if len(b) < 25:
                continue
            ranks = b[factors].rank(pct=True)
            ranks -= ranks.mean()
            for n in (1, len(factors)):
                design = np.column_stack([np.ones(len(b)), ranks.iloc[:, :n]])
                coef, _, rank, _ = np.linalg.lstsq(design, b.ret, rcond=None)
                if rank == n + 1:
                    rows.append((day, h, n, coef[1], len(a) - len(b)))
    return pd.DataFrame(rows, columns=["day", "h", "n", "bp", "excluded"])


if __name__ == "__main__":
    df = study()
    for key, a in df.groupby(["h", "n"]):
        for year, b in [("all", a), *a.groupby(a.day.dt.year)]:
            print(key, year, len(b), round(b.bp.mean(), 3), round(nw(b.bp), 2),
                  b.excluded.sum())
