"""Independent cross-check of historical fills against signed-side minute VWAP."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from cascade_large import DEST
from recovery_source import archive


def verify(job):
    (s, month), g = job
    bars, sha = archive(s, month, "klines")
    bars.index = pd.to_datetime(bars.open_time, unit="ms", utc=True)
    path = []
    for r in g.itertuples():
        start = r.t + pd.Timedelta(minutes=6)
        end = start + pd.Timedelta(minutes=60)
        a, b = bars.loc[start], bars.loc[end]
        buy = a.taker_buy_quote_volume / a.taker_buy_volume
        sell = (b.quote_volume - b.taker_buy_quote_volume) / (b.volume - b.taker_buy_volume)
        np.testing.assert_allclose(r.size * (sell / buy - 1), r.gross, atol=1e-8)
        held = bars.loc[start:end].iloc[:-1]
        if len(held) != 60:
            raise ValueError("Incomplete price path")
        # Book round-trip costs on exit and mark to each minute close before that.
        path.append(
            pd.DataFrame(
                dict(
                    t=held.index,
                    open_pnl=r.size * (held.close / buy - 1),
                    size=r.size,
                    symbol=s,
                    entry=start,
                    price=buy,
                    exit=sell,
                    low=held.low.min() / buy - 1,
                    sha=sha,
                )
            )
        )
    return pd.concat(path, ignore_index=True)


def main():
    all_fills = pd.read_csv(DEST / "fills.csv.gz", parse_dates=["t"])
    base = all_fills.query("model=='candidate' and delay==1 and pool=='ten'").copy()
    base["month"] = base.t.dt.strftime("%Y-%m")
    with ThreadPoolExecutor(4) as pool:
        marks = pd.concat(pool.map(verify, base.groupby(["symbol", "month"])), ignore_index=True)
    marks.drop_duplicates(["symbol", "entry"])[
        ["symbol", "entry", "price", "exit", "low", "sha"]
    ].to_csv(DEST / "checked_prices.csv", index=False)
    stats = []
    for name in ("ten", "literal"):
        z = all_fills.query("model=='candidate' and delay==1 and pool==@name").copy()
        z["entry"] = z.t + pd.Timedelta(minutes=6)
        paths = marks.merge(z[["symbol", "entry"]], on=["symbol", "entry"], validate="m:1")
        assert len(paths) == len(z) * 60
        booked = z.groupby(z.entry + pd.Timedelta(minutes=60)).net.sum()
        values = paths.groupby("t").open_pnl.sum()
        dates = booked.index.union(values.index).sort_values()
        total = booked.reindex(dates, fill_value=0).cumsum() + values.reindex(dates, fill_value=0)
        dd = (total - total.cummax().clip(lower=0)) / 10000
        np.testing.assert_allclose(total.iloc[-1], z.net.sum())
        stats.append(
            dict(
                pool=name,
                minute_dd=dd.min(),
                at=dd.idxmin(),
                peak=paths.groupby("t")["size"].sum().max() / 10000,
                worst_trade_low=paths.low.min(),
            )
        )
    print(pd.DataFrame(stats))
    pd.DataFrame(stats).to_csv(DEST / "path.csv", index=False)


if __name__ == "__main__":
    main()
