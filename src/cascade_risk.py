"""Audit the fixed-size candidate under longer symbol embargoes and actual snapshot labels."""

import numpy as np
import pandas as pd

from cascade_test import BEGIN, OUT, STOP, reference, summary


def restrict(frame, hours):
    # Scheduled trades only. No backfill for skipped signals.
    live, ids = {}, []
    for i, s, t in frame[["symbol", "t"]].itertuples():
        if t >= live.get(s, t):
            ids.append(i)
            live[s] = t + pd.Timedelta(hours=hours)
    return frame.loc[ids]


def main():
    x = pd.read_csv(OUT / "candidate_fills.csv.gz", parse_dates=["t", "day"]).sort_values("t")
    ref = reference().loc[BEGIN:STOP]
    rows = []
    for delay in [1, 3]:
        all_rows = x[(x.delay == delay) & x.source.eq("history")]
        for hours in [0, 1, 24, 168, 720]:
            z = restrict(all_rows, hours)
            for period, dates in [("all", ref), *ref.groupby(ref.index.year)]:
                a = z[z.day.isin(dates.index)]
                starts = pd.Series(a["size"].values, index=a.t)
                gross = (
                    pd.concat([starts, -starts.shift(freq="60min")]).groupby(level=0).sum().cumsum()
                )
                top = a.groupby("symbol").net.sum().nlargest(2)
                rows.append(
                    dict(
                        period=period,
                        delay=delay,
                        embargo=hours,
                        peak=gross.max() / 10000,
                        ex2=(a.net.sum() - top.sum()) / 10000,
                        top=" ".join(top.index),
                        **summary(a, dates),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "embargo.csv", index=False)
    e = pd.read_parquet(OUT / "events.parquet")
    y = x[x.source.eq("snapshot")].merge(e, on=["symbol", "t"], validate="m:1")
    sells = y.ret < 0
    y["tag"] = np.where(
        sells,
        (y.long_n >= 3) & (y.long >= 10000) & (y.long >= 2 * y.short),
        (y.short_n >= 3) & (y.short >= 10000) & (y.short >= 2 * y.long),
    )
    y.groupby(["delay", "tag", "leg"]).net.agg(["size", "sum", "mean"]).to_csv(
        OUT / "snapshot_split.csv"
    )


if __name__ == "__main__":
    main()
