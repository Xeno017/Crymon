"""Mark the four comparable replays on identical minute closes."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from cascade_large_path import DEST, verify


def main():
    ledger = pd.read_csv(DEST / "threshold_fills.csv.gz", parse_dates=["t"])
    if ledger.partial.any() or ledger.missing.any():
        raise ValueError("Minute audit requires complete exits")
    base = ledger.drop_duplicates(["t", "symbol"]).copy()
    base["month"] = base.t.dt.strftime("%Y-%m")
    with ThreadPoolExecutor(4) as pool:
        marks = pd.concat(pool.map(verify, base.groupby(["symbol", "month"])), ignore_index=True)
    marks["ret"] = marks.open_pnl / marks["size"]
    rows = []
    for name, z in ledger.groupby("rule"):
        z = z.assign(entry=z.t + pd.Timedelta(minutes=6))
        paths = marks.drop(columns=["size"]).merge(
            z[["symbol", "entry", "size", "gross"]], on=["symbol", "entry"], validate="m:1"
        )
        assert len(paths) == len(z) * 60
        np.testing.assert_allclose(
            paths["size"] * (paths.exit / paths.price - 1), paths.gross, atol=1e-8
        )
        for year in ["all", 2023, 2024, 2025, 2026]:
            frame = paths if year == "all" else paths[paths.entry.dt.year == year]
            trades = z if year == "all" else z[z.entry.dt.year == year]
            realized = trades.groupby(trades.entry + pd.Timedelta(minutes=60)).net.sum()
            unrealized = (frame["ret"] * frame["size"]).groupby(frame.t).sum()
            times = realized.index.union(unrealized.index).sort_values()
            value = realized.reindex(times, fill_value=0.0).cumsum() + unrealized.reindex(
                times, fill_value=0.0
            )
            np.testing.assert_allclose(value.iloc[-1], trades.net.sum(), atol=1e-9)
            dd = (value - value.cummax().clip(lower=0)) / 10000
            rows.append(
                dict(
                    rule=name,
                    period=year,
                    minute_dd=dd.min(),
                    at=dd.idxmin(),
                    peak=frame.groupby("t")["size"].sum().max() / 10000,
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "threshold_path.csv", index=False)


if __name__ == "__main__":
    main()
