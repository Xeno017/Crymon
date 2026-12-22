"""A point-in-time monthly rotation for testing price and volume shocks only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from cascade_minute import CACHE, OUT, extract

STORE = Path("outputs/cascade")
RANKS = [*range(1, 13), 20, 30, 40, 50]


def one(job):
    s, start, eligible = job
    month = start.strftime("%Y-%m")
    path = STORE / f"{month}_{s}.parquet"
    if not path.exists():
        empty = pd.DataFrame(columns=["event", "sum", "size", "t"])
        try:
            table, meta = extract(
                s,
                eligible,
                empty,
                start + pd.Timedelta(days=1),
                start + pd.offsets.MonthBegin() - pd.Timedelta(minutes=70),
                [month],
            )
        except requests.RequestException as exc:
            return dict(symbol=s, month=month, sha256="", status=str(exc)[:120])
        table = table.drop(columns=["long", "short", "long_n", "short_n"])
        table.to_parquet(path, compression="zstd", index=False)
        path.with_suffix(".sha").write_text(meta[0]["sha256"])
    return dict(symbol=s, month=month, sha256=path.with_suffix(".sha").read_text(), status="ok")


def main():
    STORE.mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet(CACHE / "signals.parquet")
    x = x[x.eligible]
    days = {s: g.day for s, g in x.groupby("symbol")}
    jobs = []
    for start in pd.date_range("2023-04-01", "2026-11-01", freq="MS", tz="UTC"):
        ranked = x[x.day.eq(start)].sort_values(["volume28", "symbol"], ascending=[False, True])
        for rank in RANKS:
            if rank <= len(ranked):
                s = ranked.symbol.iloc[rank - 1]
                jobs.append((s, start, days[s]))
    rows = []
    with ThreadPoolExecutor(5) as pool:
        for i, row in enumerate(pool.map(one, jobs), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(i, len(jobs), sum(r["status"] != "ok" for r in rows), flush=True)
                pd.DataFrame(rows).to_csv(OUT / "history_sources.csv", index=False)


def load():
    source = pd.read_csv(OUT / "history_sources.csv")
    return pd.concat(
        [
            pd.read_parquet(STORE / f"{r.month}_{r.symbol}.parquet")
            for r in source.itertuples()
            if r.status == "ok"
        ],
        ignore_index=True,
    )


if __name__ == "__main__":
    main()
