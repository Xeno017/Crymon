"""Aggregate sampled Binance liquidations. Source ochinimus, CC BY 4.0."""

import hashlib
import io
import json

import pandas as pd
import requests

from net_alpha_data import RESULTS

OUT = RESULTS / "cascade"
FILE = "liquidations_full_20260807.csv"
SHA = "c07351b498ea8cbe6e3255cff25f9d5bafd1b48c54019bd67ddeda7d2dc853c8"
REPO = "datasets/ochinimus/crypto-liquidation-ticks"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for host in ("huggingface.co", "hf-mirror.com"):
        try:
            r = requests.get(f"https://{host}/{REPO}/resolve/main/{FILE}", timeout=(10, 90))
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() == SHA:
                break
        except requests.RequestException:
            continue
    else:
        raise ValueError("Could not retrieve pinned archive")
    parts = []
    for x in pd.read_csv(io.BytesIO(r.content), chunksize=100000):
        parts.append(x[x.exchange.eq("binance")].copy())
    x = pd.concat(parts)
    assert len(x) == 859499 and (x.usd >= 0).all()
    print(x.event.value_counts(), x.symbol.nunique(), x.duplicated().sum(), flush=True)
    x["t"] = pd.to_datetime(x.ts_ms, unit="ms", utc=True)
    assert set(x.event) == {"long_liquidated", "short_liquidated"}
    a = x.groupby([x.t.dt.floor("5min"), "symbol", "event"]).usd.agg(["sum", "size"])
    a.to_parquet(OUT / "snapshots.parquet", compression="zstd")
    n = x.set_index("t").resample("5min").size()
    print(n.describe(), n[n == 0].head(), x.t.min(), x.t.max())
    meta = dict(
        source=f"https://huggingface.co/{REPO}",
        creator="ochinimus",
        license="CC BY 4.0",
        filename=FILE,
        sha256=SHA,
        rows=len(x),
        symbols=x.symbol.nunique(),
        duplicates=int(x.duplicated().sum()),
        start=str(x.t.min()),
        end=str(x.t.max()),
        empty_bins=int((n == 0).sum()),
        changes="Binance only, UTC 5-minute notional sums and print counts per symbol and side.",
    )
    (OUT / "source.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
