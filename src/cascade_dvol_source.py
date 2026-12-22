"""Recover pinned public BTC/ETH DVOL hourly bars, comparing overlapping records."""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cascade_large import DEST

LOCAL = Path("outputs/cascade_dvol.parquet")
PRIMARY = "randypng/deribit-history"
CHECK = "arthurchagas1/Latent-Regime-Bias-Auditing-for-Volatility-Forecasting"
PINS = {
    "BTC": ("b458389db897eed6d577526f194955fb8ff87e51", "d335ebe19db1923386fcae6b5134dc5b47c17c77"),
    "ETH": ("7047d7a4ef888d6ea090bc89c0d3128c024349d4", "be5f3ec33409642e54119437590a3c01c1fb8a82"),
}


def fetch(repo, sha):
    url = f"https://api.github.com/repos/{repo}/git/blobs/{sha}"
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    b = base64.b64decode(r.json()["content"])
    if hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest() != sha:
        raise ValueError("Wrong blob")
    frame = pd.read_csv(io.BytesIO(b))
    t = pd.DatetimeIndex(
        pd.to_datetime(frame["time_utc" if repo == PRIMARY else "datetime_utc"], utc=True)
    )
    if not t.equals(t.floor("h")) or t.has_duplicates:
        raise ValueError("Invalid DVOL clock")
    s = frame.set_index(t).sort_index().close
    if not np.isfinite(s).all() or not (s > 0).all():
        raise ValueError("Bad index level")
    return s, dict(
        url=url,
        sha256=hashlib.sha256(b).hexdigest(),
        start=str(s.index.min()),
        end=str(s.index.max()),
        hours=len(s),
    )


def main():
    data, meta = {}, {}
    for coin, (first, second) in PINS.items():
        a, one = fetch(PRIMARY, first)
        b, two = fetch(CHECK, second)
        d = (a - b).abs().dropna()
        meta[coin] = dict(
            primary=one, check=two, common=len(d), agree=int((d < 1e-8).sum()), max_diff=d.max()
        )
        print(coin, meta[coin], flush=True)
        if len(d) < 10000 or (d < 1e-8).mean() < 0.95:
            raise ValueError("Inconsistent archives")
        data[coin] = a.iloc[:-1]
    out = pd.DataFrame(data).asfreq("h")
    LOCAL.parent.mkdir(exist_ok=True, parents=True)
    out.to_parquet(LOCAL)
    (DEST / "iv_source.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
