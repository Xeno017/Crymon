"""Pin and reduce Deribit snapshots without keeping large source files."""

import base64
import hashlib
import io
from pathlib import Path

import pandas as pd
import requests

from cascade_dvol_source import LOCAL, PRIMARY

CACHE = Path("outputs/otm")
OUT = Path("docs/results/otm")
REPO = "octiv-quant/deribit-storage"
PINS = {
    "BTC": "d82f57b33fcd1369fdfa6f7ec24eb67ed6c2d993",
    "ETH": "b1a03ff5eebedfd2d2ef4ac7b476da328c1d1608",
}


def signals():
    a = pd.read_parquet(LOCAL)
    a = a[a.index.hour == 6].asfreq("D")
    low = a <= a.shift().rolling(90).quantile(0.1)
    low.index = low.index.normalize()
    return low[low.index.day_of_week == 4]


def api(repo, path):
    r = requests.get(f"https://api.github.com/repos/{repo}/{path}", timeout=35)
    r.raise_for_status()
    return r.json()


def blob(repo, pin):
    b = base64.b64decode(api(repo, "git/blobs/" + pin)["content"])
    if hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() != pin:
        raise ValueError(pin)
    return b


def collect(day):
    dest = CACHE / (day + ".parquet")
    if dest.exists():
        return
    pinfile = CACHE / (day + ".txt")
    if not pinfile.exists():
        if (OUT / "pins.csv").exists():
            pin = pd.read_csv(OUT / "pins.csv").set_index("day").loc[day, "pin"]
        else:
            files = api(REPO, "contents/data/" + day)
            pin = next(f["sha"] for f in files if "T08-20-" in f["name"])
        pinfile.write_text(pin)
    pin = pinfile.read_text()
    x = pd.read_csv(
        io.BytesIO(blob(REPO, pin)),
        compression="gzip",
        usecols=[
            "timestamp",
            "index_price",
            "instrument_name",
            "best_bid_price",
            "best_ask_price",
            "best_ask_amount",
            "delta",
            "state",
            "type",
            "ask_iv",
        ],
    )
    x = x[
        (x.type == "snapshot") & (x.state == "open") & x.instrument_name.str.match(r"^(BTC|ETH)-")
    ]
    x["time"] = pd.to_datetime(x.timestamp, unit="ms", utc=True)
    t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=8, minutes=20)
    x = x[x.time.between(t, t + pd.Timedelta(minutes=2))]
    assert len(x) > 0
    x.drop_duplicates("instrument_name", keep="first").to_parquet(dest, index=False)
    print(day, len(x), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for s, p in PINS.items():
        dest = CACHE / (s + ".csv")
        if not dest.exists():
            dest.write_bytes(blob(PRIMARY, p))
    low = signals().loc["2024-08-17":"2025-06-07"]
    days = low[low.any(axis=1)].index.strftime("%Y-%m-%d")
    for day in days:
        try:
            collect(day)
        except Exception as e:
            print(day, repr(e), flush=True)
    if all((CACHE / (day + ".parquet")).exists() for day in days):
        pd.DataFrame(
            dict(day=days, pin=[(CACHE / (day + ".txt")).read_text() for day in days])
        ).to_csv(OUT / "pins.csv", index=False)
