"""A bounded trade tape audit of price drift after the observable discount."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import requests

from recovery_events import OUT, RESULTS
from recovery_source import BASE

LIMIT = 64*1024**2
DEST = OUT / "tape"


def sample():
    x = pd.read_parquet(OUT / "rotation.parquet")
    y = x[(x.arm == "ordinary") & (x.basis <= -.002)].copy()
    y["key"] = [hashlib.sha256(f"{s}:{t.isoformat()}:latency_v1".encode()).hexdigest()
                for s, t in zip(y.symbol, y.detected)]
    return y.sort_values("key").groupby("year").head(18)


def proxy(buys, delay, dollars=1000, fraction=.10):
    window = buys[buys.ms.between(delay*1000, (delay+5)*1000, inclusive="left")]
    quote = (window.price*window.quantity*fraction).to_numpy()
    filled = np.minimum(quote, np.maximum(0, dollars-(np.cumsum(quote)-quote)))
    if filled.sum() < dollars-1e-7:
        return filled.sum()/dollars, np.nan
    return 1., filled.sum()/(filled/window.price.to_numpy()).sum()


def event(session, row):
    # Minute +5 is the close of the confirmation candle, common to every counterfactual.
    observed = row.detected+pd.Timedelta(minutes=5)
    signal_close = row.close*np.exp(row.retracement)
    anchor = signal_close/np.exp(row.basis)
    name = f"{row.symbol}-aggTrades-{observed.date()}.zip"
    url = BASE.replace("/monthly", "/daily")+f"/aggTrades/{row.symbol}/{name}"
    record = dict(symbol=row.symbol, observed=observed.isoformat(), year=row.year, key=row.key,
                  signal_bp=-1e4*row.basis, file=name)
    head = session.head(url, timeout=(6, 20))
    if head.status_code == 404:
        return dict(**record, status="missing")
    head.raise_for_status()
    size = int(head.headers.get("Content-Length", 0))
    if not (0 < size <= LIMIT):
        return dict(**record, status="size_cap")
    side = session.get(url+".CHECKSUM", timeout=(6, 25))
    side.raise_for_status()
    sha, listed = side.text.strip().split()
    data = session.get(url, timeout=(6, 90))
    data.raise_for_status()
    if hashlib.sha256(data.content).hexdigest() != sha or listed.lstrip("*") != name:
        raise ValueError("Unverified file")
    record["sha256"] = sha
    pieces = []
    with zipfile.ZipFile(io.BytesIO(data.content)) as z:
        if z.namelist() != [name[:-3]+"csv"]:
            raise ValueError("Unrecognized ZIP")
        with z.open(z.namelist()[0]) as stream:
            for part in pd.read_csv(stream, chunksize=60000, usecols=[
                    "agg_trade_id", "transact_time", "price", "quantity", "is_buyer_maker"]):
                part["ms"] = part.transact_time - observed.value//10**6
                sel = part[part.ms.between(-60000, 65000, inclusive="left")]
                if len(sel):
                    pieces.append(sel.copy())
    if not pieces:
        return dict(**record, status="absent_window")
    tape = pd.concat(pieces)
    if (not tape.ms.is_monotonic_increasing or not tape.agg_trade_id.diff().dropna().eq(1).all()
            or not tape.is_buyer_maker.isin([True, False]).all()
            or not (tape[["price", "quantity"]] > 0).all().all()):
        return dict(**record, status="discontinuity")
    prior = tape[tape.ms < 0]
    if prior.empty or not np.isclose(prior.price.iloc[-1], signal_close, rtol=1e-7, atol=1e-12):
        return dict(**record, status="unverified_close")
    buys = tape[tape.is_buyer_maker.eq(False)]
    for delay in [1, 5, 60]:
        fill, px = proxy(buys, delay)
        record[f"ratio_{delay}"] = float(fill)
        record[f"drift_{delay}"] = float(np.log(px/signal_close)*1e4) if fill == 1 else None
        record[f"discount_{delay}"] = float(np.log(anchor/px)*1e4) if fill == 1 else None
    return dict(**record, status="ok")


def main():
    session = requests.Session()
    DEST.mkdir(exist_ok=True, parents=True)
    rows = []
    for row in sample().itertuples():
        path = DEST / f"{row.key}.json"
        if not path.exists():
            for attempt in range(3):
                try:
                    result = event(session, row)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
            path.write_text(json.dumps(result, allow_nan=False))
        rows.append(json.loads(path.read_text()))
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tape.csv", index=False)
    print(df.status.value_counts())
    ok = df.loc[df.status == "ok"]
    for delay in (1, 5, 60):
        d = ok[f"drift_{delay}"].dropna()
        print(delay, len(d), d.median(), (ok[f"discount_{delay}"].dropna() >= 20).mean())


if __name__ == "__main__":
    main()
