"""Bounded-memory monthly Binance UM source reader. No API keys or persistent raw downloads."""
from __future__ import annotations

import hashlib
import io
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from recovery_events import ROOT

BASE = "https://s3.ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/monthly"
LOCAL = threading.local()
MINUTE = ROOT / "config/minute_recovery_v1.json"


def archive(symbol, month, kind):
    name = f"{symbol}-{'fundingRate' if kind == 'fundingRate' else '1m'}-{month}.zip"
    url = f"{BASE}/{kind}/{symbol}/" + ("" if kind == "fundingRate" else "1m/") + name
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for retry in range(4):
        try:
            sidecar = LOCAL.session.get(url + ".CHECKSUM", timeout=(6, 25))
            sidecar.raise_for_status()
            expected, listed = sidecar.text.strip().split()
            if listed.lstrip("*") != name:
                raise ValueError("Wrong checksum filename")
            response = LOCAL.session.get(url, timeout=(6, 45))
            response.raise_for_status()
            actual = hashlib.sha256(response.content).hexdigest()
            if actual != expected:
                raise ValueError(f"SHA mismatch {url}")
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                if z.namelist() != [name[:-3]+"csv"]:
                    raise ValueError(f"Bad member {url}")
                payload = z.read(z.namelist()[0])  # verifies CRC
            return pd.read_csv(io.BytesIO(payload)), actual
        except (requests.RequestException, zipfile.BadZipFile, ValueError):
            if retry == 3:
                raise
            time.sleep(2**retry)


def clean(frame, grid, mark=False):
    t = pd.to_datetime(frame.open_time, unit="ms", utc=True)
    if (t.duplicated().any() or not t.is_monotonic_increasing or not t.isin(grid).all()
            or not (frame.close_time - frame.open_time).eq(59999).all()):
        raise ValueError(f"Time grid mismatch {grid[0]}")
    prices = frame[["open", "high", "low", "close"]]
    good = ((prices > 0).all(axis=1) & np.isfinite(prices).all(axis=1)
            & prices.max(axis=1).eq(frame.high) & prices.min(axis=1).eq(frame.low))
    if mark:
        data = frame[["open", "close"]].rename(columns={"open": "mo", "close": "mc"})
    else:
        good &= (frame.quote_volume.gt(0) & frame["count"].gt(0) & frame.volume.gt(0)
                 & frame.taker_buy_quote_volume.between(0, frame.quote_volume))
        data = frame[["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "count"]]
        good &= np.isfinite(data).all(axis=1)
    return data.set_axis(t).loc[good.to_numpy()].reindex(grid)


def read_month(symbol, month, offline=None):
    period = pd.Period(month, freq="M")
    start, end = [p.start_time.tz_localize("UTC") for p in (period, period+1)]
    grid = pd.date_range(start, end, freq="min", inclusive="left")
    evidence = dict(symbol=symbol, month=month, minutes=len(grid))
    def get(kind):
        if offline:
            path = Path(offline) / symbol / kind / f"{month}.zip"
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != Path(str(path)+".CHECKSUM").read_text().split()[0]:
                raise ValueError("Corrupt offline file")
            frame = pd.read_csv(io.BytesIO(raw), compression="zip")
        else:
            frame, sha = archive(symbol, month, kind)
        evidence[kind] = sha
        return frame
    bars = clean(get("klines"), grid)
    marks = clean(get("markPriceKlines"), grid, mark=True)
    evidence.update(active=int(bars.close.count()), marked=int(marks.mc.count()))
    fund = get("fundingRate")
    times = pd.DatetimeIndex(pd.to_datetime(fund.calc_time, unit="ms", utc=True))
    settlement = times.floor("min")
    if (settlement.duplicated().any() or not settlement.isin(grid).all()
            or not times.is_monotonic_increasing or not np.isfinite(fund.last_funding_rate).all()
            or not fund.funding_interval_hours.isin([1, 2, 4, 8]).all()):
        raise ValueError(f"Unexpected funding schedule {symbol} {month}")
    # Conservative: any discontinuity or partial month disables funding inference for that month.
    interval = pd.to_timedelta(fund.funding_interval_hours, unit="h")
    valid = (len(fund) and settlement[0] == start and
             (settlement[1:] - settlement[:-1] == interval.iloc[1:]).all()
             and settlement[-1] + interval.iloc[-1] == end)
    evidence.update(funding_rows=len(fund), schedule_ok=bool(valid))
    bars = bars.join(marks)
    bars["cash"] = 0. if valid else np.nan
    if valid:
        bars.loc[settlement, "cash"] = (fund.last_funding_rate.to_numpy()
                                       * bars.loc[settlement, "mo"].to_numpy())
    return bars, evidence
