"""Audit hourly USDT futures data and retain one row per formed shock decision."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "config/recovery_v1.json"
OUT = ROOT / "outputs/recovery"
RESULTS = ROOT / "docs/results/recovery"
FIELDS = ["open", "high", "low", "close", "quote_volume", "count", "taker_buy_quote_volume"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(tag):
    base = ROOT / "outputs"
    prefix = base / f"historical_prices_{tag}"
    source = base / f"{tag}_objects.csv.gz"
    for suffix in ("_protocol.json", "_content_protocol.json"):
        p = json.loads(Path(f"{prefix}{suffix}").read_text())
        if p["status"] != "completed" or p["objects_sha256"] != digest(source):
            raise ValueError("Audit missing or inconsistent")
    keys = ["symbol", "month"]
    objects = pd.read_csv(source)
    manifest = pd.read_csv(f"{prefix}_content.csv")
    merged = manifest.merge(objects[keys], on=keys, validate="1:1")
    if not (len(merged) == len(objects) == len(manifest) and
            merged.status.eq("parsed").all() and merged.symbol.str.fullmatch("[A-Z0-9]+USDT").all()):
        raise ValueError("Unexpected audit rows")
    return merged.sort_values(keys)


def load_bars(group, grid):
    chunks = []
    for row in group.itertuples(index=False):
        path = ROOT / f"data/historical_universe/klines/{row.symbol}-1h-{row.month}.zip"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.sha256:
            raise ValueError(path.name)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            data = z.read(z.namelist()[0])
        head, body = data.split(b"\n", 1)
        if not set(["open_time", *FIELDS]) <= set(head.decode().strip().split(",")):
            raise ValueError(f"Schema change: {path.name}")
        if not chunks:
            header = head
        elif head != header:
            raise ValueError(f"Mixed schema: {path.name}")
        chunks.append(body.rstrip())
    frame = pd.read_csv(io.BytesIO(b"\n".join([header, *chunks])), usecols=["open_time", *FIELDS])
    ms = frame.pop("open_time")
    frame.index = pd.to_datetime(ms.where(ms < 10**14, ms // 1000), unit="ms", utc=True)
    if len(frame) != group.rows.sum() or not frame.index.isin(grid).all() or frame.index.has_duplicates:
        raise ValueError("Archive grid mismatch")
    good = ((frame.quote_volume > 0) & (frame["count"] > 0)
            & frame.taker_buy_quote_volume.between(0, frame.quote_volume)
            & np.isfinite(frame).all(axis=1))
    return frame.loc[good].reindex(grid)


def rms(bars, hours):
    return np.sqrt(np.log(bars.close / bars.close.shift()).pow(2).shift().rolling(hours).mean())


def cooldown(mask, hours):
    keep = []
    for i in np.flatnonzero(mask):
        if not keep or i - keep[-1] >= hours:
            keep.append(i)
    return keep


def detect(b, btc, plan):
    """Only trailing observations through the recovery close are used in scores."""
    vol = rms(b, 168)
    short = rms(b, 24)
    q = b.quote_volume
    turnover = q.shift().rolling(24).sum()
    loss = np.log(b.open / b.close)
    floor = b.low.shift().rolling(24).min()
    mask = ((loss >= plan["shock_log_loss"]) & (loss >= plan["shock_rms_multiple"] * vol)
            & vol.gt(0) & (turnover >= plan["minimum_prior_24h_usdt"])
            & (q >= plan["minimum_shock_usdt"]))
    idx = cooldown(mask, plan["cooldown_hours"])
    t = b.index[idx]
    events = pd.DataFrame(index=t)
    events.index.name = "shock_open"
    if not idx:
        return events
    events["decision"] = t + pd.Timedelta(hours=2)
    events["loss"] = loss
    events["vol"] = vol
    events["prior_vol"] = short
    events["pre_ret"] = np.log(b.close.shift() / b.close.shift(25))
    events["turnover"] = turnover
    events["burst"] = q * 24 / turnover
    events["breakdown"] = (b.open >= floor) & (b.close < floor)
    events["calm"] = short <= 0.8 * vol
    events["depth"] = np.log(floor / b.close)
    events["btc_shock"] = np.log(btc.close / btc.open)
    events["btc_vol"] = btc.slow
    events["quiet_btc"] = (btc.fast < btc.slow).where(btc.slow.notna()).astype(float)
    events["fragmentation"] = q / b["count"] < turnover / b["count"].shift().rolling(24).sum()
    width = np.log(b.high / b.low)
    r = b.shift(-1)
    events["shock_range"] = width
    events["quote"] = q
    events["post_quote"] = r.quote_volume
    events["shock_sell"] = 1 - b.taker_buy_quote_volume / q
    events["recovery"] = np.log(r.close / b.close)
    events["range_ratio"] = width.shift(-1) / width.where(width > 0)
    events["sell_share"] = 1 - r.taker_buy_quote_volume / r.quote_volume
    events["observable"] = r.close.notna()
    events["reclaim"] = r.close > floor
    events["absorption"] = (events.sell_share > .5) & (events.recovery > 0)
    events["stabilization"] = events.range_ratio <= .5
    for col in ("reclaim", "absorption", "stabilization"):
        events[col] = events[col].astype(float).where(events.observable)
    return events


def paths(events, bars):
    out = events.copy()
    for lag, hours, suffix in [(3, 4, "4"), (3, 24, "24"), (4, 24, "delay")]:
        entry = bars.open.shift(-lag).reindex(out.index)
        exit_price = bars.open.shift(-lag-hours).reindex(out.index)
        low = bars.low.rolling(hours).min().shift(-(lag + hours - 1)).reindex(out.index)
        valid = entry.notna() & exit_price.notna() & low.notna()
        out["ret_" + suffix] = (exit_price / entry - 1).where(valid)
        if suffix == "24":
            out["entry"] = entry
            out["exit"] = exit_price
            out["mae"] = (low / entry - 1).where(valid)
            out["status"] = np.select(
                [~out.observable, entry.isna(), exit_price.isna(), low.isna()],
                ["no_recovery", "no_entry", "no_exit", "gap"], default="complete")
    return out


def main():
    plan = json.loads(PLAN.read_text())
    grid = pd.date_range(plan["start"], plan["end_exclusive"], freq="h", inclusive="left")
    OUT.mkdir(exist_ok=True, parents=True)
    source = inventory(plan["source"])
    btc = load_bars(source[source.symbol == "BTCUSDT"], grid)
    btc["fast"], btc["slow"] = rms(btc, 24), rms(btc, 168)
    frames, coverage = [], []
    for i, (symbol, group) in enumerate(source.groupby("symbol"), 1):
        b = load_bars(group, grid)
        events = detect(b, btc, plan)
        coverage.append(dict(symbol=symbol, valid_hours=int(b.close.count()), shocks=len(events)))
        if len(events):
            frames.append(paths(events, b).assign(symbol=symbol))
        if i % 50 == 0:
            print("Processed", i, "/", source.symbol.nunique(), flush=True)
    full = pd.concat(frames).reset_index().sort_values(["decision", "symbol"])
    if full.decision.isna().any() or full.duplicated(["decision", "symbol"]).any():
        raise ValueError("Unexpected event identifiers")
    file = OUT / "hourly.parquet"
    full.to_parquet(file, compression="zstd", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    info = dict(plan=digest(PLAN), source=hashlib.sha256(
        source[["symbol", "month", "sha256"]].to_csv(index=False).encode()).hexdigest(),
        program=digest(Path(__file__)), ledger=digest(file), names=len(coverage),
        names_triggered=int(full.symbol.nunique()), events=len(full),
        status=full.status.value_counts().to_dict())
    (OUT / "audit.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
