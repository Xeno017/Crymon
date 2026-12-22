"""Summarize the USDT-M single-instrument experiments without dropping formed events."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from minute_recovery import CACHE, MINUTE, build, version
from recovery_events import OUT, RESULTS, digest
from recovery_screen import block_draws, contrast, net


def settings(extra=False, challenge=False):
    cfg = json.loads(MINUTE.read_text())
    if challenge:
        return json.loads(MINUTE.with_name("recovery_challenge.json").read_text()), "challenge"
    if extra:
        cfg["symbols"] = json.loads(MINUTE.with_name("recovery_replication.json").read_text())["symbols"]
    return cfg, "replica" if extra else "minute"


def collect(extra=False, challenge=False):
    cfg, prefix = settings(extra, challenge)
    code = version()
    rows, frames = [], []
    for symbol in cfg["symbols"]:
        prior, expected = "", {}
        for month in pd.period_range(cfg["start"], cfg["end"], freq="M").astype(str):
            file = CACHE / symbol / f"{month}.parquet"
            side = file.with_suffix(".json")
            m = json.loads(side.read_text())
            if not (m["symbol"] == symbol and m["month"] == month and m["code"] == code
                    and m["parent"] == prior and digest(file) == m["ledger"]
                    and all(m[k] == v for k, v in expected.items())):
                raise ValueError(f"Source or replay changed at {side}")
            prior, expected = digest(side), m.pop("following")
            m.pop("code")
            rows.append(m)
            frame = pd.read_parquet(file)
            if len(frame) != m["events"] or not frame.symbol.eq(symbol).all():
                raise ValueError(file)
            frames.append(frame)
    x = pd.concat(frames, ignore_index=True)
    if (x.detected.isna().any() or
            (x.groupby("symbol").detected.diff() < pd.Timedelta(minutes=70)).any()):
        raise ValueError("Invalid event timeline")
    x["year"] = x.detected.dt.year
    x["day"] = x.detected.dt.floor("D")
    for lag in [1, 6, 11]:
        valid = x[f"status_{lag}"].eq("complete")
        for fee in (10, 30):
            x[f"pnl{fee}_{lag}"] = (net(x[f"ret_{lag}"], fee) - x[f"funding_{lag}"]).where(valid)
    x["net10"] = x.pnl10_6
    x["net30"] = x.pnl30_6
    x["tail"] = (x.mae_6 <= -.01).astype(float).where(x.net10.notna())
    x["hit"] = (x.net10 > 0).astype(float).where(x.net10.notna())
    x["decision"] = x.detected + pd.Timedelta(minutes=5)
    x["label_end"] = x.detected + pd.Timedelta(minutes=36)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"{prefix}_sources.csv", index=False)
    x.to_parquet(OUT / f"{prefix}s.parquet", index=False, compression="zstd")
    return x


def describe(group):
    paired = group.loc[group.confirmed].dropna(subset=["pnl10_1", "pnl10_6", "pnl10_11"])
    day = paired.groupby("day").net10.mean()
    delta = paired.pnl10_6 - paired.pnl10_1
    lower, upper = np.nan, np.nan
    if len(day) >= 30:
        v = block_draws(paired.day, np.column_stack([delta, np.ones(len(delta))]))
        lower, upper = np.quantile(v[:, 0]/v[:, 1], [.025, .975])
    return dict(formed=len(group), paired=len(paired), days=len(day),
                missing_confirm=int((~group.confirmed).sum()),
                missing_mark=int(group.basis.isna().sum()),
                base_bp=paired.pnl10_1.mean()*1e4, confirm_bp=paired.net10.mean()*1e4,
                later_bp=paired.pnl10_11.mean()*1e4, delta_bp=delta.mean()*1e4,
                delta_lo=lower*1e4, delta_hi=upper*1e4,
                equal_day_bp=day.mean()*1e4, stress_bp=paired.net30.mean()*1e4,
                adverse=paired["tail"].mean(), win=paired.hit.mean(),
                funding_bp=paired.funding_6.mean()*1e4)


def main():
    parser = argparse.ArgumentParser()
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--replicate", action="store_true")
    batch.add_argument("--challenge", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cfg, prefix = settings(args.replicate, args.challenge)
    if args.fetch:
        names = cfg["symbols"]
        months = pd.period_range(cfg["start"], cfg["end"], freq="M").astype(str).tolist()
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(build, symbol, months, None) for symbol in names]
            for job in jobs:
                job.result()
    x = collect(args.replicate, args.challenge)
    if args.challenge:
        x = x[x.year >= 2025]
    print(x.status_6.value_counts())
    summaries, details, contrasts = [], [], []
    signals = json.loads(MINUTE.read_text())["conditions"]
    for arm, subset in x.groupby("arm"):
        for period, z in [*subset.groupby("year"), ("later", subset[subset.year >= 2025])]:
            summaries.append(dict(arm=arm, period=period, **describe(z)))
            for sym, group in z.groupby("symbol"):
                details.append(dict(arm=arm, period=period, symbol=sym, **describe(group)))
            for signal in signals:
                valid = z.dropna(subset=[signal, "net10"])
                for target in ("net10", "tail"):
                    contrasts.append(dict(scope=arm, period=period, signal=signal, outcome=target,
                                          **contrast(valid, signal, target)))
    annual = pd.DataFrame(summaries)
    screen = pd.DataFrame(contrasts)
    annual.to_csv(RESULTS / f"{prefix}_annual.csv", index=False)
    pd.DataFrame(details).to_csv(RESULTS / f"{prefix}_by_asset.csv", index=False)
    screen.to_csv(RESULTS / f"{prefix}_screen.csv", index=False)
    print(annual.round(4).to_string(index=False))
    print(screen.loc[screen.period == "later"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
