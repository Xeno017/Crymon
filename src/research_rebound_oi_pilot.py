"""Matched exploratory Binance CLV/OI rebound study."""
from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from research_rebound_pilot import SYMBOLS, load_archive, paired_ci

BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
DATES = pd.date_range("2024-04-01", "2024-04-21", freq="D", tz="UTC")
LAGS = (60, 120)
OIFIELD = "sum_open_interest"


def fetch(url, path, cached_only):
    if path.is_file():
        return path.read_bytes()
    if cached_only:
        raise FileNotFoundError(f"Not cached: {path.name}")
    for attempt in range(2):
        try:
            response = requests.get(url, timeout=(7, 10))
            response.raise_for_status()
            path.write_bytes(response.content)
            return response.content
        except requests.RequestException:
            if attempt:
                raise
    raise AssertionError("unreachable")


def metric_archive(job, cache, cached_only=False):
    symbol, day = job
    date = day.strftime("%Y-%m-%d")
    name = f"{symbol}-metrics-{date}.zip"
    url = f"{BASE}/{symbol}/{name}"
    meta = {"symbol": symbol, "date": date, "url": url, "status": "error"}
    try:
        checksum = fetch(f"{url}.CHECKSUM", cache / f"{name}.CHECKSUM", cached_only)
        expected, supplied = checksum.decode().split()
        payload = fetch(url, cache / name, cached_only)
        digest = hashlib.sha256(payload).hexdigest()
        if supplied != name or expected.lower() != digest:
            raise ValueError("SHA-256 or checksum filename mismatch")
        member = name.removesuffix(".zip") + ".csv"
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if archive.namelist() != [member] or archive.testzip() is not None:
                raise ValueError("Unexpected ZIP member or CRC error")
            frame = pd.read_csv(archive.open(member), usecols=["create_time", "symbol", OIFIELD])
        stamps = pd.DatetimeIndex(pd.to_datetime(frame.create_time, utc=True))
        if (not len(stamps) or stamps.hasnans or stamps.has_duplicates or not (stamps.normalize() == day).all()
                or not (stamps.floor("5min") == stamps).all()
                or not frame.symbol.eq(symbol).all()):
            raise ValueError("Invalid metric grid or symbol")
        values = pd.Series(
            pd.to_numeric(frame[OIFIELD], errors="coerce").to_numpy(), index=stamps
        ).sort_index()
    except (requests.RequestException, ValueError, FileNotFoundError, zipfile.BadZipFile) as exc:
        meta["reason"] = f"{type(exc).__name__}: {exc}"
        return meta, None
    meta.update(status="verified", sha256=digest, rows=len(stamps))
    return meta, values


def collect(cache, workers, cached_only=False):
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(symbol, day) for day in DATES for symbol in SYMBOLS]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda job: metric_archive(job, cache, cached_only), jobs))


ARMS = ("reversal", "with_absorption", "with_oi", "additive", "interaction")


def oi_flush(values, decision, lag_minutes):
    """Use quantity snapshots strictly before each assumed-availability cutoff."""
    lag = pd.Timedelta(minutes=lag_minutes)
    cutoff = decision - lag
    positions = values.index.searchsorted(
        [cutoff - pd.Timedelta(hours=4), cutoff], side="left"
    ) - 1
    if (positions < 0).any():
        return np.nan
    cutoffs = pd.DatetimeIndex([cutoff - pd.Timedelta(hours=4), cutoff])
    if ((cutoffs - values.index[positions]) > pd.Timedelta(minutes=10)).any():
        return np.nan
    previous, current = values.iloc[positions].to_numpy()
    if not np.isfinite([previous, current]).all() or min(previous, current) <= 0:
        return np.nan
    return np.log(previous) - np.log(current)


def price_features(bars, day):
    bar = bars.loc[day + pd.Timedelta(hours=6)]
    prior = bars.loc[day + pd.Timedelta(hours=2), "close"]
    quoted = [bar.open, bar.high, bar.low, bar.close, prior]
    if (not np.isfinite(quoted).all() or min(quoted) <= 0
            or bar.high < max(bar.open, bar.close) or bar.low > min(bar.open, bar.close)
            or bar.high <= bar.low or not np.isfinite([bar.quote, bar.taker_quote]).all()
            or bar.quote <= 0 or not 0 <= bar.taker_quote <= bar.quote):
        return np.nan, np.nan, np.nan
    reversal = np.log(prior) - np.log(bar.close)
    close_location = (bar.close - bar.low) / (bar.high - bar.low)
    absorption = max(0, 1 - 2 * bar.taker_quote / bar.quote) * close_location
    open_in = bars.loc[day + pd.Timedelta(hours=8), "open"]
    open_out = bars.loc[day + pd.Timedelta(hours=32), "open"]
    outcome = (open_out / open_in - 1
               if np.isfinite([open_in, open_out]).all() and min(open_in, open_out) > 0
               else np.nan)
    return reversal, absorption, outcome


def panel_scores(sample, lag):
    ranks = sample[["reversal", "absorption", f"oi_{lag}"]].rank(pct=True)
    reversal, absorption, oi = ranks.to_numpy().T
    additive = reversal + absorption + oi
    return pd.DataFrame(dict(zip(ARMS, [
        reversal, reversal + absorption, reversal + oi, additive,
        additive + (absorption - absorption.mean()) * (oi - oi.mean()),
    ])), index=sample.index)


def matched_days(panel):
    common = panel.loc[
        panel.reversal.gt(0)
        & np.isfinite(panel[["reversal", "absorption", "oi_60", "oi_120"]]).all(axis=1)
    ]
    return {
        day: sample for day, sample in common.groupby("date")
        if len(sample) >= 6 and np.isfinite(sample.outcome).all()
    }


def evaluate_panel(panel):
    daily = []
    for day, sample in matched_days(panel).items():
        n_side = len(sample) // 3
        outcome_rank = sample.outcome.rank()
        for lag in LAGS:
            scores = panel_scores(sample, lag)
            for arm in ARMS:
                score = scores[arm]
                active = score.nunique() > 1
                price_spread = 0.0
                if active:
                    ranking = sample.assign(score=score).sort_values(["score", "symbol"])
                    price_spread = (ranking.tail(n_side).outcome.mean()
                                    - ranking.head(n_side).outcome.mean()) / 2
                rank_ic = (score.rank().corr(outcome_rank)
                           if active and outcome_rank.nunique() > 1 else np.nan)
                daily.append({"date": day, "lag_min": lag, "arm": arm, "count": len(sample),
                              "side_count": n_side if active else 0, "price_spread": price_spread,
                              "rank_ic": rank_ic, "active": active})
    return pd.DataFrame(daily, columns=[
        "date", "lag_min", "arm", "count", "side_count", "price_spread", "rank_ic", "active"
    ])


def evaluate_results(results, counts, args):
    complete_dates = counts[counts.eq(len(SYMBOLS))].index
    if len(complete_dates) < 19:
        print("Coverage gate: at least 19/21 complete metrics dates required; no returns evaluated.")
        return
    prices, price_manifest = {}, []
    for symbol in SYMBOLS:
        name = f"{symbol}-1h-2024-04.zip"
        if args.cached_only and not all(
            (args.price_cache / f"{name}{suffix}").is_file() for suffix in ("", ".CHECKSUM")
        ):
            raise FileNotFoundError(f"Missing cached price archive or checksum: {name}")
        _, prices[symbol], meta = load_archive((symbol, "2024-04"), args.price_cache)
        price_manifest.append(meta)
    pd.DataFrame(price_manifest).to_csv(args.out / "price_manifest.csv", index=False)
    rows = []
    for meta, values in results:
        if meta["date"] not in complete_dates:
            continue
        day = pd.Timestamp(meta["date"], tz="UTC")
        symbol = meta["symbol"]
        reversal, absorption, outcome = price_features(prices[symbol], day)
        decision = day + pd.Timedelta(hours=7)
        rows.append(dict(
            date=meta["date"], symbol=symbol, reversal=reversal, absorption=absorption,
            outcome=outcome, **{f"oi_{lag}": oi_flush(values, decision, lag) for lag in LAGS}
        ))
    panel = pd.DataFrame(rows)
    matched = matched_days(panel)
    n = len(matched)
    print(f"{n} eligible matched dates in both lag scenarios, "
          f"{sum(len(sample) for sample in matched.values())} matched coin-days")
    if n < 8:
        print("Coverage gate: at least eight common dates required; no sleeves evaluated.")
        return
    daily = evaluate_panel(panel)
    daily.to_csv(args.out / "daily.csv", index=False)
    for lag in LAGS:
        current = daily[daily.lag_min.eq(lag)]
        wide = current.pivot(index="date", columns="arm", values="price_spread")
        for arm in ARMS:
            gross = wide[arm].mean() * 10000
            arm_rows = current.loc[current.arm.eq(arm)]
            ic = arm_rows.rank_ic.mean()
            active_rate = arm_rows.active.mean()
            print(f"{lag}m {arm}: gross {gross:+.2f} bps/day, "
                  f"10/30bps stress {gross-20*active_rate:+.2f}/{gross-60*active_rate:+.2f}, "
                  f"Rank IC {ic:+.4f}")
        traded = current.pivot(index="date", columns="arm", values="active").astype(float)
        for arm, control in (
            ("with_absorption", "reversal"), ("with_oi", "reversal"),
            ("additive", "reversal"), ("interaction", "additive")
        ):
            delta = wide[arm] - wide[control]
            active_delta = traded[arm] - traded[control]
            net_deltas = [(delta * 10000 - active_delta * bps).mean() for bps in (20, 60)]
            lo, hi = paired_ci(delta) * 10000
            print(f"{lag}m {arm} minus {control}: {delta.mean()*10000:+.2f} bps/day "
                  f"[{lo:+.2f}, {hi:+.2f}] (95% paired circular-block interval); "
                  f"10/30bps stress deltas {net_deltas[0]:+.2f}/{net_deltas[1]:+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-cache", type=Path, default=Path("data/rebound_oi_pilot"))
    parser.add_argument("--price-cache", type=Path, default=Path("data/rebound_pilot"))
    parser.add_argument("--out", type=Path, default=Path("outputs/rebound_oi_pilot"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    results = collect(args.metrics_cache, args.workers, args.cached_only)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame([meta for meta, _ in results])
    manifest.to_csv(args.out / "metrics_manifest.csv", index=False)
    counts = manifest.groupby("date").status.agg(lambda x: x.eq("verified").sum())
    print(f"{(counts == len(SYMBOLS)).sum()}/{len(DATES)} complete dates; "
          f"{manifest.status.eq('verified').sum()}/{len(manifest)} verified metrics archives", flush=True)
    if not args.download_only:
        evaluate_results(results, counts, args)


if __name__ == "__main__":
    main()
