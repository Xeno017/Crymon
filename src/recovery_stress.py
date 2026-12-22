"""Challenge the apparent recovery effect with a same-clock raw range model."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from minute_recovery import M, replay
from recovery_card import CARD, probability
from recovery_challenge import mean_ci
from recovery_events import OUT, RESULTS
from recovery_forecast import BASE, auc, features, fit_logit
from recovery_source import BASE as ARCHIVE_BASE
from recovery_source import MINUTE, archive, clean


def earlier(symbol):
    frames, sources = [], []
    for period in pd.period_range("2022-01", "2022-12", freq="M"):
        raw, sha = archive(symbol, str(period), "klines")
        if "open_time" not in raw:
            print("Reviewing legacy header", symbol, period, raw.columns[:3].tolist(), flush=True)
            url = f"{ARCHIVE_BASE}/klines/{symbol}/1m/{symbol}-1m-{period}.zip"
            data = requests.get(url, timeout=30)
            data.raise_for_status()
            if hashlib.sha256(data.content).hexdigest() != sha:
                raise ValueError("Archive changed")
            raw = pd.read_csv(io.BytesIO(data.content), header=None, compression="zip")
            raw.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                           "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
        index = pd.date_range(period.start_time, (period+1).start_time, freq="min", tz="UTC",
                              inclusive="left")
        bars = clean(raw, index)
        sources.append(dict(symbol=symbol, month=str(period), sha256=sha, active=bars.close.count()))
        frames.append(bars)
    b = pd.concat(frames)
    b["cash"], b["mc"] = np.nan, np.nan
    x, _ = replay(b, b.index[0], b.index[-1]+M)
    print(symbol, len(x), flush=True)
    return x.reset_index().assign(symbol=symbol), sources


def comparators(card):
    x = features(pd.read_parquet(OUT / "minutes.parquet"), True)
    complete = x.dropna(subset=BASE+["range_ratio", "recovery", "sell_share", "activity", "tail"]+
                        list(json.loads(MINUTE.read_text())["conditions"]))
    train = complete.loc[complete.eligible & complete.arm.eq("ordinary")
                         & (complete.label_end < "2026-01-01")]
    if len(train) != card["n"]:
        raise ValueError("Training sample mismatch")
    models = {"baseline": card["baseline"], "ratio": card["range"]}
    for name, extra in [("raw", ["post_range"]), ("base_raw", BASE+["post_range"]),
                        ("both", BASE+["post_range", "range_ratio"])]:
        a = train[extra].to_numpy(float)
        m = fit_logit(a, train["tail"].to_numpy(), a[:0], export=True)
        models[name] = dict(fields=extra, **m)
    return models


def score_set(x, group, models):
    z = features(x[x.arm.eq("ordinary") & x.confirmed], True)
    z = z.dropna(subset=BASE+["range_ratio", "post_range", "mae_6"]).copy()
    z["event"] = (z.mae_6 <= -.01).astype(float)
    for key, model in models.items():
        z[key+"_prob"] = probability(z, model)
        z[key] = (z[key+"_prob"]-z.event)**2
    rows, monthly = [], []
    for key in models:
        z["extra"] = z.base_raw - z[key]
        z["gain"] = z.baseline - z[key]
        stats = mean_ci(z, "extra")
        rows.append(dict(group=group, model=key, n=len(z), mean=z.event.mean(),
                         auc=auc(z.event.to_numpy(), z[key+"_prob"]),
                         brier=z[key].mean(), gain=z.gain.mean(),
                         gain_vs_base_raw=z.extra.mean(), lo=stats.get("lo"), hi=stats.get("hi")))
        for month, y in z.groupby(z.day.dt.strftime("%Y-%m")):
            monthly.append(dict(group=group, month=month, model=key, n=len(y), gain=y.gain.mean(),
                                brier=y[key].mean(), gain_vs_base_raw=y.extra.mean()))
    return rows, monthly


def main():
    card = json.loads(CARD.read_text())
    models = comparators(card)
    (RESULTS / "risk_comparators.json").write_text(json.dumps(models, indent=2))
    cache = OUT / "backcast.parquet"
    if not cache.exists():
        frames, manifest = [], []
        with ThreadPoolExecutor(2) as pool:
            for x, sources in pool.map(earlier, card["symbols"]):
                frames.append(x)
                manifest.extend(sources)
        pd.DataFrame(manifest).to_csv(RESULTS / "backcast_sources.csv", index=False)
        pd.concat(frames, ignore_index=True).to_parquet(cache, index=False)
    rows, monthly = [], []
    for name, batches in [("backcast", ["backcast"]), ("fixed_2026", ["minutes","replicas","challenges"]),
                          ("rotation_2026", ["rotation"]), ("december", ["december"])]:
        data = pd.concat([pd.read_parquet(OUT / f"{b}.parquet") for b in batches], ignore_index=True)
        if name.endswith("_2026"):
            data = data[data.detected.dt.year == 2026]
        stats, detail = score_set(data, name, models)
        rows.extend(stats)
        monthly.extend(detail)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS / "stress.csv", index=False)
    pd.DataFrame(monthly).to_csv(RESULTS / "stress_monthly.csv", index=False)
    print(report.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
