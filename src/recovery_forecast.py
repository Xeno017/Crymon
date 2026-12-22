"""Frozen one-year-ahead comparisons of forecast errors with synchronized calendar blocks."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from recovery_events import OUT, PLAN, RESULTS, ROOT
from recovery_screen import block_draws, read_events
from recovery_source import MINUTE

CFG = json.loads(PLAN.with_name("recovery_forecast_v1.json").read_text())
BASE = ["loss", "prior_vol", "depth", "log_burst", "shock_range", "log_turn", "sin", "cos"]
INFO = ["range_ratio", "recovery", "sell_share", "activity"]


def features(x, minute):
    z = x.copy()
    if minute:
        z["decision"] = z.detected + pd.Timedelta(minutes=5)
        z["label_end"] = z.detected + pd.Timedelta(minutes=36)
        z["prior_vol"] = z.rms
        z["turnover"] = z.pre_volume
        z["range_ratio"] = z.post_range / z.shock_range
        z["recovery"] = z.retracement
        z["sell_share"] = z.post_sell
        z["normalized_discount"] = -z.basis
        z["eligible"] = z.confirmed
    else:
        z["label_end"] = z.decision + pd.Timedelta(hours=25)
        z["eligible"] = z.status.eq("complete")
    z["year"] = z.decision.dt.year
    z["day"] = z.decision.dt.floor("D")
    z["activity"] = np.log(z.post_quote / z.quote)
    z["log_burst"] = np.log(z.burst)
    z["log_turn"] = np.log(z.turnover)
    radians = 2*np.pi*z.decision.dt.hour/24
    z["sin"], z["cos"] = np.sin(radians), np.cos(radians)
    return z


def fit_logit(train, target, test, *, export=False):
    """L2 fixed at 10. Center, scale and fit entirely on the training fold."""
    center, scale = train.mean(axis=0), train.std(axis=0)
    def design(a):
        return np.column_stack([np.ones(len(a)), ((a-center)/np.where(scale > 1e-10, scale, 1)).clip(-8, 8)])
    x = design(train)
    def prob(d, beta):
        return 1 / (1 + np.exp(-(d @ beta).clip(-35, 35)))
    beta = np.zeros(x.shape[1])
    reg = 10 * np.eye(x.shape[1])
    reg[0, 0] = 0
    if np.unique(target).size < 2:
        raise ValueError("Only one class")
    for _ in range(60):
        p = prob(x, beta)
        h = (x.T * (p*(1-p))) @ x + reg
        step = np.linalg.solve(h, x.T @ (p-target) + reg @ beta)
        beta -= step
        if np.max(abs(step)) < 1e-8:
            if export:
                return {"mean": center.tolist(), "scale": np.where(scale > 1e-10, scale, 1).tolist(),
                        "beta": beta.tolist(), "cutoff": float(np.quantile(prob(x, beta), .75))}
            return prob(x, beta), prob(design(test), beta)
    raise ValueError("Logit convergence")


def auc(y, p):
    n1 = int(y.sum())
    n0 = len(y)-n1
    if n1*n0 == 0:
        return np.nan
    return (pd.Series(p).rank().to_numpy()[y == 1].sum()-n1*(n1+1)/2)/(n1*n0)


def forecasts(pool, target, subset, label, minute):
    tags = list(json.loads((MINUTE if minute else PLAN).read_text())["conditions" if minute else "signals"])
    definitions = {"baseline": BASE, "tags": BASE+tags, "recovery": BASE+INFO,
                   "ablation": BASE+["range_ratio"]}
    if minute:
        definitions["plus_discount"] = BASE+INFO+["discount"]
    required = BASE+INFO+tags+[label]
    def valid(x):
        return x.loc[x.eligible & np.isfinite(x[required].to_numpy(float)).all(axis=1)]
    train_pool, test_pool = valid(pool), valid(target)
    frames = []
    for year in CFG["folds"]:
        cutoff = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year+1}-01-01", tz="UTC")
        train = train_pool.loc[(train_pool.label_end < cutoff) & (train_pool.decision < cutoff)]
        test = test_pool.loc[(test_pool.decision >= cutoff) & (test_pool.label_end < end)]
        if len(train) < 50 or len(test) == 0:
            continue
        y = train[label].to_numpy(float)
        frame = test[["symbol", "decision", "day", "year", "net10", "net30", "tail", "hit"]].copy()
        frame["label"], frame["sample"], frame["n_train"] = label, subset, len(train)
        frame["constant"] = y.mean()
        for name, fields in definitions.items():
            learn, pred = fit_logit(train[fields].to_numpy(float), y, test[fields].to_numpy(float))
            frame[name] = pred
            frame[name+"_high"] = pred >= np.quantile(learn, .75)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def score(block, label, model, ref):
    y = block[label].to_numpy(float)
    pred = block[model].to_numpy(float)
    err = (pred - y)**2
    gain = (block[ref].to_numpy()-y)**2 - err
    boot = block_draws(block.day, np.column_stack([gain, np.ones(len(block))]), draws=10000)
    d = boot[:, 0]/boot[:, 1]
    lo, hi = np.quantile(d, [.025, .975])
    p = (1 + (abs(d - gain.mean()) >= abs(gain.mean())).sum())/(len(d)+1)
    return dict(model=model, reference=ref, n=len(y), days=block.day.nunique(),
                mean_pred=pred.mean(), realized=y.mean(), brier=err.mean(), auc=auc(y, pred),
                gain=gain.mean(), lo=lo, hi=hi, p30=min(1., p*30), p=p,
                frequency_gain=np.mean((block.constant-y)**2)-err.mean())


def report(predictions):
    scores, filters = [], []
    for (name, label), x in predictions.groupby(["sample", "label"]):
        for window, z in [*x.groupby("year"), ("later", x)]:
            for model in ("constant", "baseline", "tags", "recovery", "ablation", "plus_discount"):
                if model not in z or z[model].isna().all():
                    continue
                ref = ("constant" if model in ["baseline", "constant"] else
                       "recovery" if model == "plus_discount" else "baseline")
                scores.append(dict(sample=name, target=label, period=window, **score(z, label, model, ref)))
                if label != "tail":
                    continue
                keep = z if model == "constant" else z[z[model+"_high"].eq(False)]
                rejected = z.drop(index=keep.index)
                filters.append(dict(sample=name, period=window, model=model, kept=len(keep),
                                    total=len(z), all_tail=z["tail"].mean(), kept_tail=keep["tail"].mean(),
                                    excluded_tail=rejected["tail"].mean(), mean_bp=1e4*keep.net10.mean(),
                                    all_bp=1e4*z.net10.mean(), stress_bp=1e4*keep.net30.mean(),
                                    break_even_approx_bp=10+5e3*keep.net10.mean()))
    return pd.DataFrame(scores), pd.DataFrame(filters)


def main():
    hour = features(read_events(), False)
    fixed = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    primary = features(pd.read_parquet(OUT / "minutes.parquet"), True)
    replica = features(pd.read_parquet(OUT / "replicas.parquet"), True)
    frames = []
    groups = {"hour_calm": hour[hour.edge == "calm"], "hour_other": hour[hour.edge == "other_break"],
              "hour_fixed": hour[hour.breakdown & hour.symbol.isin(fixed)],
              "minute_calm": primary[primary.arm == "calm"],
              "minute_other": primary[primary.arm == "ordinary"],
              "replica_other": replica[replica.arm == "ordinary"]}
    for sample, group in groups.items():
        for label in CFG["labels"]:
            frames.append(forecasts(group, group, sample, label, not sample.startswith("hour")))
    for label in CFG["labels"]:
        frames.append(forecasts(groups["minute_other"], groups["replica_other"], "transport", label, True))
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_parquet(OUT / "predictions.parquet", compression="zstd", index=False)
    scores, filters = report(predictions)
    scores.to_csv(RESULTS / "forecast.csv", index=False)
    filters.to_csv(RESULTS / "risk_filter.csv", index=False)
    print(scores.loc[(scores.period == "later") & (scores.target == "tail"),
                     ["sample", "model", "n", "auc", "gain", "lo", "hi", "p30"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
