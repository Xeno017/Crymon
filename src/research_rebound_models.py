"""Exploratory Model A comparison on a supplied point-in-time rebound panel."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_alpha.factor_registry import load_registry
from crypto_alpha.walk_forward import purged_walk_forward

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("log_reversal_4h", "lower_wick", "selling_absorption_clv")
BASELINE = "log_reversal_4h"
TARGET = "price_return"
KEYS = ("decision_at", "label_end_at", "symbol")


def _daily_assessment(test, predictions, min_assets=6):
    scored = test.assign(score=predictions)
    rows = []
    for _, day in scored.groupby("decision_at"):
        if len(day) < min_assets:
            continue
        k = len(day) // 3
        # A constant model has no trading signal. Do not trade symbol order.
        if day.score.nunique() < 2:
            would_trade, gross = False, 0.0
        else:
            ranked = day.sort_values(["score", "symbol"])
            would_trade = True
            gross = (ranked.tail(k)[TARGET].mean() - ranked.head(k)[TARGET].mean()) / 2
        price_ic = (
            day.score.rank().corr(day[TARGET].rank())
            if would_trade and day[TARGET].nunique() > 1 else None
        )
        rows.append((price_ic, gross, would_trade))
    return rows


def compare_models(panel, features=FEATURES, train_dates=20, validation_dates=8, test_dates=7):
    try:
        from sklearn.linear_model import Ridge
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("Install the optional research-ml dependencies first") from exc

    if not features or len(set(features)) != len(features):
        raise ValueError("Select distinct features")
    numeric = list(dict.fromkeys([BASELINE, *features, TARGET]))
    required = {*KEYS, *numeric}
    if not required.issubset(panel.columns):
        raise ValueError(f"Model panel missing: {sorted(required - set(panel.columns))}")
    if set(features).intersection((*KEYS, TARGET)):
        raise ValueError("Keys and target are not model features")
    work = panel.loc[:, [*KEYS, *numeric]].copy()
    for name in ("decision_at", "label_end_at"):
        values = work[name].map(pd.Timestamp)
        if any(pd.isna(t) or t.tzinfo is None for t in values):
            raise ValueError(f"{name} requires explicit time zones")
        work[name] = pd.to_datetime(values, utc=True)
    if work.symbol.isna().any() or work.duplicated(["decision_at", "symbol"]).any():
        raise ValueError("Model panel must have unique non-null decision/symbol keys")
    for name in numeric:
        work[name] = pd.to_numeric(work[name], errors="raise")
    if not np.isfinite(work[numeric].to_numpy()).all():
        raise ValueError("Model panel must be a matched, finite complete-case sample")
    work = work.sort_values(["decision_at", "symbol"]).reset_index(drop=True)
    x = work.groupby("decision_at")[list(features)].rank(pct=True)
    y = work[TARGET]
    folds = purged_walk_forward(
        work, train_dates=train_dates, validation_dates=validation_dates, test_dates=test_dates,
    )
    report = {"status": "exploratory_reused_history", "target": TARGET, "features": list(features),
              "folds": [], "models": {}}
    results = {name: [] for name in ("reversal_only", "equal_weight", "ridge", "xgboost")}
    for fold in folds:
        train, validation, test = fold.train, fold.validation, fold.test
        ridge = Ridge(alpha=10.0).fit(x.iloc[train], y.iloc[train])
        tree = XGBRegressor(
            objective="reg:squarederror", n_estimators=200, max_depth=2, learning_rate=0.03,
            min_child_weight=10, reg_lambda=5.0, early_stopping_rounds=15, tree_method="hist",
            n_jobs=2, random_state=42,
        )
        tree.fit(x.iloc[train], y.iloc[train],
                 eval_set=[(x.iloc[validation], y.iloc[validation])], verbose=False)
        report["folds"].append({
            "validation_start": fold.validation_start.isoformat(),
            "test_start": fold.test_start.isoformat(),
            "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
            "xgb_best_iteration": int(tree.best_iteration),
        })
        for name, prediction in (
            ("reversal_only", work[BASELINE].iloc[test].to_numpy()),
            ("equal_weight", x.iloc[test].mean(axis=1).to_numpy()),
            ("ridge", ridge.predict(x.iloc[test])),
            ("xgboost", tree.predict(x.iloc[test])),
        ):
            results[name].extend(_daily_assessment(work.iloc[test], prediction))
    for name, rows in results.items():
        if not rows:
            raise ValueError("No test dates with enough assets")
        ic = [r[0] for r in rows if r[0] is not None]
        report["models"][name] = {
            "test_decisions": len(rows), "rank_ic_decisions": len(ic),
            "mean_rank_ic": float(np.mean(ic)) if ic else None,
            "mean_gross_price_bps": float(np.mean([r[1] for r in rows]) * 10_000),
            "mean_price_bps_after_10bps_one_way": float(
                np.mean([r[1] * 10_000 - 20 * r[2] for r in rows])
            ),
            "mean_price_bps_after_30bps_one_way": float(
                np.mean([r[1] * 10_000 - 60 * r[2] for r in rows])
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--features", nargs="+", default=FEATURES)
    parser.add_argument("--train-dates", type=int, default=20)
    parser.add_argument("--validation-dates", type=int, default=8)
    parser.add_argument("--test-dates", type=int, default=7)
    args = parser.parse_args()
    records = load_registry(ROOT / "config/factor_registry.json")
    if unknown := set(args.features) - records.keys():
        parser.error(f"Unknown registered features: {sorted(unknown)}")
    report = compare_models(pd.read_csv(args.panel), args.features, args.train_dates,
                            args.validation_dates, args.test_dates)
    report["panel_sha256"] = hashlib.sha256(args.panel.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
