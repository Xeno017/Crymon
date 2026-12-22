"""Retrospective probability transfer test on previously screened rebound events."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("shock_sigma", "volume_multiple", "close_location", "sweep_reclaim",
            "prior_30d_runup", "relative_strength_24h", "btc_prior_24h")


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    n1 = y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def prepare(train: pd.DataFrame, test: pd.DataFrame):
    """All clipping/imputation/scaling statistics come from training only."""
    a, b = train[list(FEATURES)].astype(float).copy(), test[list(FEATURES)].astype(float).copy()
    for frame in (a, b):
        frame["volume_multiple"] = np.log1p(frame.volume_multiple.clip(lower=0))
        frame["prior_30d_runup"] = np.log1p(frame.prior_30d_runup.clip(lower=0))
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    low, high = a.quantile(0.01), a.quantile(0.99)
    median = a.median()
    a = a.clip(lower=low, upper=high, axis=1).fillna(median)
    b = b.clip(lower=low, upper=high, axis=1).fillna(median)
    mean, std = a.mean(), a.std().replace(0, 1)
    return ((a - mean) / std).to_numpy(), ((b - mean) / std).to_numpy()


def fit_logistic(x: np.ndarray, y: np.ndarray, penalty: float = 10.0) -> np.ndarray:
    """Fixed L2 penalty; Newton solver with unpenalized intercept."""
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    ridge = np.diag([0.0] + [penalty] * x.shape[1])
    for _ in range(80):
        z = np.clip(design @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        grad = design.T @ (p - y) + ridge @ beta
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(hessian, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def predict(x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    z = np.clip(beta[0] + x @ beta[1:], -30, 30)
    return 1 / (1 + np.exp(-z))


def main() -> None:
    events = pd.read_csv(ROOT / "outputs/rebound_expansion_events.csv.gz",
                         parse_dates=["event_time"])
    events = events.loc[(events.direction == "uptrend_dip") & events.excess.notna() &
                        events.forward.notna()].copy()
    train = events.loc[(events.cohort == "fixed50") & (events.year == 2024)]
    y_train = (train.forward > 0.03).to_numpy(dtype=int)
    if len(train) < 100 or y_train.sum() < 10:
        raise ValueError("Insufficient training events")
    x_train, _ = prepare(train, train)
    beta = fit_logistic(x_train, y_train)
    prior = float(y_train.mean())
    rows = []
    for (cohort, year), test in events.groupby(["cohort", "year"]):
        _, x_test = prepare(train, test)
        y = (test.forward > 0.03).to_numpy(dtype=int)
        prob = np.clip(predict(x_test, beta), 1e-6, 1 - 1e-6)
        base = np.full(len(y), prior)
        top = prob >= np.quantile(prob, 0.8)
        rows.append({"cohort": cohort, "year": year, "events": len(test),
                     "training_period": cohort == "fixed50" and year == 2024,
                     "base_rate_3pct": y.mean(), "train_base_rate": prior,
                     "auc": _auc(y, prob),
                     "brier": np.mean((prob - y) ** 2),
                     "baseline_brier": np.mean((base - y) ** 2),
                     "log_loss": -np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob)),
                     "baseline_log_loss": -np.mean(y * np.log(base) +
                                                    (1 - y) * np.log(1 - base)),
                     "top20_events": int(top.sum()),
                     "top20_mean_forward": test.forward.to_numpy()[top].mean(),
                     "top20_mean_excess": test.excess.to_numpy()[top].mean(),
                     "all_mean_excess": test.excess.mean()})
    result = pd.DataFrame(rows)
    destination = ROOT / "docs/results/rebound_probability_transfer.csv"
    result.to_csv(destination, index=False)
    protocol = {"status": "completed", "type": "retrospective post-screen diagnostic",
                "training": "fixed50 2024 uptrend dips", "tests": "fixed50 2025/2026 and outside26 2024-2026",
                "label": "next-open to 24h later open return >3%, before costs",
                "features": FEATURES, "model": "L2 logistic, penalty=10, no tuned hyperparameters",
                "baseline": "constant 2024 training event rate",
                "warning": "All years were previously inspected; outside26 is retrospectively selected. No fresh holdout, execution claim or liquidation labels."}
    destination.with_name("rebound_probability_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
