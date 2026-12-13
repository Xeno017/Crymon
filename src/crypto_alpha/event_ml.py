"""Frozen, single-coin long-rebound probability benchmarks, not trade recommendations."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np
import pandas as pd

from crypto_alpha.fold_performance import fold_performance
from crypto_alpha.reliability import reliability_report

FEATURES = ("width_bps", "abs_drift_bps", "shock_bps_signed", "break_bps")
MODELS = ("historical_base_rate", "logistic", "xgboost")
COST = 10
TEST_DAYS = 14
LOOKBACK_DAYS = 180
MIN_LABELS = 30
MIN_PER_CLASS = 5
DAY = pd.Timedelta(days=1)


def _utc(text) -> pd.Timestamp:
    t = pd.Timestamp(text)
    if pd.isna(t) or t.tz is None:
        raise ValueError("All decision and outcome receipt times must carry a timezone")
    return t.tz_convert("UTC")


def _estimators():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "xgboost": XGBClassifier(
            max_depth=2, n_estimators=40, learning_rate=0.05, min_child_weight=3,
            tree_method="hist", n_jobs=1, random_state=0, eval_metric="logloss",
        ),
    }


def _ledger_frame(ledger: dict) -> pd.DataFrame:
    if (ledger.get("study") != "single_coin_long_rebound_path_v1" or ledger.get("research_only") is not True
            or ledger.get("scope") != "single_coin" or ledger.get("execution_claim") is not False):
        raise ValueError("Expected the one-symbol, research-only long rebound ledger")
    cutoff = _utc(ledger["as_of"])
    rows = []
    for event in ledger["events"]:
        decision = _utc(event["detected_at"])
        if event.get("direction") != "down" or decision > cutoff:
            raise ValueError("Invalid down-break decision in long rebound ledger")
        path = event["price_path"]
        receipt = None
        y = None
        if event["status"] == "observed_price_proxy":
            if not isinstance(path, dict) or event["outcome_receipt_at"] is None:
                raise ValueError("Observed outcome is missing its receipt")
            net = path["net_proxy_by_one_way_bps"][str(COST)]
            receipt = _utc(event["outcome_receipt_at"])
            if not np.isfinite(net) or not decision < receipt <= cutoff:
                raise ValueError("Invalid observed label or outcome receipt")
            y = int(net > 0)
        elif path is not None or event["outcome_receipt_at"] is not None:
            raise ValueError("Unavailable outcome must not supply a response")
        rows.append({"id": event["event_id"], "decision": decision, "receipt": receipt, "y": y,
                     "arm": event["research_arm"], "status": event["status"],
                     **{key: float(event[key]) for key in FEATURES}})
    frame = pd.DataFrame(rows, columns=["id", "decision", "receipt", "y", "arm", "status", *FEATURES])
    if frame.id.duplicated().any() or not np.isfinite(frame[list(FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError("Duplicate events or nonfinite decision features")
    if not frame.empty:
        frame["receipt"] = pd.to_datetime(frame.receipt, utc=True)
        frame = frame.sort_values(["decision", "id"], ignore_index=True)
    return frame


def _metrics(rows: list[dict]) -> dict:
    output = {}
    for name, group in [
        ("all", rows),
        ("calm", [r for r in rows if r["arm"] == "long_calm_break"]),
        ("ordinary_control", [r for r in rows if r["arm"] == "long_non_calm_control"]),
    ]:
        common = [r for r in group if r["label"] is not None and all(m in r["p"] for m in MODELS)]
        output[name] = {
            "formed": len(group), "labeled": sum(r["label"] is not None for r in group),
            "predicted": sum(bool(r["p"]) for r in group), "comparable": len(common),
            "positive_labels_on_comparable": sum(r["label"] for r in common),
            "brier": {m: float(np.mean([(r["label"] - r["p"][m]) ** 2 for r in common]))
                      for m in MODELS} if common else {},
        }
    return output


def evaluate(ledger: dict, build_models: Callable = _estimators) -> dict:
    """Prequential evaluation using outcome receipts strictly before each UTC fold start."""
    frame = _ledger_frame(ledger)
    folds, evaluations = [], []
    if not frame.empty:
        # A global UTC origin avoids shifting the evaluation when earlier data is added.
        epoch = pd.Timestamp("1970-01-01T00:00:00Z")
        fold_id = ((frame.decision - epoch) // (TEST_DAYS * DAY)).astype(int)
        for block, test in frame.groupby(fold_id, sort=True):
            start = epoch + int(block) * TEST_DAYS * DAY
            older = frame.decision.lt(start) & frame.decision.ge(start - LOOKBACK_DAYS * DAY)
            train = frame[older & frame.receipt.lt(start) & frame.y.notna()]
            count = Counter(train.y)
            unmet = {
                "min_total": max(0, MIN_LABELS - len(train)),
                "min_positive": max(0, MIN_PER_CLASS - count.get(1, 0)),
                "min_negative": max(0, MIN_PER_CLASS - count.get(0, 0)),
            }
            gate = not any(unmet.values())
            probabilities = {}
            if gate:
                x_train, x_test = train[list(FEATURES)], test[list(FEATURES)]
                y = train.y.to_numpy(dtype=int)
                probabilities["historical_base_rate"] = np.repeat(y.mean(), len(test))
                for key, model in build_models().items():
                    model.fit(x_train, y)
                    probabilities[key] = model.predict_proba(x_test)[:, 1]
            folds.append({"test_from_utc": start.isoformat(), "test_to_exclusive_utc":
                          (start + TEST_DAYS * DAY).isoformat(), "train_labels": len(train),
                          "train_positive": count.get(1, 0), "train_negative": count.get(0, 0),
                          "prior_decisions_in_lookback": int(older.sum()),
                          "labels_unavailable_as_of": int((older & frame.y.isna()).sum()),
                          "training_shortfall": unmet, "test_decisions": len(test),
                          "labels_not_known_at_fit": int((older & frame.y.notna() & ~frame.receipt.lt(start)).sum()),
                          "last_training_label_at": train.receipt.max().isoformat() if not train.empty else None,
                          "status": "trained" if gate else "insufficient_training_labels"})
            for i, r in enumerate(test.itertuples()):
                evaluations.append({"event_id": r.id, "decision_utc": r.decision.isoformat(), "arm": r.arm,
                                    "test_fold_utc": start.isoformat(),
                                    "status": r.status, "label": int(r.y) if pd.notna(r.y) else None,
                                    "p": {m: float(v[i]) for m, v in probabilities.items()}})
    return {
        "protocol": "single_coin_long_receipt_purged_ml_v1", "symbol": ledger["symbol"],
        "as_of": ledger["as_of"], "features": list(FEATURES), "label_one_way_cost_bps": COST,
        "hold_minutes": 30, "fold_days": TEST_DAYS, "train_lookback_days": LOOKBACK_DAYS,
        "min_train_labels": MIN_LABELS, "min_per_class": MIN_PER_CLASS, "models": list(MODELS),
        "folds": folds, "predictions": evaluations, "metrics": _metrics(evaluations),
        "reliability": reliability_report(evaluations, MODELS),
        "fold_performance": fold_performance(evaluations, folds, MODELS),
        "research_only": True, "execution_claim": False, "tuning": False,
    }
