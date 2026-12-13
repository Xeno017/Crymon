"""Run the actual Ridge/XGBoost pipeline on deterministic synthetic rows only."""
from __future__ import annotations

import pandas as pd

from research_rebound_models import compare_models


def main() -> None:
    days = pd.date_range("2024-01-01T01:00:00Z", periods=13, freq="D")
    rows = []
    for d, t in enumerate(days):
        for i in range(8):
            rows.append({
                "decision_at": t, "label_end_at": t + pd.Timedelta(hours=4),
                "symbol": f"FIXTURE{i:02}", "log_reversal_4h": ((i + 2 * d) % 8) * 0.001,
                "lower_wick": (i + 0.2 * d) / 100,
                "selling_absorption_clv": ((7 - i + d) % 8) / 20,
                "price_return": (i - 3.5) / 200 + d / 10000,
            })
    result = compare_models(pd.DataFrame(rows), train_dates=5, validation_dates=3, test_dates=3)
    if not result["folds"] or set(result["models"]) != {
        "reversal_only", "equal_weight", "ridge", "xgboost",
    }:
        raise RuntimeError("Expected all models and a purged validation fold")
    if any(fold["xgb_best_iteration"] < 0 for fold in result["folds"]):
        raise RuntimeError("Actual XGBoost train/validation not observed")
    if result["models"]["xgboost"]["test_decisions"] < 3:
        raise RuntimeError("No test results delivered by XGBoost")
    print("Passed: actual Ridge + XGBoost training and evaluation on synthetic data.")


if __name__ == "__main__":
    main()
