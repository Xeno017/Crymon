import numpy as np
import pandas as pd

from crypto_alpha.portfolio import performance_metrics, run_backtest


def test_cost_is_turnover_times_bps() -> None:
    timestamps = pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T04:00Z"])
    panel = pd.DataFrame({
        "timestamp": [timestamps[0], timestamps[0], timestamps[1], timestamps[1]],
        "symbol": ["A", "B", "A", "B"],
        "fwd_return_4h": [0.02, -0.01, 0.01, -0.02],
    }).set_index("timestamp")
    weights = pd.DataFrame({
        "timestamp": [timestamps[0], timestamps[0], timestamps[1], timestamps[1]],
        "symbol": ["A", "B", "A", "B"],
        "weight": [1.0, -1.0, -1.0, 1.0],
    }).set_index(["timestamp", "symbol"])
    result, _ = run_backtest(panel, weights, one_way_cost_bps=10)
    assert np.isclose(result["cost"].iloc[0], 0.002)
    assert np.isclose(result["cost"].iloc[1], 0.004)


def test_metrics_include_drawdown() -> None:
    metrics = performance_metrics(pd.Series([0.1, -0.2, 0.05]), periods_per_year=3)
    assert metrics["max_drawdown"] < 0
    assert metrics["periods"] == 3
