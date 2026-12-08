import numpy as np
import pandas as pd

from crypto_alpha.factors import build_research_panel
from crypto_alpha.research import evaluate_factors


def synthetic_panel(hours: int = 220, symbols: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    timestamps = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    frames = []
    names = ["BTCUSDT"] + [f"COIN{i}USDT" for i in range(1, symbols)]
    for i, symbol in enumerate(names):
        returns = rng.normal(0.0001 + i * 0.00001, 0.01, hours)
        close = 100 * np.exp(np.cumsum(returns))
        frames.append(pd.DataFrame({
            "symbol": symbol,
            "open": close * (1 + rng.normal(0, 0.001, hours)),
            "close": close,
            "quote_volume": rng.lognormal(15, 0.5, hours),
            "taker_buy_quote_volume": rng.lognormal(14.3, 0.3, hours),
        }, index=timestamps))
    panel = pd.concat(frames).sort_index()
    panel.index.name = "timestamp"
    return panel


def test_targets_start_at_next_open() -> None:
    raw = synthetic_panel()
    result = build_research_panel(raw)
    btc = result[result["symbol"] == "BTCUSDT"]
    expected = btc["open"].iloc[5] / btc["open"].iloc[1] - 1
    assert np.isclose(btc["fwd_return_4h"].iloc[0], expected)


def test_rank_ic_pipeline_returns_all_horizons() -> None:
    panel = build_research_panel(synthetic_panel())
    summary, series = evaluate_factors(panel, ["mom_24h"])
    assert set(summary["horizon_hours"]) == {1, 4, 8, 24}
    assert summary["observations"].max() > 0
    assert {"factor", "horizon_hours", "rank_ic"}.issubset(series.columns)
