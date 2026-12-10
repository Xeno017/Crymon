import pandas as pd
import pytest

from research_rebound_pilot import build_panel, evaluate


def test_rebound_features_only_use_completed_bars_and_label_uses_delayed_opens():
    idx = pd.date_range("2024-04-01T20:00Z", periods=31, freq="h")
    raw = pd.DataFrame(
        {"open": 100.0, "high": 110.0, "low": 90.0, "close": 100.0,
         "quote": 200.0, "taker_quote": 50.0},
        index=idx,
    )
    decision_bar = idx[4]
    raw.loc[decision_bar, ["open", "close", "low", "high"]] = [96, 92, 80, 100]
    raw.loc[idx[6], "open"] = 96
    raw.loc[idx[30], "open"] = 108
    observed = build_panel(raw, "TESTUSDT").iloc[0]
    assert observed.decision == pd.Timestamp("2024-04-02T01:00Z")
    assert observed.reversal == pytest.approx(0.0833816089)
    assert observed.lower_wick == pytest.approx(0.6)
    assert observed.selling_absorption == pytest.approx(0.45)
    assert observed.price_return == pytest.approx(0.125)
    raw.loc[idx[6], ["open", "close", "taker_quote"]] = [90, 109, 170]
    updated = build_panel(raw, "TESTUSDT").iloc[0]
    assert updated.lower_wick == observed.lower_wick
    assert updated.selling_absorption == observed.selling_absorption
    assert updated.reversal == observed.reversal
    assert updated.price_return == pytest.approx(0.2)


def test_evaluate_applies_same_matched_sample_for_all_scores():
    rows = pd.DataFrame({
        "decision": pd.Timestamp("2024-04-02T01:00Z"),
        "symbol": list("ABCDEFGH"),
        "reversal": [1, 2, 3, 4, 5, 6, 100, 200],
        "lower_wick": [1, 2, 3, 4, 5, 6, None, 200],
        "selling_absorption": [1, 2, 3, 4, 5, 6, 100, 200],
        "selling_absorption_clv": [1, 2, 3, 4, 5, 6, 100, 200],
        "price_return": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 9, None],
    })
    with pytest.raises(ValueError, match="No eligible decision"):
        evaluate(rows)
    complete = rows.iloc[:-1].copy()
    combined = pd.concat([complete, rows.assign(decision=pd.Timestamp("2024-04-03T01:00Z"))])
    result, missing_labels = evaluate(combined)
    assert len(result) == 1
    assert result.universe_count.iloc[0] == 6
    assert missing_labels == 1
    assert result.reversal_price_spread.iloc[0] == pytest.approx(0.02)
    assert result.lower_wick_price_spread.iloc[0] == pytest.approx(0.02)
    assert result.selling_absorption_price_spread.iloc[0] == pytest.approx(0.02)
