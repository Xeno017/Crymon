import pandas as pd
import pytest

from otm_trend import classify, trend


def test_calendar_and_no_future():
    days = pd.date_range("2025-01-01", periods=34, tz="UTC")
    p = pd.Series([100] * 30 + [110, 90, 100, 200], index=days)
    result = trend(p, days[30:33])
    assert result.signal.tolist() == ["C", "P", "flat"]
    pd.testing.assert_frame_equal(result, trend(p.iloc[:-1], days[30:33]))
    with pytest.raises(ValueError):
        trend(p.iloc[1:], days[30:33])


def test_only_three_days_and_no_fallback():
    x = pd.DataFrame(
        dict(
            day=[1, 1, 1, 2, 2, 3],
            coin="ETH",
            side=["C", "P", "CP", "C", "P", "P"],
            signal=["P", "P", "P", "P", "P", "flat"],
            tenor=[3, 3, 3, 3, 7, 3],
        )
    )
    a = classify(x)
    assert a.rule.tolist() == ["reverse", "trend", "both", "reverse"]
    assert a.paired.tolist() == [True, True, True, False]
