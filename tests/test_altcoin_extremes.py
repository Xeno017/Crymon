import pandas as pd

from research_altcoin_extremes import summarize_daily


def test_zero_volume_spike_cannot_create_extreme_runup_label():
    days = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC")
    daily = pd.DataFrame({"close": [1.0] * 20,
                          "quote_volume": [200_000.0] * 20}, index=days)
    daily.loc[days[15], "close"] = 1000.0
    daily.loc[days[15], "quote_volume"] = 0.0
    result = summarize_daily(daily)
    assert result["max_trough_to_peak_multiple"] == 1.0
    assert result["active_days"] == 19
