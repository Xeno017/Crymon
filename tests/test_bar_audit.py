import pandas as pd
import pytest

from crypto_alpha.bar_audit import audit_kline_frame


def frame():
    times = pd.date_range("2023-01-01", periods=4, freq="h", tz="UTC")
    return pd.DataFrame({"open_time": times.as_unit("ms").asi8,
        "open": 2., "high": 2., "low": 2., "close": 2.,
        "volume": [10., 0., 0., 0.], "quote_volume": [20., 0., 0., 0.]})


def test_stale_zero_volume_rows_do_not_extend_observed_activity():
    result = audit_kline_frame(frame(), "2023-01")
    assert result["rows"] == 4 and result["positive_quote_rows"] == 1
    assert result["zero_quote_rows"] == 3
    assert result["last_bar"] == "2023-01-01T03:00:00+00:00"
    assert result["last_positive_quote_bar"] == "2023-01-01T00:00:00+00:00"


def test_historical_source_cannot_silently_duplicate_or_relocate_bars():
    with pytest.raises(ValueError, match="Duplicate"):
        audit_kline_frame(pd.concat([frame(), frame()]), "2023-01")
    with pytest.raises(ValueError, match="expected month"):
        audit_kline_frame(frame(), "2023-02")
    invalid = frame()
    invalid.loc[0, "high"] = 1.
    with pytest.raises(ValueError, match="OHLC"):
        audit_kline_frame(invalid, "2023-01")
