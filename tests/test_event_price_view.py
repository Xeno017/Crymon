import pandas as pd
import pytest
from test_single_coin_shock import minutes

from crypto_alpha.event_price_view import event_price_window
from crypto_alpha.long_rebound import _long_rebound_prepared
from crypto_alpha.single_coin_shock import _prepare


def test_chart_keeps_actual_minute_end_times_and_cutoff():
    data = minutes()
    cutoff = data.available_at.iloc[124]
    prepared = _prepare(data, cutoff)
    event, = _long_rebound_prepared(prepared)["events"]
    chart = event_price_window(prepared, event)
    assert len(chart) == 157
    assert chart.iloc[-1]["距冲击开始分钟"] == 37
    assert chart.iloc[124]["分钟结束 UTC"] == cutoff.isoformat()
    assert chart.iloc[124]["收盘价"] == 99
    assert chart.iloc[125:]["收盘价"].isna().all()
    assert set(chart.iloc[125:]["状态"]) == {"尚未结束"}


def test_chart_quarantines_missing_and_late_prices_without_connecting_gaps():
    data = minutes()
    data.loc[129, "usable"] = False
    data.loc[130, "available_at"] += pd.Timedelta(days=1)
    prepared = _prepare(data.drop(132), data.available_at.iloc[-1])
    event, = _long_rebound_prepared(prepared)["events"]
    chart = event_price_window(prepared, event)
    assert chart.iloc[[129, 130, 132]]["状态"].tolist() == ["不可用", "未收到或缺失", "未收到或缺失"]
    assert chart.iloc[[129, 130, 132]]["收盘价"].isna().all()
    assert chart.iloc[128]["连续区段"] < chart.iloc[131]["连续区段"] < chart.iloc[133]["连续区段"]
    event["detected_at"] = (prepared.as_of + pd.Timedelta(seconds=1)).isoformat()
    with pytest.raises(ValueError, match="formed"):
        event_price_window(prepared, event)


def test_blind_view_cannot_read_prices_after_case_or_emit_labels():
    from pandas.testing import assert_frame_equal

    from crypto_alpha.event_price_view import blind_shape_window

    data = minutes()
    cutoff = data.available_at.iloc[-1]
    prepared = _prepare(data, cutoff)
    event, = _long_rebound_prepared(prepared)["events"]
    first = blind_shape_window(prepared, event)
    assert len(first) == 125 and first.iloc[-1]["距冲击开始分钟"] == 5
    assert list(first) == ["距冲击开始分钟", "相对冲击前收盘 bp", "连续区段"]
    assert first.iloc[119]["相对冲击前收盘 bp"] == 0
    data.loc[125:, ["open", "high", "low", "close"]] = 72.0
    event["price_path"] = {"intentionally_untrusted_outcome": 100}
    second = blind_shape_window(_prepare(data, cutoff), event)
    assert_frame_equal(first, second)
