import numpy as np
import pandas as pd

from cascade_wait import capacity, timing
from cascade_wait_check import compare


def test_iv_time_and_gaps():
    t = pd.date_range("2026-07-14", periods=5, freq="h", tz="UTC")
    iv = pd.DataFrame({"BTC": [50, 55, 52, 60, 70], "ETH": [70, 75, 72, 80, 90]}, index=t)
    events = pd.Series([t[1] + pd.Timedelta(minutes=55)], index=[23])
    d = timing(events, iv)
    assert d.loc[23, "rise"] > 0 > d.loc[23, "follow"]
    iv.loc[t[3] :] = 1
    pd.testing.assert_frame_equal(timing(events, iv), d)
    iv.loc[t[2], "ETH"] = np.nan
    assert np.isnan(timing(events, iv).loc[23, "follow"])


def test_entry_slots():
    y = pd.DataFrame(
        {"event": [1] * 21 + [2], "symbol": range(22), "entry": [4] * 21 + [5], "ratio": range(22)}
    )
    assert set(capacity(y).symbol) == set(range(1, 22))


def test_daily_blocks():
    days = pd.date_range("2026-07-13", periods=3)
    x = pd.DataFrame(
        dict(date=days.repeat(2), net=[1, -2] * 3, size=100, rise=1, follow=[-1, 1] * 3)
    )
    result = compare(x, days)
    assert result["difference_lo"] == result["difference_hi"] == 300
