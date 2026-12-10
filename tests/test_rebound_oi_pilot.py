import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest

from research_rebound_oi_pilot import evaluate_panel, metric_archive, oi_flush, price_features


def test_assumed_clock_is_strict_and_stale_or_malformed_values_are_missing():
    decision = pd.Timestamp("2024-04-01T07:00Z")
    index = pd.to_datetime([
        "2024-04-01T00:55Z", "2024-04-01T01:00Z", "2024-04-01T01:55Z",
        "2024-04-01T02:00Z", "2024-04-01T04:55Z", "2024-04-01T05:00Z",
        "2024-04-01T05:55Z", "2024-04-01T06:00Z",
    ], utc=True)
    values = pd.Series([150, 500, 200, 500, 100, 500, 120, 500], index=index)
    assert oi_flush(values, decision, 60) == pytest.approx(np.log(200 / 120))
    assert oi_flush(values, decision, 120) == pytest.approx(np.log(150 / 100))
    assert np.isnan(oi_flush(values.drop(index[6:]), decision, 60))
    assert np.isnan(oi_flush(values.where(values.ne(120)), decision, 60))


def test_metrics_use_quantity_and_sort_verified_archive_labels(tmp_path):
    symbol = "BTCUSDT"
    day = pd.Timestamp("2024-04-01", tz="UTC")
    name = "BTCUSDT-metrics-2024-04-01.zip"
    archive = tmp_path / name
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name.replace(".zip", ".csv"),
                   "create_time,symbol,sum_open_interest,sum_open_interest_value\n"
                   "2024-04-01 00:05:00,BTCUSDT,150,20000\n"
                   "2024-04-01 00:00:00,BTCUSDT,100,30000\n")
    (tmp_path / f"{name}.CHECKSUM").write_text(
        f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {name}\n")
    meta, values = metric_archive((symbol, day), tmp_path, cached_only=True)
    assert meta["status"] == "verified"
    assert values.tolist() == [100, 150]
    assert values.index.is_monotonic_increasing


def test_price_features_match_registry_and_use_delayed_open():
    day = pd.Timestamp("2024-04-01", tz="UTC")
    index = pd.date_range(day, periods=33, freq="h")
    bars = pd.DataFrame({
        "open": 100, "high": 110, "low": 90, "close": 100, "quote": 200, "taker_quote": 50
    }, index=index)
    bars.loc[index[6], "close"] = 96
    bars.loc[index[32], "open"] = 105
    reversal, absorption, label = price_features(bars, day)
    assert reversal == pytest.approx(np.log(100 / 96))
    assert absorption == pytest.approx(0.15)
    assert label == pytest.approx(0.05)


def test_all_tied_stays_flat_and_common_delay_mask_excludes_missing_rows():
    panel = pd.DataFrame({
        "date": "2024-04-01", "symbol": list("ABCDEFG"),
        "reversal": 1.0, "absorption": 0.0, "oi_60": 1.0,
        "oi_120": [1, 1, 1, 1, 1, 1, None], "outcome": np.arange(7) / 100,
    })
    result = evaluate_panel(panel)
    assert len(result) == 10
    assert result["count"].eq(6).all()
    assert not result["active"].any()
    assert result["price_spread"].eq(0).all()
