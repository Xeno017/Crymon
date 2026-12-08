import zipfile

import numpy as np
import pandas as pd
import pytest

from crypto_alpha.metrics import (
    FIELDS,
    account_components,
    align_metrics,
    oi_factors,
    read_metrics,
    validate_metrics_manifest,
)


def test_account_components_exclude_current_from_history_and_cannot_see_future():
    grid = pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC")
    scores = pd.DataFrame({"A": [0.] * 10 + [10.] * 10}, index=grid)
    result = account_components(scores, window_hours=6, min_hours=4)
    assert result["prior30d_level"].iloc[10, 0] == 0
    assert result["within_asset_deviation"].iloc[10, 0] == 10
    assert np.isnan(result["within_asset_zscore"].iloc[10, 0])
    scores.iloc[14:, 0] = -100
    changed = account_components(scores, window_hours=6, min_hours=4)
    for name in result:
        pd.testing.assert_frame_equal(result[name].iloc[:14], changed[name].iloc[:14])


def test_account_components_reject_gapped_hourly_history():
    grid = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC").delete(5)
    with pytest.raises(ValueError, match="exact hourly grid"):
        account_components(pd.DataFrame({"A": 1.}, index=grid), window_hours=6, min_hours=4)


def metrics_frame(times, values):
    frame = pd.DataFrame({field: values for field in FIELDS}, index=pd.to_datetime(times, utc=True))
    frame["symbol"] = "BTCUSDT"
    return frame


def test_snapshot_after_assumed_availability_cutoff_cannot_enter_signal():
    raw = metrics_frame(["2024-01-01T00:45Z", "2024-01-01T00:55Z"], [1, 100])
    grid = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    result = align_metrics(raw, grid, ["BTCUSDT"], assumed_delay_minutes=10)
    assert result["sum_open_interest"].iloc[0, 0] == 1
    assert np.isnan(result["sum_open_interest"].iloc[1, 0])


def test_invalid_snapshot_is_not_backfilled_from_earlier_positive_snapshot():
    raw = metrics_frame(["2024-01-01T00:35Z", "2024-01-01T00:45Z"], [2, 0])
    grid = pd.date_range("2024-01-01", periods=1, freq="h", tz="UTC")
    result = align_metrics(raw, grid, ["BTCUSDT"])
    assert np.isnan(result["sum_open_interest"].iloc[0, 0])


def test_future_metric_change_cannot_change_past_signal():
    raw = metrics_frame(["2024-01-01T00:45Z", "2024-01-01T01:45Z"], [2, 3])
    grid = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    first = align_metrics(raw, grid, ["BTCUSDT"])
    changed = raw.copy()
    changed.loc[changed.index >= grid[1], FIELDS] *= 100
    second = align_metrics(changed, grid, ["BTCUSDT"])
    pd.testing.assert_frame_equal(first["sum_open_interest"].iloc[:1], second["sum_open_interest"].iloc[:1])


def test_conflicting_duplicate_snapshots_are_not_silently_selected(tmp_path):
    frame = metrics_frame(["2024-01-01T00:00Z", "2024-01-01T00:00Z"], [1, 2])
    frame["create_time"] = frame.index.astype(str)
    with zipfile.ZipFile(tmp_path / "BTCUSDT-metrics-2024-01-01.zip", "w") as archive:
        archive.writestr("test.csv", frame.to_csv(index=False))
    with pytest.raises(ValueError, match="Conflicting metrics labels"):
        read_metrics(tmp_path, ["BTCUSDT"], "2024-01-01", "2024-01-01")


def test_tied_funding_cannot_create_a_phantom_oi_interaction():
    grid = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    oi = pd.DataFrame({"A": np.exp(np.arange(200) * 0.001),
                       "B": np.exp(np.arange(200) * 0.002)}, index=grid)
    aligned = {field: oi.copy() for field in FIELDS}
    carry = pd.DataFrame(-0.0001, index=grid, columns=oi.columns)
    result = oi_factors(aligned, carry, oi * 100)
    np.testing.assert_allclose(result["carry_x_oi_growth"].iloc[-1], 0)


def test_untradable_extreme_asset_cannot_change_tradable_interaction_rank():
    grid = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    oi = pd.DataFrame({"A": np.exp(np.arange(200) * 0.001),
                       "B": np.exp(np.arange(200) * 0.002),
                       "C": np.exp(np.arange(200) * 0.003)}, index=grid)
    aligned = {field: oi.copy() for field in FIELDS}
    carry = pd.DataFrame({"A": 1, "B": 2, "C": 3}, index=grid)
    universe = pd.DataFrame({"A": True, "B": True, "C": False}, index=grid)
    first = oi_factors(aligned, carry, oi * 100, universe)["carry_x_oi_growth"]
    carry["C"] = -1e9
    second = oi_factors(aligned, carry, oi * 100, universe)["carry_x_oi_growth"]
    pd.testing.assert_frame_equal(first[["A", "B"]], second[["A", "B"]])


def test_manifest_order_does_not_change_cache_source_identity():
    manifest = pd.DataFrame({"symbol": ["A", "B"], "month": ["2024-01-01"] * 2,
        "kind": ["metrics"] * 2, "status": ["verified"] * 2, "sha256": ["a" * 64, "b" * 64]})
    first = validate_metrics_manifest(manifest, ["A", "B"], "2024-01-01", "2024-01-01")
    second = validate_metrics_manifest(manifest.iloc[::-1], ["A", "B"], "2024-01-01", "2024-01-01")
    assert first == second
    changed = manifest.copy()
    changed.loc[0, "sha256"] = "c" * 64
    assert validate_metrics_manifest(changed, ["A", "B"], "2024-01-01", "2024-01-01") != first


def test_duplicate_manifest_rows_cannot_fake_complete_download():
    manifest = pd.DataFrame({"symbol": ["A", "A"], "month": ["2024-01-01"] * 2,
        "kind": ["metrics"] * 2, "status": ["verified"] * 2, "sha256": ["a" * 64] * 2})
    with pytest.raises(ValueError, match="incomplete or has duplicate"):
        validate_metrics_manifest(manifest, ["A", "B"], "2024-01-01", "2024-01-01")
