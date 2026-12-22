import pandas as pd
import pytest

from crypto_alpha.calendar_folds import make_folds, split_fold
from crypto_alpha.strategy_allocation import allocate_family_scores
from crypto_alpha.strategy_registry import FAMILIES, family_availability, family_scores


def test_family_registry_discloses_missing_sources_and_keeps_families_separate():
    times = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    panel = pd.DataFrame({"symbol": ["A", "B"], "mom_24h": [0.2, -0.1],
                          "btc_residual_mom_24h": [0.1, -0.2],
                          "shock_reversal_4h": [0.1, 0.3],
                          "volume_surprise_24h": [1.0, 2.0]}, index=times)
    assert len(FAMILIES) == 5
    coverage = family_availability(panel).set_index("family")
    assert coverage.loc["momentum", "available_rows"] == 2
    assert coverage.loc["extreme_altcoin", "available_rows"] == 0
    assert set(family_scores(panel).family) == {"momentum", "rebound"}


def test_forward_folds_purge_label_window_and_reject_late_features():
    times = pd.date_range("2024-01-01", periods=24 * 24, freq="h", tz="UTC")
    folds = make_folds(times, train_days=10, test_days=5, label_hours=24,
                       embargo_hours=12)
    assert len(folds) >= 2
    fold = folds[0]
    assert fold.train_end + pd.Timedelta(hours=36) == fold.test_start
    frame = pd.DataFrame({"observed_at": times, "x": 1}, index=times)
    train, test = split_fold(frame, fold, label_hours=24, observed_at="observed_at")
    assert train.index.max() + pd.Timedelta(hours=24) < test.index.min()
    frame.loc[test.index[0], "observed_at"] = test.index[0] + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="after decision"):
        split_fold(frame, fold, label_hours=24, observed_at="observed_at")


def test_allocation_requires_approval_and_explicit_eligibility():
    timestamp = pd.Timestamp("2024-01-01", tz="UTC")
    scores = pd.DataFrame({"timestamp": [timestamp] * 4, "symbol": ["A", "B", "A", "B"],
                           "family": ["momentum", "momentum", "rebound", "rebound"],
                           "score": [0.9, 0.1, 0.1, 0.9]})
    eligible = pd.DataFrame({"timestamp": [timestamp, timestamp],
                             "symbol": ["A", "B"], "eligible": [True, True]})
    only_momentum = allocate_family_scores(scores, approved_families={"momentum": 0.2},
                                           eligible=eligible, max_asset_weight=0.1)
    assert only_momentum.set_index("symbol").loc["A", "weight"] == pytest.approx(0.1)
    combined = allocate_family_scores(scores, approved_families={"momentum": 0.2,
                                                                  "rebound": 0.2},
                                      eligible=eligible)
    assert combined.weight.abs().sum() == pytest.approx(0)
    with pytest.raises(ValueError, match="eligibility"):
        allocate_family_scores(scores, approved_families={"momentum": 0.2},
                               eligible=eligible.iloc[:1])
