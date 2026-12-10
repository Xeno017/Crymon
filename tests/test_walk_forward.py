import pandas as pd
import pytest

from crypto_alpha.walk_forward import purged_walk_forward


def _sample(n=8):
    dates = pd.date_range("2024-04-01T01:00:00Z", periods=n, freq="D")
    return pd.DataFrame([
        {"symbol": symbol, "decision_at": start, "label_end_at": start + pd.Timedelta(hours=6)}
        for start in dates
        for symbol in ("ADA", "BTC")
    ])


def test_purges_boundary_inclusive_and_keeps_panel_groups_in_same_windows():
    raw = _sample()
    train_boundary = raw.loc[6, "decision_at"]
    test_boundary = raw.loc[10, "decision_at"]
    # Both equality and crossing are unsafe, in both preceding splits.
    raw.loc[4, "label_end_at"] = train_boundary
    raw.loc[5, "label_end_at"] = train_boundary + pd.Timedelta(seconds=1)
    raw.loc[8, "label_end_at"] = test_boundary
    raw.loc[9, "label_end_at"] = test_boundary + pd.Timedelta(seconds=1)
    rows = raw.sample(frac=1, random_state=7)
    folds = purged_walk_forward(rows, train_dates=3, validation_dates=2, test_dates=2)
    assert len(folds) == 1
    fold = folds[0]
    assert fold.validation_start == train_boundary
    assert fold.test_start == test_boundary
    assert sorted(rows.iloc[fold.train].index) == [0, 1, 2, 3]
    assert sorted(rows.iloc[fold.validation].index) == [6, 7]
    assert sorted(rows.iloc[fold.test].index) == [10, 11, 12, 13]
    assert rows.iloc[fold.train].label_end_at.max() < fold.validation_start
    assert rows.iloc[fold.validation].label_end_at.max() < fold.test_start


def test_utc_decision_dates_are_grouped_and_test_windows_do_not_overlap():
    raw = _sample(10)
    # Different intraday decisions still belong to the same UTC date.
    raw.loc[1::2, "decision_at"] += pd.Timedelta(hours=3)
    kwargs = dict(train_dates=3, validation_dates=2, test_dates=2)
    rolling = purged_walk_forward(raw, **kwargs)
    expanding = purged_walk_forward(raw, **kwargs, expanding=True)
    assert len(rolling) == len(expanding) == 2
    assert set(rolling[0].test).isdisjoint(rolling[1].test)
    assert set(rolling[1].train) < set(expanding[1].train)
    for fold in rolling:
        for split in (fold.train, fold.validation, fold.test):
            by_day = raw.iloc[split].groupby(
                raw.iloc[split].decision_at.dt.normalize()
            ).symbol.nunique()
            assert by_day.eq(2).all()


def test_rejects_naive_and_non_forward_labels():
    raw = _sample()
    kwargs = dict(train_dates=3, validation_dates=2, test_dates=2)
    with pytest.raises(ValueError, match="timezone-aware"):
        purged_walk_forward(raw.assign(decision_at=raw.decision_at.dt.tz_localize(None)), **kwargs)
    with pytest.raises(ValueError, match="strictly after"):
        purged_walk_forward(raw.assign(label_end_at=raw.decision_at), **kwargs)
