"""Calendar-forward validation with explicit label-window purge and embargo."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(timestamps: pd.DatetimeIndex, *, train_days: int, test_days: int,
               label_hours: int, embargo_hours: int = 0) -> list[Fold]:
    """Train only on labels completed before test; test dates are disjoint."""
    if any(x <= 0 for x in (train_days, test_days, label_hours)) or embargo_hours < 0:
        raise ValueError("Invalid fold duration")
    if timestamps.tz is None or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be sorted and timezone-aware")
    dates = timestamps.unique()
    if len(dates) == 0:
        return []
    first = dates[0]
    last = dates[-1]
    train_span = pd.Timedelta(days=train_days)
    test_span = pd.Timedelta(days=test_days)
    gap = pd.Timedelta(hours=label_hours + embargo_hours)
    folds = []
    test_start = first + train_span + gap
    while test_start <= last:
        train_start = test_start - gap - train_span
        train_end = test_start - gap
        test_end = min(test_start + test_span, last + pd.Timedelta(nanoseconds=1))
        if ((dates >= train_start) & (dates < train_end)).any() and (
            (dates >= test_start) & (dates < test_end)
        ).any():
            folds.append(Fold(train_start, train_end, test_start, test_end))
        test_start += test_span
    return folds


def split_fold(frame: pd.DataFrame, fold: Fold, *, label_hours: int,
               observed_at: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require full forward-label availability and source receipt by decision time."""
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Timezone-aware decision-time index required")
    if label_hours <= 0 or fold.train_end + pd.Timedelta(hours=label_hours) > fold.test_start:
        raise ValueError("Train label crosses test boundary")
    if observed_at is not None:
        if observed_at not in frame:
            raise ValueError("Missing receipt timestamp")
        received = pd.to_datetime(frame[observed_at], utc=True)
        if (received > frame.index).any():
            raise ValueError("Feature received after decision time")
    train = frame.loc[(frame.index >= fold.train_start) & (frame.index < fold.train_end)].copy()
    test = frame.loc[(frame.index >= fold.test_start) & (frame.index < fold.test_end)].copy()
    return train, test
