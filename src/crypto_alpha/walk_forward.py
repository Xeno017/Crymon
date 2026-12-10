"""Calendar-grouped, label-aware splits for forward-looking panel outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """Positional indices for iloc and UTC starts of the planned windows."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_start: pd.Timestamp
    validation_start: pd.Timestamp
    test_start: pd.Timestamp


def _utc_index(values: pd.Series, name: str) -> pd.DatetimeIndex:
    # Fast path for an already typed tz-aware Series; check awareness before
    # conversion so naive source timestamps never silently acquire a timezone.
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        timestamps = pd.DatetimeIndex(values)
        if not timestamps.hasnans:
            return timestamps.tz_convert("UTC")
    elif not pd.api.types.is_datetime64_any_dtype(values.dtype):
        try:
            parsed = values.map(pd.Timestamp)
            if not parsed.isna().any() and all(t.tzinfo is not None for t in parsed):
                return pd.DatetimeIndex(pd.to_datetime(parsed, utc=True))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must contain timezone-aware timestamps") from exc
    raise ValueError(f"{name} must contain nonmissing timezone-aware timestamps")


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def purged_walk_forward(
    samples: pd.DataFrame,
    *,
    train_dates: int,
    validation_dates: int,
    test_dates: int,
    step_dates: int | None = None,
    expanding: bool = False,
    decision_col: str = "decision_at",
    label_end_col: str = "label_end_at",
) -> list[WalkForwardFold]:
    """Return rolling/expanding splits sized in observed UTC decision dates.

    All panel rows on a UTC date are assigned to the same planned window.
    Train and validation rows are subsequently purged if their outcome is not
    fully observable strictly before the next window's first decision time.
    Input row order need not be chronological; use the results with `iloc`.
    The default test step equals its window width. A larger step is allowed,
    but overlapping test *decision* windows are rejected. This does not make
    overlapping forward test outcomes statistically independent.
    """
    train_dates = _positive_int(train_dates, "train_dates")
    validation_dates = _positive_int(validation_dates, "validation_dates")
    test_dates = _positive_int(test_dates, "test_dates")
    step_dates = (
        test_dates if step_dates is None else _positive_int(step_dates, "step_dates")
    )
    if step_dates < test_dates:
        raise ValueError("step_dates cannot be smaller than test_dates")
    for name in (decision_col, label_end_col):
        if name not in samples.columns:
            raise ValueError(f"Missing required column {name}")
    decision = _utc_index(samples[decision_col], decision_col)
    label_end = _utc_index(samples[label_end_col], label_end_col)
    if (label_end <= decision).any():
        raise ValueError("Every label_end_at must be strictly after its decision_at")

    dates = decision.normalize()
    observed_dates = dates.unique().sort_values()
    window = train_dates + validation_dates + test_dates
    if len(observed_dates) < window:
        raise ValueError(f"Need {window} observed UTC decision dates for one full fold")
    date_id = observed_dates.get_indexer(dates)
    starts = pd.Series(decision).groupby(date_id, sort=True).min()
    result = []
    for origin in range(0, len(observed_dates) - window + 1, step_dates):
        first_train = 0 if expanding else origin
        first_validation = origin + train_dates
        first_test = first_validation + validation_dates
        last_test = first_test + test_dates
        validation_start = starts.iloc[first_validation]
        test_start = starts.iloc[first_test]
        train = np.flatnonzero(
            (first_train <= date_id) & (date_id < first_validation)
            & (label_end < validation_start)
        )
        validation = np.flatnonzero(
            (first_validation <= date_id) & (date_id < first_test)
            & (label_end < test_start)
        )
        test = np.flatnonzero((first_test <= date_id) & (date_id < last_test))
        if not train.size or not validation.size:
            empty = "training" if not train.size else "validation"
            raise ValueError(f"{empty.capitalize()} is empty after purging fold at {test_start}")
        result.append(WalkForwardFold(
            train=train,
            validation=validation,
            test=test,
            train_start=starts.iloc[first_train],
            validation_start=validation_start,
            test_start=test_start,
        ))
    return result
