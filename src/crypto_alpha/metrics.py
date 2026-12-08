"""Point-in-time assumptions and quality checks for archived futures metrics."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["sum_open_interest", "sum_open_interest_value",
          "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
          "count_long_short_ratio"]


def validate_metrics_manifest(manifest, symbols, start, end):
    keys = ["symbol", "month", "kind"]
    if not {*keys, "status", "sha256"}.issubset(manifest.columns):
        raise ValueError("Incomplete metrics manifest schema")
    expected = {(s, d.strftime("%Y-%m-%d"), "metrics") for s in symbols
                for d in pd.date_range(start, end)}
    actual = set(zip(manifest.symbol, manifest.month, manifest.kind))
    if (len(manifest) != len(expected) or actual != expected or
            manifest.duplicated(keys).any() or
            not manifest.status.isin(["verified", "unavailable"]).all()):
        raise ValueError("Metrics manifest is incomplete or has duplicate/unexpected requests")
    verified = manifest.loc[manifest.status == "verified", "sha256"].fillna("")
    if not verified.str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError("Verified metrics archive lacks a SHA-256 digest")
    canonical = manifest[[*keys, "status", "sha256"]].fillna("").sort_values(keys)
    fingerprint = hashlib.sha256(json.dumps(canonical.to_dict(orient="records"),
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return fingerprint


def read_metrics(folder: Path, symbols=None, start="2023-01-01", end="2024-12-31"):
    frames, audits = [], []
    pattern = f"{symbols[0]}-metrics-*.zip" if symbols and len(symbols) == 1 else "*-metrics-*.zip"
    for path in sorted(folder.glob(pattern)):
        symbol, day = path.stem.split("-metrics-")
        if symbols and symbol not in symbols or not start <= day <= end:
            continue
        with zipfile.ZipFile(path) as archive:
            frame = pd.read_csv(archive.open(archive.namelist()[0]))
        if not {"create_time", "symbol", *FIELDS}.issubset(frame.columns):
            raise ValueError(f"Unexpected metrics schema: {path.name}")
        frame["timestamp"] = pd.to_datetime(frame.create_time, utc=True)
        if not frame.symbol.eq(symbol).all():
            raise ValueError(f"Symbol mismatch in {path.name}")
        for col in FIELDS:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        audits.append({"symbol": symbol, "day": day, "rows": len(frame),
            "duplicate_labels": int(frame.timestamp.duplicated().sum()),
            "nonpositive_oi": int((frame.sum_open_interest <= 0).sum()),
            "missing_values": int(frame[FIELDS].isna().sum().sum())})
        frames.append(frame[["timestamp", "symbol", *FIELDS]])
    if not frames:
        raise FileNotFoundError("No metrics archives in requested window")
    raw = pd.concat(frames, ignore_index=True)
    keys = ["timestamp", "symbol"]
    duplicate = raw.duplicated(keys, keep=False)
    if duplicate.any():
        conflicts = raw.loc[duplicate].groupby(keys)[FIELDS].nunique(dropna=False).max(axis=1)
        if (conflicts > 1).any():
            raise ValueError("Conflicting metrics labels; resolve source semantics before use")
        raw = raw.drop_duplicates(keys)
    return raw.sort_values(keys).set_index("timestamp"), pd.DataFrame(audits)


def align_metrics(raw, grid, columns, assumed_delay_minutes=10, max_staleness_minutes=20):
    """Shift labels to an ASSUMED available time; not proven publication times.

    A conservative lag is a sensitivity assumption, not historical publication
    provenance. Fields unavailable by decision close or stale are withheld.
    """
    if assumed_delay_minutes < 0 or max_staleness_minutes < 0:
        raise ValueError("Timing assumptions cannot be negative")
    decisions = grid + pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1)
    result = {}
    for field in FIELDS:
        output = pd.DataFrame(index=grid, columns=columns, dtype=float)
        for symbol, group in raw.groupby("symbol"):
            if symbol not in columns:
                continue
            values = group[field].where(group[field] > 0)
            values.index = group.index + pd.Timedelta(minutes=assumed_delay_minutes)
            # Do not backfill invalid snapshots from an earlier positive one.
            output[symbol] = values.reindex(decisions, method="ffill",
                tolerance=pd.Timedelta(minutes=max_staleness_minutes)).to_numpy()
        result[field] = output
    return result


def oi_factors(aligned, carry_score, quote_volume, rank_universe=None):
    oi = aligned["sum_open_interest"]
    oi_growth = np.log(oi / oi.shift(24))
    oi_growth7 = np.log(oi / oi.shift(168))
    known = carry_score.notna() & oi_growth7.notna()
    if rank_universe is not None:
        known &= rank_universe
    carry_rank = carry_score.where(known).rank(axis=1, pct=True)
    # Exact centering matters: when all funding scores tie, the interaction
    # must be zero rather than accidentally becoming a standalone OI factor.
    carry_rank = carry_rank.sub(carry_rank.mean(axis=1), axis=0)
    oi_rank = oi_growth7.where(known).rank(axis=1, pct=True)
    return {
        "carry_control": carry_score,
        "oi_deleveraging_1d": -oi_growth,
        "oi_deleveraging_7d": -oi_growth7,
        "carry_x_oi_growth": carry_rank * oi_rank,
        "accounts_crowding_contra": -np.log(aligned["count_long_short_ratio"]),
        "top_position_minus_accounts": np.log(aligned["sum_toptrader_long_short_ratio"]) -
            np.log(aligned["count_long_short_ratio"]),
        "oi_to_turnover_contra": -np.log(aligned["sum_open_interest_value"] /
            quote_volume.rolling(24, min_periods=24).sum().replace(0, np.nan)),
    }


def account_components(score, window_hours=720, min_hours=576):
    """Separate current minus-log account ratio from its own prior30d level.

    The caller supplies an exact hourly grid. Current observations never enter
    their own historical mean/std. A constant history has no usable z score.
    """
    if not 2 <= min_hours <= window_hours:
        raise ValueError("Invalid account-history window")
    if not score.index.equals(pd.date_range(score.index.min(), score.index.max(), freq="h")):
        raise ValueError("Account components require an exact hourly grid")
    history = score.shift(1).rolling(window_hours, min_periods=min_hours)
    slow = history.mean()
    deviation = score - slow
    scale = history.std().where(lambda frame: frame > 1e-12)
    return {"current_level": score, "prior30d_level": slow,
            "within_asset_deviation": deviation,
            "within_asset_zscore": deviation / scale}
