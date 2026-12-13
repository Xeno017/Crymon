"""Validate the minute-audit sidecar and disclose only as-of coverage."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype

GOOD = frozenset({"verified_agreement", "verified_daily_only", "verified_monthly_only"})
BAD = frozenset({"cross_source_conflict", "missing_minute", "invalid_archive_bar"})
MINUTE = pd.Timedelta(minutes=1)
MAX_AUDIT_BYTES = 256 * 1024


def _utc(value) -> pd.Timestamp:
    if not isinstance(value, str):
        raise ValueError("Minute audit needs explicit timezone timestamps")
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tz is None:
        raise ValueError("Minute audit needs explicit timezone timestamps")
    return ts.tz_convert("UTC")


def dashboard_audit(path: Path, minutes: pd.DataFrame, digest: str, as_of: str) -> dict:
    """Check bundle consistency, not upstream authenticity or real-time receipts."""
    with path.open("rb") as stream:
        return validate_audit(stream.read(MAX_AUDIT_BYTES + 1), minutes, digest, as_of)


def validate_audit(contents: bytes, minutes: pd.DataFrame, digest: str, as_of: str) -> dict:
    """Accept an uploaded artifact in memory using the same checks as the file CLI."""
    if len(contents) > MAX_AUDIT_BYTES:
        raise ValueError("Minute audit sidecar is too large")
    audit = json.loads(contents)
    if not isinstance(audit, dict) or audit.get("schema") != "audited_spot_minute_diagnostics_v1":
        raise ValueError("Unsupported minute audit schema")
    if audit.get("receipt_basis") != "modeled" or audit.get("minutes_parquet_sha256") != digest:
        raise ValueError("Minute audit does not match this Parquet or receipt basis")
    manifest = audit.get("manifest_sha256")
    if not isinstance(manifest, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest):
        raise ValueError("Minute audit manifest fingerprint is invalid")
    cols = {"symbol", "timestamp", "available_at", "quality_reason", "usable"}
    if not cols <= set(minutes) or not is_bool_dtype(minutes.usable) or minutes.usable.isna().any():
        raise ValueError("Audited minute columns or validity flags are invalid")
    symbol = audit.get("symbol")
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9]{4,20}", symbol):
        raise ValueError("Minute audit symbol is invalid")
    if minutes.symbol.isna().any() or not minutes.symbol.eq(symbol).all():
        raise ValueError("Minute audit symbol differs from the Parquet")
    start, end = _utc(audit.get("start_utc")), _utc(audit.get("end_exclusive_utc"))
    if start != start.normalize() or end != end.normalize() or not 1 <= (end - start).days <= 366:
        raise ValueError("Minute audit clock has an invalid date range")
    clock = pd.date_range(start, end, freq="min", inclusive="left")
    if not isinstance(minutes.timestamp.dtype, pd.DatetimeTZDtype) or not isinstance(
        minutes.available_at.dtype, pd.DatetimeTZDtype
    ):
        raise ValueError("Audited Parquet timestamps must be explicitly timezone-aware")
    if not pd.DatetimeIndex(minutes.timestamp).tz_convert("UTC").as_unit("ns").equals(clock.as_unit("ns")):
        raise ValueError("Minute audit does not match the complete calendar clock")
    availability = pd.DatetimeIndex(minutes.available_at).tz_convert("UTC")
    if not availability.as_unit("ns").equals((clock + MINUTE).as_unit("ns")):
        raise ValueError("Archive receipts must be modeled at minute close")
    reasons = minutes.quality_reason
    if not reasons.isin(GOOD | BAD).all() or not minutes.usable.eq(reasons.isin(GOOD)).all():
        raise ValueError("Minute audit reasons disagree with validity flags")
    counts = audit.get("quality_counts")
    expect, usable = audit.get("expected_minutes"), audit.get("usable_minutes")
    if (type(expect) is not int or type(usable) is not int
            or expect != len(minutes) or usable != int(minutes.usable.sum())
            or not isinstance(counts, dict) or any(type(n) is not int for n in counts.values())
            or counts != reasons.value_counts().to_dict()):
        raise ValueError("Minute audit totals differ from the Parquet")

    cutoff = _utc(as_of)
    known = int(availability.searchsorted(cutoff, side="right"))
    visible = reasons.iloc[:known]
    return {
        "audit_sha256": hashlib.sha256(contents).hexdigest(),
        "manifest_sha256": manifest,
        "known_start_utc": start.isoformat() if known else None,
        "known_end_exclusive_utc": availability[known - 1].isoformat() if known else None,
        "visible_minutes": known,
        "usable_minutes": int(minutes.usable.iloc[:known].sum()),
        "quality_counts": visible.value_counts().sort_index().to_dict(),
    }
