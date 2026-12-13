"""Prepare audited, offline Binance Spot minute inputs for single-coin Factor Lab."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

MINUTE = pd.Timedelta(minutes=1)
BINANCE = "https://data.binance.vision/data/spot"
FIELDS = ["open", "high", "low", "close", "volume", "quote_volume", "trade_count"]
POSITIONS = [1, 2, 3, 4, 5, 7, 8]
LIMIT = 32 * 1024**2


def _digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def _clock(text: str) -> pd.Timestamp:
    if not isinstance(text, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError("Use a YYYY-MM-DD UTC calendar date")
    return pd.Timestamp(text, tz="UTC")


def _period(p: str) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    if not isinstance(p, str):
        raise ValueError("Invalid archive period")
    if re.fullmatch(r"\d{4}-\d{2}", p):
        start = _clock(p + "-01")
        return "monthly", start, start + pd.offsets.MonthBegin(1)
    start = _clock(p)
    return "daily", start, start + pd.Timedelta(days=1)


def _within(folder: Path, file: str) -> Path:
    p = Path(file)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("Archive path must stay beneath the manifest folder")
    p = (folder / p).resolve()
    if not p.is_relative_to(folder):
        raise ValueError("Archive path must stay beneath the manifest folder")
    return p


def _archive(folder: Path, symbol: str, entry: dict) -> tuple[str, pd.DataFrame, dict]:
    if not isinstance(entry, dict) or set(entry) != {"period", "file", "sha256"}:
        raise ValueError("Archive entries require exactly period, file and sha256")
    period = entry["period"]
    kind, start, end = _period(period)
    name = f"{symbol}-1m-{period}.zip"
    path = _within(folder, entry["file"])
    if path.name != name or path.stat().st_size > LIMIT:
        raise ValueError(f"Wrong filename or compressed archive too large: {name}")
    checksum_file = _within(folder, entry["file"] + ".CHECKSUM")
    if checksum_file.stat().st_size > 1024:
        raise ValueError(f"Unexpected checksum length: {name}")
    declared = checksum_file.read_text(encoding="ascii").split()
    digest = _digest(path)
    if declared != [digest, name] or entry["sha256"] != digest:
        raise ValueError(f"Archive checksum does not match its receipt and pinned manifest: {name}")
    with ZipFile(path) as z:
        expected = name.removesuffix(".zip") + ".csv"
        if z.namelist() != [expected] or z.getinfo(expected).file_size > LIMIT:
            raise ValueError(f"Unexpected archive member or expanded size: {name}")
        if z.testzip() is not None:
            raise ValueError(f"ZIP CRC does not verify: {name}")
        with z.open(expected) as f:
            x = pd.read_csv(f, header=None, dtype=str, keep_default_na=False)
    if len(x.columns) != 12 or not x[0].str.fullmatch(r"\d{1,16}").all():
        raise ValueError(f"Invalid K-line file schema: {name}")
    step = 1_000_000 if start.year >= 2025 else 1_000
    unit = "us" if step == 1_000_000 else "ms"
    opened = x[0].astype("int64")
    idx = pd.DatetimeIndex(pd.to_datetime(opened, utc=True, unit=unit))
    if (idx.has_duplicates or not idx.is_monotonic_increasing
            or not (idx == idx.floor("min")).all()
            or not ((idx >= start) & (idx < end)).all()):
        raise ValueError(f"Duplicate, unsorted, off-grid or out-of-period minute: {name}")
    valid_closes = x[6].eq((opened + 60 * step - 1).astype(str))
    stamp = x.iloc[:, :11].agg("|".join, axis=1)
    m = x[POSITIONS].apply(pd.to_numeric, errors="coerce")
    m.columns = FIELDS
    clean = (
        np.isfinite(m).all(axis=1) & m.gt(0).all(axis=1)
        & m.trade_count.eq(m.trade_count.round())
        & m.high.ge(m[["open", "close", "low"]].max(axis=1))
        & m.low.le(m[["open", "close"]].min(axis=1))
    )
    m["valid"] = valid_closes & clean
    m["signature"] = stamp
    m["file"] = name
    m.index = idx
    meta = {"file": name, "period": period, "sha256": digest, "timestamp_unit": unit,
            "url": f"{BINANCE}/{kind}/klines/{symbol}/1m/{name}",
            "source_rows": len(m), "unusable_source_rows": int((~m.valid).sum())}
    return kind, m, meta


def prepare_inputs(manifest_path: Path) -> tuple[pd.DataFrame, dict]:
    """Verify an archive manifest and retain explicit missing/conflicting-minute flags."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(raw, dict) or raw.get("schema") != "binance_spot_minutes_v1"
            or set(raw) != {"schema", "symbol", "start", "end_exclusive", "archives"}):
        raise ValueError("Expected a binance_spot_minutes_v1 manifest")
    symbol = raw["symbol"]
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9]{4,20}", symbol):
        raise ValueError("Invalid Binance symbol")
    first, end = _clock(raw["start"]), _clock(raw["end_exclusive"])
    if not pd.Timedelta(days=1) <= end - first <= pd.Timedelta(days=366):
        raise ValueError("Choose one to 366 days of UTC minutes")
    archives = raw["archives"]
    if not isinstance(archives, list) or not 1 <= len(archives) <= 64:
        raise ValueError("One to 64 explicit archives are required")
    seen = set()
    source = {"monthly": [], "daily": []}
    receipts = []
    for entry in archives:
        if not isinstance(entry, dict):
            raise ValueError("Expected an archive object")
        kind, start, stop = _period(entry.get("period"))
        if start >= end or stop <= first or (kind, start) in seen:
            raise ValueError("Duplicate archive period or archive outside the requested window")
        seen.add((kind, start))
        kind, table, receipt = _archive(manifest_path.resolve().parent, symbol, entry)
        source[kind].append(table)
        receipts.append(receipt)
    grid = pd.date_range(first, end, freq="min", inclusive="left")
    columns = [*FIELDS, "valid", "signature", "file"]
    m, d = [
        (pd.concat(source[k], verify_integrity=True) if source[k] else pd.DataFrame(columns=columns))
        .reindex(grid) for k in ("monthly", "daily")
    ]
    month_present, day_present = m.file.notna(), d.file.notna()
    conflict = month_present & day_present & m.signature.ne(d.signature)
    quality = m.valid.where(month_present, d.valid).eq(True) & ~conflict
    reason = np.select(
        [conflict, ~month_present & ~day_present, ~quality, month_present & day_present, day_present],
        ["cross_source_conflict", "missing_minute", "invalid_archive_bar", "verified_agreement",
         "verified_daily_only"], default="verified_monthly_only",
    )
    result = m[FIELDS].where(month_present, d[FIELDS], axis=0).where(quality, axis=0)
    result.insert(0, "symbol", symbol)
    result.insert(1, "timestamp", grid)
    result.insert(2, "available_at", grid + MINUTE)
    result.insert(3, "usable", quality)
    result["quality_reason"] = reason
    result["monthly_archive"] = m.file
    result["daily_archive"] = d.file
    quality_counts = result.quality_reason.value_counts().sort_index().to_dict()
    report = {
        "schema": "audited_spot_minute_diagnostics_v1", "manifest_sha256": _digest(manifest_path),
        "symbol": symbol, "start_utc": first.isoformat(), "end_exclusive_utc": end.isoformat(),
        "expected_minutes": len(grid), "usable_minutes": int(quality.sum()),
        "quality_counts": quality_counts, "receipt_basis": "modeled",
        "modeled_available_at": "minute close; not an observed historical receipt",
        "sources": sorted(receipts, key=lambda x: x["period"]),
    }
    return result.reset_index(drop=True), report


def write_inputs(manifest: Path, output_dir: Path) -> dict:
    """Write a new evidence bundle; never replace an existing directory."""
    minutes, audit = prepare_inputs(manifest)
    output_dir.mkdir()
    data = output_dir / "minutes.parquet"
    minutes.to_parquet(data, index=False)
    audit["minutes_parquet_sha256"] = _digest(data)
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
