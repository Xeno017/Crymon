"""Audited inputs and coverage partition for the local Crymon Workbench."""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from io import BytesIO

import pandas as pd

from crypto_alpha.dashboard_audit import MAX_AUDIT_BYTES, validate_audit
from crypto_alpha.event_ml import MODELS, evaluate
from crypto_alpha.event_ml_fixture import synthetic_minutes
from crypto_alpha.long_rebound import _long_rebound_prepared
from crypto_alpha.ml_run_provenance import capture_environment
from crypto_alpha.single_coin_shock import _prepare, _Prepared


def _load(payload: bytes | None, audited: bool = False) -> pd.DataFrame:
    if payload is None:
        return synthetic_minutes()
    if len(payload) > 64 * 1024**2:
        raise ValueError("工作台每次最多读取 64 MiB 的单币 Parquet")
    import pyarrow.parquet as pq

    ref = pq.ParquetFile(BytesIO(payload))
    # Bound both materialized rows and total advertised expanded column bytes.
    if ref.metadata.num_rows > 527_040:
        raise ValueError("一分钟数据最多 366 天")
    size = sum(ref.metadata.row_group(i).total_byte_size for i in range(ref.metadata.num_row_groups))
    if size > 256 * 1024**2:
        raise ValueError("展开的数据过大")
    columns = ["symbol", "timestamp", "available_at", "usable", "open", "high", "low",
               "close", "volume", "quote_volume", "trade_count"]
    if audited:
        columns.append("quality_reason")
    return ref.read(columns=columns).to_pandas()


def run_workbench(payload: bytes | None, audit: bytes | None, end: str) -> tuple[dict, dict]:
    ledger, result, _ = run_workbench_session(payload, audit, end)
    return ledger, result


@dataclass(frozen=True)
class WorkbenchReplay:
    ledger: dict
    prepared: _Prepared
    source: dict


def run_workbench_session(payload: bytes | None, audit: bytes | None, end: str) -> tuple[dict, dict, _Prepared]:
    """One-call replay and training for existing callers."""
    replay = prepare_workbench(payload, audit, end)
    return replay.ledger, train_workbench(replay), replay.prepared


def prepare_workbench(payload: bytes | None, audit: bytes | None, end: str) -> WorkbenchReplay:
    """Validate input and produce an auditable event ledger without fitting a model."""
    if audit is not None and payload is None:
        raise ValueError("审计 JSON 需要对应的分钟 Parquet")
    if audit is not None and len(audit) > MAX_AUDIT_BYTES:
        raise ValueError("Minute audit sidecar is too large")
    minute = _load(payload, audited=audit is not None)
    cutoff = end or pd.to_datetime(minute.available_at, utc=True).max()
    digest = hashlib.sha256(payload).hexdigest() if payload is not None else None
    proof = validate_audit(audit, minute, digest, pd.Timestamp(cutoff).isoformat()) if audit is not None else None
    prepared = _prepare(minute, cutoff)
    ledger = _long_rebound_prepared(prepared)
    if proof is not None and (proof["visible_minutes"] != ledger["minute_rows_as_of"]
                              or proof["visible_minutes"] - proof["usable_minutes"] != ledger["unusable_minute_rows"]):
        raise ValueError("Minute audit flags do not match replay eligibility")
    source = {
        "kind": "synthetic" if payload is None else "user_supplied_parquet",
        "sha256": digest, "archive_bundle_consistent": proof is not None,
        "receipt_basis": "modeled" if proof is not None else "synthetic" if payload is None else "unknown",
        "receipt_provenance_verified": False,
        "minute_rows_as_of": ledger["minute_rows_as_of"],
        "unusable_minutes_as_of": ledger["unusable_minute_rows"],
        "audit": proof,
    }
    if payload is None:
        source["fixture_id"] = "crymon_synthetic_minutes_v1"
    return WorkbenchReplay(ledger=ledger, prepared=prepared, source=source)


def train_workbench(replay: WorkbenchReplay) -> dict:
    result = evaluate(replay.ledger)
    result["source"] = replay.source
    result["environment"] = capture_environment()
    result["coverage"] = coverage_counts(result["predictions"])
    return result


def coverage_counts(rows: list[dict]) -> dict:
    """Partition formed decisions without converting an unknown label to negative."""
    by_state = Counter((r["label"] is not None, all(m in r["p"] for m in MODELS)) for r in rows)
    return {
        "scored": by_state[(True, True)],
        "predicted_without_label": by_state[(False, True)],
        "labeled_without_prediction": by_state[(True, False)],
        "neither": by_state[(False, False)],
        "by_event_status": dict(sorted(Counter(r["status"] for r in rows).items())),
    }
