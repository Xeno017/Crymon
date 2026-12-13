"""Small, non-secret reproducibility record for local training; not attestation."""
from __future__ import annotations

import hashlib
import platform
import re
from importlib import metadata
from pathlib import Path

SCHEMA = "crymon_workbench_environment_v1"
DISTRIBUTIONS = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "xgboost", "xgboost-cpu")
SOURCES = ("dashboard_audit", "event_ml", "event_ml_fixture", "fold_performance",
           "long_rebound", "reliability", "single_coin_shock", "workbench_input")
_FIELDS = ("python", "implementation", "system", "machine", "lock_sha256")
_HASH = re.compile(r"[a-f0-9]{64}")
_SHORT = re.compile(r"[a-zA-Z0-9._+\-]{1,100}")


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def capture_environment() -> dict:
    here = Path(__file__).resolve().parent
    return {
        "schema": SCHEMA, "python": platform.python_version(),
        "implementation": platform.python_implementation(), "system": platform.system(),
        "machine": platform.machine(), "lock_sha256": _sha(here.parent.parent / "uv.lock"),
        "distributions": {p: _version(p) for p in DISTRIBUTIONS},
        "sources": {name: _sha(here / (name + ".py")) for name in SOURCES},
    }


def _valid(value: object, pattern: re.Pattern) -> bool:
    return isinstance(value, str) and bool(pattern.fullmatch(value))


def _flatten(record: object) -> dict | None:
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return None
    fields = {k: record[k] for k in _FIELDS if k in record}
    if (set(fields) != set(_FIELDS) or any(not _valid(fields[k], _SHORT) for k in _FIELDS[:-1])
            or fields["lock_sha256"] is not None and not _valid(fields["lock_sha256"], _HASH)):
        return None
    for group, names, pattern in [("distributions", DISTRIBUTIONS, _SHORT), ("sources", SOURCES, _HASH)]:
        values = record.get(group)
        if not isinstance(values, dict) or set(values) != set(names):
            return None
        for key, val in values.items():
            if val is not None and not _valid(val, pattern):
                return None
            fields[f"{group}.{key}"] = val
    return fields


def compare_environments(current: object, prior: object) -> dict:
    a, b = _flatten(current), _flatten(prior)
    if a is None or b is None:
        return {"status": "unavailable", "differences": [], "unknown_fields": []}
    distribution_common = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn")
    def unknown(v: dict) -> set[str]:
        keys = {"lock_sha256", *(f"sources.{s}" for s in SOURCES),
                *(f"distributions.{d}" for d in distribution_common)}
        unknowns = {k for k in keys if v[k] is None}
        if not v["distributions.xgboost"] and not v["distributions.xgboost-cpu"]:
            unknowns.add("xgboost_backend_distribution")
        return unknowns

    unknowns = sorted(unknown(a) | unknown(b))
    diff = sorted(k for k in a if a[k] != b[k])
    return {"status": "different" if diff else "partial_match" if unknowns else "reported_match",
            "differences": diff, "unknown_fields": unknowns}
