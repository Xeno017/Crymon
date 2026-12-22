"""Append-only local experiment registry for UI-authored research records."""
from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dashboard.data_access import ROOT


def record_experiment(*, title: str, hypothesis: str, family: str, status: str,
                      dataset: str, metrics: str, conclusion: str) -> Path:
    title = title.strip()
    if not title or not hypothesis.strip() or not conclusion.strip():
        raise ValueError("Title, hypothesis and conclusion are required")
    dataset_path = (ROOT / dataset).resolve()
    if ROOT not in dataset_path.parents or not dataset_path.is_file():
        raise ValueError("Choose an existing project file as the dataset record")
    try:
        commit = subprocess.run(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT),
                                 "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True, timeout=3).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        commit = "unavailable"
    record = {
        "experiment_id": str(uuid.uuid4()), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "title": title, "hypothesis": hypothesis.strip(), "family": family,
        "status": status, "dataset": str(dataset_path.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "git_commit": commit, "parameters": {}, "metrics": metrics.strip(),
        "conclusion": conclusion.strip(),
        "warning": "UI-authored record. Independently verify protocol and results before confirmatory claims.",
    }
    folder = ROOT / "artifacts" / "experiments"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['created_at_utc'][:10]}_{record['experiment_id'][:8]}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def list_experiments() -> list[dict]:
    folder = ROOT / "artifacts" / "experiments"
    records = []
    if folder.exists():
        for path in sorted(folder.glob("*.json"), reverse=True):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                records.append({"title": path.name, "status": "invalid_record"})
    return records
