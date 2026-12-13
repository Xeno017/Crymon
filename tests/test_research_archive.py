from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from crypto_alpha.research_archive import HEADER, load_catalog, select, verify

CLI = Path(__file__).resolve().parents[1] / "src" / "research_registry.py"
BUNDLE = "crymon-research-01.zip"
ARTIFACTS = [("btc_rebound", "btc/protocol.md", b"locked"),
             ("hourly_risk", "risk/HAR.md", b"risk")]


def fixture(root, *, index=ARTIFACTS, members=ARTIFACTS):
    (root / "archives").mkdir()
    bundle = root / "archives" / BUNDLE
    with ZipFile(bundle, "w") as z:
        for _, name, data in members:
            z.writestr(name, data)
    (root / "archive-sha256.txt").write_text(f"{sha(bundle.read_bytes())}  archives/{BUNDLE}\n")
    with (root / "artifact-index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for task, name, data in index:
            writer.writerow((task, name, len(data), sha(data), BUNDLE))
    return bundle


def sha(contents):
    return hashlib.sha256(contents).hexdigest()


def test_task_search_and_selected_bundle_cli_verifies_every_member(tmp_path):
    fixture(tmp_path)
    list_cmd = [sys.executable, str(CLI), "list", "--snapshot", str(tmp_path), "--query", "PROTOCOL"]
    listing = json.loads(subprocess.check_output(list_cmd, text=True))
    assert listing["matched_tasks"] == listing["matched_artifacts"] == 1
    assert listing["artifacts"][0]["relative_path"] == "btc/protocol.md"
    cmd = [sys.executable, str(CLI), "verify", "--snapshot", str(tmp_path), "--task", "btc_rebound"]
    audit = json.loads(subprocess.check_output(cmd, text=True))
    assert audit["matched_artifacts"] == 1
    assert audit["verified_artifacts"] == 2
    assert audit["integrity_only_no_experiments_executed"] is True
    assert {p.name for p in tmp_path.iterdir()} == {"archive-sha256.txt", "artifact-index.csv", "archives"}


@pytest.mark.parametrize(("mutate", "error"), [
    ("content", "Member digest mismatch"),
    ("unexpected", "Missing, unindexed or duplicate"),
    ("missing", "Missing, unindexed or duplicate"),
    ("bundle", "Bundle digest mismatch"),
])
def test_receipt_failure_is_not_success(tmp_path, mutate, error):
    members = ARTIFACTS.copy()
    if mutate == "content":
        members[1] = ("hourly_risk", "risk/HAR.md", b"FAKE")
    elif mutate == "unexpected":
        members += [("hourly_risk", "unindexed", b"x")]
    elif mutate == "missing":
        members.pop()
    bundle = fixture(tmp_path, members=members)
    if mutate == "bundle":
        with bundle.open("ab") as f:
            f.write(b"bad")
    rows, hashes = load_catalog(tmp_path)
    with pytest.raises(ValueError, match=error):
        verify(tmp_path, rows, hashes, select(rows, "btc_rebound", None))


@pytest.mark.parametrize("index", [
    ARTIFACTS * 2,
    [("btc_rebound", "../escape.md", b"x")],
    [("btc_rebound", "/absolute.md", b"x")],
    [("btc_rebound", "btc//ambiguous.md", b"x")],
])
def test_index_fails_closed(tmp_path, index):
    fixture(tmp_path, index=index)
    with pytest.raises(ValueError, match="Invalid or duplicate artifact"):
        load_catalog(tmp_path)


def test_no_matching_artifacts_is_not_verified(tmp_path):
    fixture(tmp_path)
    rows, hashes = load_catalog(tmp_path)
    with pytest.raises(ValueError, match="No indexed artifacts matched"):
        verify(tmp_path, rows, hashes, select(rows, "unknown", None))
