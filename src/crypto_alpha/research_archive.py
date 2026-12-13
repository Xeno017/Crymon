"""Search and verify immutable public Crymon experiment archives without extracting them."""
from __future__ import annotations

import csv
import hashlib
import re
import stat
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

HEADER = ["task", "relative_path", "bytes", "sha256", "public_archive"]
HEX = re.compile(r"[0-9a-f]{64}")
ARCHIVE = re.compile(r"crymon-research-[0-9]+\.zip")
MAX_MEMBER = 16 * 1024**2
MAX_BUNDLE = 128 * 1024**2


@dataclass(frozen=True)
class Artifact:
    task: str
    relative_path: str
    bytes: int
    sha256: str
    public_archive: str


def _safe_path(name: str) -> bool:
    return (
        bool(name)
        and not any(ch in name for ch in "\\:\x00")
        and all(part not in {"", ".", ".."} for part in name.split("/"))
    )


def load_catalog(root: Path) -> tuple[list[Artifact], dict[str, str]]:
    receipts = {}
    with (root / "archive-sha256.txt").open(encoding="utf-8") as stream:
        for line in stream:
            m = re.fullmatch(r"([0-9a-f]{64})  archives/([^\r\n]+)\r?\n?", line)
            if not m or not ARCHIVE.fullmatch(m[2]) or m[2] in receipts:
                raise ValueError("Invalid or duplicate bundle checksum entry")
            receipts[m[2]] = m[1]
    rows, paths = [], set()
    with (root / "artifact-index.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEADER:
            raise ValueError("Unknown artifact index schema")
        for r in reader:
            name, size, bundle = r["relative_path"], r["bytes"], r["public_archive"]
            if (None in r or None in r.values() or not r["task"].strip()
                    or not _safe_path(name) or name in paths
                    or not re.fullmatch(r"[0-9]{1,9}", size) or int(size) > MAX_MEMBER
                    or not HEX.fullmatch(r["sha256"]) or bundle not in receipts):
                raise ValueError(f"Invalid or duplicate artifact index row {reader.line_num}")
            paths.add(name)
            rows.append(Artifact(r["task"], name, int(size), r["sha256"], bundle))
    if not rows or {x.public_archive for x in rows} != receipts.keys():
        raise ValueError("Archive receipt set and artifact index do not agree")
    return sorted(rows, key=lambda x: (x.task, x.relative_path)), receipts


def select(rows: list[Artifact], task: str | None, query: str | None) -> list[Artifact]:
    q = (query or "").casefold()
    return [
        x for x in rows if (task is None or x.task == task)
        and (q in x.task.casefold() or q in x.relative_path.casefold())
    ]


def _digest(stream, max_bytes: int) -> tuple[int, str]:
    digest, count = hashlib.sha256(), 0
    for block in iter(lambda: stream.read(1 << 20), b""):
        count += len(block)
        if count > max_bytes:
            raise ValueError("Archive data exceeded the allowed byte budget")
        digest.update(block)
    return count, digest.hexdigest()


def verify(root: Path, rows: list[Artifact], receipts: dict[str, str], selected: list[Artifact]) -> dict:
    """Fully verify each selected bundle including indexed members outside the selection."""
    if not selected:
        raise ValueError("No indexed artifacts matched the selection")
    groups: dict[str, dict[str, Artifact]] = defaultdict(dict)
    bundles = {x.public_archive for x in selected}
    for x in rows:
        if x.public_archive in bundles:
            groups[x.public_archive][x.relative_path] = x
    verified = []
    for bundle, expected in sorted(groups.items()):
        if sum(row.bytes for row in expected.values()) > MAX_BUNDLE:
            raise ValueError(f"Expanded bundle size above byte budget: {bundle}")
        with (root / "archives" / bundle).open("rb") as raw:
            if _digest(raw, MAX_BUNDLE)[1] != receipts[bundle]:
                raise ValueError(f"Bundle digest mismatch: {bundle}")
            raw.seek(0)
            with ZipFile(raw) as z:
                members = z.infolist()
                if len(members) != len(expected) or {m.filename for m in members} != expected.keys():
                    raise ValueError(f"Missing, unindexed or duplicate archive member: {bundle}")
                for member in members:
                    row = expected[member.filename]
                    if (member.is_dir() or stat.S_IFMT(member.external_attr >> 16) not in {0, stat.S_IFREG}
                            or member.file_size != row.bytes):
                        raise ValueError(f"Member type or length mismatch: {row.relative_path}")
                    with z.open(member) as handle:
                        if _digest(handle, row.bytes) != (row.bytes, row.sha256):
                            raise ValueError(f"Member digest mismatch: {row.relative_path}")
        verified.append({"archive": bundle, "artifacts": len(expected)})
    return {
        "matched_artifacts": len(selected),
        "verified_artifacts": sum(x["artifacts"] for x in verified),
        "verified_archives": verified,
        "integrity_only_no_experiments_executed": True,
    }
