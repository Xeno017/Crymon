"""Recheck an immutable-in-intent prospective record against saved raw responses."""
from __future__ import annotations

import argparse
import hashlib
import json

from research_derivatives import ROOT


def verify(record_path):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    protocol = ROOT / "config/protocol_versions" / f"{record['protocol_sha256']}.json"
    if hashlib.sha256(protocol.read_bytes()).hexdigest() != record["protocol_sha256"]:
        raise ValueError("Prospective protocol version changed since capture")
    evidence = ROOT / "data/prospective" / record_path.stem
    observed = set()
    for receipt in record["receipts"]:
        name = receipt["evidence_file"]
        if name != name.split("/")[-1] or name in observed:
            raise ValueError("Invalid or duplicated raw evidence filename")
        observed.add(name)
        payload = (evidence / name).read_bytes()
        if len(payload) != receipt["bytes"] or hashlib.sha256(payload).hexdigest() != receipt["sha256"]:
            raise ValueError(f"Raw response digest mismatch: {name}")
    return {"record": str(record_path), "checked_responses": len(observed),
            "status": record["snapshot"]["status"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("record", help="Path to one outputs/prospective/*.json capture")
    args = parser.parse_args()
    from pathlib import Path
    path = Path(args.record).resolve()
    if path.parent != (ROOT / "outputs/prospective").resolve():
        raise ValueError("Record must be in outputs/prospective")
    print(json.dumps(verify(path)), flush=True)


if __name__ == "__main__":
    main()
