"""Find or integrity-check frozen Crymon experiments. Never extracts or runs ZIP contents."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

from crypto_alpha.research_archive import load_catalog, select, verify

DEFAULT = Path(__file__).resolve().parents[1] / "docs" / "research" / "2026-12-12"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "verify"))
    parser.add_argument("--snapshot", type=Path, default=DEFAULT, help="Directory with catalog and ZIPs")
    parser.add_argument("--task", help="Exact archived task ID")
    parser.add_argument("--query", help="Case-insensitive task or artifact path substring")
    args = parser.parse_args()
    try:
        rows, hashes = load_catalog(args.snapshot)
        selected = select(rows, args.task, args.query)
        if args.command == "verify":
            result = verify(args.snapshot, rows, hashes, selected)
        else:
            result = {"matched_artifacts": len(selected), "matched_tasks": len({x.task for x in selected}),
                      "artifacts": [asdict(x) for x in selected]}
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
