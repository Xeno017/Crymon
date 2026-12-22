"""Create and verify a small evidence bundle, excluding local raw data and credentials."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    "docs/DIVERSIFICATION.md", "docs/results/net_alpha/diversify/**/*.csv",
    "docs/results/net_alpha/diversify/**/*.csv.gz", "docs/results/net_alpha/diversify/**/*.json",
    "config/net_alpha*.json", "config/recovery*.json", "src/net_alpha*.py",
    "src/net_alpha_report.html", "src/recovery_*.py", "tests/test_net_alpha*.py",
    "tests/net_alpha_lab.cjs", "docs/NET_ALPHA_RESEARCH.md", "docs/NET_ALPHA_LAB.html",
    "docs/results/net_alpha/*.csv", "docs/results/net_alpha/*.csv.gz",
    "docs/results/net_alpha/*.json", "docs/results/recovery/legacy_symbols.csv",
]
MANIFEST = "docs/NET_ALPHA_SHA256.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    files = sorted({p.relative_to(ROOT).as_posix() for pat in PATTERNS for p in ROOT.glob(pat)})
    manifest = {name: sha((ROOT / name).read_bytes()) for name in files}
    (ROOT / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    dest = ROOT / "outputs/Crymon-Net-Alpha-20261221.zip"
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name in files + [MANIFEST]:
            out.write(ROOT / name, name)
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() or any(sha(archive.read(n)) != h for n, h in manifest.items()):
            raise ValueError("Evidence bundle failed verification")
    print(len(files), dest.stat().st_size, sha(dest.read_bytes()))


if __name__ == "__main__":
    main()
