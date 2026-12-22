"""Bundle only the study, frozen diagnostics and the helpers needed for a raw rebuild."""
import json
import zipfile
from pathlib import Path

from recovery_events import ROOT, digest

EXTRAS = [
    "pyproject.toml", "docs/RECOVERY_RESEARCH.md", "docs/RECOVERY_SHA256.json",
    "tests/recovery_lab.cjs", "src/inventory_historical_universe.py", "src/download_historical_universe.py",
    "src/audit_historical_prices.py", "src/download_derivatives.py", "src/research_derivatives.py",
    "src/analyze_factors.py", "src/search_factors.py", "src/search_orderflow.py",
]
EXTRAS += ["src/crypto_alpha/"+s+".py" for s in
           ["__init__", "archive_inventory", "bar_audit", "derivatives", "factors", "portfolio", "research"]]
OUTPUT = ROOT / "outputs/Crymon-Recovery-20261220.zip"
INTRO = """# Crymon · Common shocks and downside risk

The standalone research package includes the event study, frozen models and compact evidence.
Open [the offline explorer](docs/RECOVERY_LAB.html) locally and read the
[research report with replication instructions](docs/RECOVERY_RESEARCH.md).

Run `python src/recovery_verify.py` from this directory with dependencies from
`pyproject.toml`. Raw historical archives and the full Crymon Streamlit application
are separate. No exchange account or trading credentials are used.
"""


def main():
    manifest = json.loads((ROOT / "docs/RECOVERY_SHA256.json").read_text())
    files = sorted(set(EXTRAS) | set(manifest))
    for name in files:
        path = (ROOT / name).resolve()
        if (not path.is_relative_to(ROOT) or Path(name).is_absolute()
                or not name.startswith(("src/", "config/", "docs/", "tests/", "dashboard/", "pyproject.toml"))):
            raise ValueError(name)
        if name in manifest and digest(path) != manifest[name]:
            raise ValueError("Input was changed: "+name)
    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.md", INTRO)
        archive.writestr("outputs/", b"")
        for name in files:
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(OUTPUT) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt ZIP")
    print(OUTPUT.name, OUTPUT.stat().st_size, digest(OUTPUT))


if __name__ == "__main__":
    main()
