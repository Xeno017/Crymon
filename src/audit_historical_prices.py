"""Content audit only; zero-volume stubs are not counted as trading evidence."""
from __future__ import annotations

import hashlib
import json
import zipfile

import pandas as pd

from crypto_alpha.bar_audit import audit_kline_frame
from research_derivatives import ROOT


def main():
    out = ROOT / "outputs"
    protocol = json.loads((out / "historical_prices_protocol.json").read_text())
    objects_path = out / "historical_universe_objects.csv.gz"
    if protocol["status"] != "completed" or hashlib.sha256(objects_path.read_bytes()).hexdigest() != protocol["objects_sha256"]:
        raise ValueError("Incomplete or changed historical source inventory")
    manifest = pd.read_csv(out / "historical_prices_downloads.csv")
    objects = pd.read_csv(objects_path)
    keys = ["symbol", "month"]
    if (len(manifest) != len(objects) or manifest.duplicated(keys).any() or
            set(zip(manifest.symbol, manifest.month)) != set(zip(objects.symbol, objects.month)) or
            not manifest.status.eq("verified").all() or not manifest.directory_size_matches.all()):
        raise ValueError("Incomplete historical archive manifest")
    fixed = set(json.loads((ROOT / "config/research.json").read_text())["symbols"])
    rows = []
    for row in manifest.sort_values(keys).itertuples(index=False):
        path = ROOT / f"data/historical_universe/klines/{row.symbol}-1h-{row.month}.zip"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row.sha256:
            raise ValueError(f"Historical source changed: {path.name}")
        try:
            with zipfile.ZipFile(path) as archive:
                names = [name for name in archive.namelist() if name.endswith(".csv")]
                if len(names) != 1:
                    raise ValueError("Expected exactly one historical CSV")
                frame = pd.read_csv(archive.open(names[0]))
            audit = audit_kline_frame(frame, row.month)
            result = {"symbol": row.symbol, "month": row.month, "sha256": digest,
                "in_fixed50": row.symbol in fixed, "status": "parsed", "error": "", **audit}
        except Exception as exc:
            result = {"symbol": row.symbol, "month": row.month, "sha256": digest,
                "in_fixed50": row.symbol in fixed, "status": "error", "error": str(exc)[:500]}
        rows.append(result)
        if len(rows) % 500 == 0:
            print(f"Audited content {len(rows)}/{len(manifest)}", flush=True)
    files = pd.DataFrame(rows)
    files.to_csv(out / "historical_prices_content.csv", index=False)
    good = files.loc[files.status == "parsed"].copy()
    per_symbol = good.groupby("symbol", as_index=False).agg(
        archive_months=("month", "size"), rows=("rows", "sum"),
        positive_quote_rows=("positive_quote_rows", "sum"), zero_quote_rows=("zero_quote_rows", "sum"),
        first_observed_bar=("first_bar", lambda s: s.dropna().min() if s.notna().any() else None),
        last_observed_bar=("last_bar", lambda s: s.dropna().max() if s.notna().any() else None),
        first_positive_quote_bar=("first_positive_quote_bar", lambda s: s.dropna().min() if s.notna().any() else None),
        last_positive_quote_bar=("last_positive_quote_bar", lambda s: s.dropna().max() if s.notna().any() else None))
    per_symbol["in_fixed50"] = per_symbol.symbol.isin(fixed)
    per_symbol.to_csv(out / "historical_prices_symbols.csv", index=False)
    good["has_positive_quote"] = good.positive_quote_rows > 0
    good["is_zero_quote_archive"] = good.rows.gt(0) & good.positive_quote_rows.eq(0)
    monthly = good.groupby("month", as_index=False).agg(archive_instruments=("symbol", "nunique"),
        positive_quote_instruments=("has_positive_quote", "sum"),
        zero_quote_archives=("is_zero_quote_archive", "sum"), rows=("rows", "sum"))
    monthly.to_csv(out / "historical_prices_months.csv", index=False)
    result = {"status": "completed" if files.status.eq("parsed").all() else "incomplete",
        "type": "source-content audit only; no returns, listing dates or executable exits inferred",
        "objects_sha256": protocol["objects_sha256"], "archives": len(files),
        "content_errors": int(files.status.eq("error").sum()),
        "source_rows": int(good.rows.sum()), "zero_quote_rows": int(good.zero_quote_rows.sum()),
        "positive_quote_instruments": int(per_symbol.positive_quote_rows.gt(0).sum()),
        "all_zero_quote_archives": int(good.is_zero_quote_archive.sum()),
        "limitations": "positive archived volume is not live tradability proof; no historical listing/exit announcements verified; rebrands remain separate; no funding or marks added;384 inventory is not384 tested factors"}
    (out / "historical_prices_content_protocol.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if result["content_errors"]:
        raise RuntimeError("Historical source-content errors require investigation")


if __name__ == "__main__":
    main()
