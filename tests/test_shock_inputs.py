from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from crypto_alpha.shock_inputs import prepare_inputs

CLI = Path(__file__).resolve().parents[1] / "src" / "factor_lab.py"


def candle(t, *, activity="2", px="100.0", close_delta=0):
    stamp = pd.Timestamp(t, tz="UTC")
    step = 1_000_000 if stamp.year >= 2025 else 1_000
    open_time = int(stamp.timestamp()) * step
    return [open_time, px, "105.0", "95.0", px, "1.5", open_time + 60 * step - 1 + close_delta,
            "150.0", activity, "1.0", "100.0", "0"]


def archive(tmp, period, rows):
    p = tmp / f"BTCUSDT-1m-{period}.zip"
    with ZipFile(p, "w") as z:
        z.writestr(p.stem + ".csv", "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    p.with_suffix(".zip.CHECKSUM").write_text(f"{digest}  {p.name}\n")
    return {"period": period, "file": p.name, "sha256": digest}


def manifest(tmp, files, start="2025-07-01", end="2025-07-02"):
    p = tmp / "manifest.json"
    p.write_text(json.dumps({"schema": "binance_spot_minutes_v1", "symbol": "BTCUSDT",
                             "start": start, "end_exclusive": end, "archives": files}))
    return p


def test_provenance_conflicts_zero_volume_partial_and_missing_do_not_fill(tmp_path):
    times = [f"2025-07-01T00:0{i}:00" for i in range(7)]
    m = archive(tmp_path, "2025-07", [
        candle(times[0]), candle(times[1]), candle(times[2], activity="0"),
        candle(times[4]), candle(times[5], close_delta=-1),
    ])
    d = archive(tmp_path, "2025-07-01", [
        candle(times[0], px="101.0"), candle(times[1]), candle(times[3]),
    ])
    p = manifest(tmp_path, [m,d])
    x, a = prepare_inputs(p)
    assert a["receipt_basis"] == "modeled" and a["usable_minutes"] == 3
    assert list(x.quality_reason.iloc[:7]) == [
        "cross_source_conflict", "verified_agreement", "invalid_archive_bar",
        "verified_daily_only", "verified_monthly_only", "invalid_archive_bar", "missing_minute",
    ]
    assert x.loc[[0,2,5,6],"close"].isna().all()
    assert x.loc[0,"monthly_archive"] and x.loc[0,"daily_archive"]
    assert x.loc[1,"available_at"] == x.loc[1,"timestamp"] + pd.Timedelta(minutes=1)


def test_pinned_sha_cannot_be_overridden_by_sidecar(tmp_path):
    a = archive(tmp_path, "2025-07", [candle("2025-07-01T00:00:00")])
    a["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        prepare_inputs(manifest(tmp_path,[a]))


def test_duplicate_calendar_rejected(tmp_path):
    row = candle("2025-07-01T00:00:00")
    a = archive(tmp_path,"2025-07", [row,row])
    with pytest.raises(ValueError, match="Duplicate, unsorted"):
        prepare_inputs(manifest(tmp_path,[a]))


def test_pre2025_uses_milliseconds_and_cli_will_not_replace_output(tmp_path):
    a = archive(tmp_path,"2023-03", [candle("2023-03-01T00:00:00")])
    p = manifest(tmp_path,[a],"2023-03-01","2023-03-02")
    out = tmp_path/"audited"
    cmd = [sys.executable,str(CLI),"shock-prepare","--manifest",str(p),"--output-dir",str(out)]
    r = subprocess.run(cmd,capture_output=True,text=True,check=True)
    audit = json.loads(r.stdout)
    assert audit["sources"][0]["timestamp_unit"] == "ms"
    assert audit["minutes_parquet_sha256"] == hashlib.sha256((out/"minutes.parquet").read_bytes()).hexdigest()
    assert subprocess.run(cmd,capture_output=True).returncode != 0


def test_manifest_cannot_read_a_path_outside_its_directory(tmp_path):
    d = tmp_path/"repo"
    d.mkdir()
    a = archive(tmp_path, "2025-07", [candle("2025-07-01T00:00:00")])
    a["file"] = "../"+a["file"]
    with pytest.raises(ValueError,match="beneath the manifest"):
        prepare_inputs(manifest(d,[a]))
