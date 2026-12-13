import hashlib
import json

import pytest
from test_shock_inputs import archive, candle

from crypto_alpha.workbench_ingest import prepare_archive_uploads
from crypto_alpha.workbench_input import prepare_workbench

START, END = "2025-07-01", "2025-07-02"


def test_archive_bridge_produces_audited_workbench_pair_without_training(tmp_path):
    for period, price in (("2025-07", "100"), ("2025-07-01", "101")):
        archive(tmp_path, period, [candle("2025-07-01T00:00:00", px=price)])
    package = prepare_archive_uploads([(p.name,p.read_bytes()) for p in tmp_path.iterdir()], START, END)
    diag = json.loads(package.audit_json)
    assert diag["minutes_parquet_sha256"] == hashlib.sha256(package.parquet).hexdigest()
    assert diag["quality_counts"] == {"cross_source_conflict": 1, "missing_minute": 1439}
    replay = prepare_workbench(package.parquet, package.audit_json, "2025-07-01T00:01:00Z")
    assert replay.source["archive_bundle_consistent"] and not replay.source["receipt_provenance_verified"]


@pytest.mark.parametrize("edit", ["no_checksum", "mismatch", "escape", "duplicate", "mixed"])
def test_mismatched_unpaired_or_unsafe_upload_blocked(tmp_path, edit):
    archive(tmp_path, "2025-07", [candle("2025-07-01T00:00:00")])
    data = [(p.name,p.read_bytes()) for p in sorted(tmp_path.iterdir())]
    if edit == "no_checksum":
        data.pop()
    elif edit == "mismatch":
        data[1] = (data[1][0], b"test")
    elif edit == "escape":
        data = [("../"+name, payload) for name,payload in data]
    elif edit == "duplicate":
        data += data
    else:
        a, b = data
        name = a[0].replace("BTC","ETH")
        data += [(name, a[1]), (name+".CHECKSUM", b[1].replace(b"BTC", b"ETH"))]
    with pytest.raises(ValueError):
        prepare_archive_uploads(data, START, END)
