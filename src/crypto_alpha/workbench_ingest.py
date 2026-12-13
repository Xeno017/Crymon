"""Bounded local browser upload bridge to the audited Binance archive preparer."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from crypto_alpha.shock_inputs import LIMIT, write_inputs

FILENAME = re.compile(r"([A-Z0-9]{4,20})-1m-(\d{4}-\d{2}(?:-\d{2})?)\.zip")
MAX_FILES = 32
MAX_COMPRESSED = 48 * 1024**2
MAX_EXPANDED = 96 * 1024**2


@dataclass(frozen=True)
class PreparedArchiveBundle:
    parquet: bytes
    audit_json: bytes
    diagnostics: dict


def prepare_archive_uploads(uploads: list[tuple[str, bytes]], start: str, end: str) -> PreparedArchiveBundle:
    if not 2 <= len(uploads) <= MAX_FILES:
        raise ValueError("请选择 1 到 16 对 ZIP 和 .CHECKSUM 文件")
    if sum(len(payload) for _, payload in uploads) > MAX_COMPRESSED:
        raise ValueError("上传总量超过 48 MiB")
    files = dict(uploads)
    if len(files) != len(uploads):
        raise ValueError("上传文件不能重名")
    names = sorted(name for name in files if FILENAME.fullmatch(name))
    if not names or set(files) != {*names, *(n + ".CHECKSUM" for n in names)}:
        raise ValueError("每个官方标准命名的 ZIP 必须有同名 .CHECKSUM")
    info, expanded, symbols = [], 0, set()
    for name in names:
        m = FILENAME.fullmatch(name)
        symbol, period = m.groups()
        symbols.add(symbol)
        checksum = files[name+".CHECKSUM"]
        compressed = files[name]
        if len(checksum) > 1024 or len(compressed) > LIMIT:
            raise ValueError("单个档案或校验文件超过限制")
        digest = hashlib.sha256(compressed).hexdigest()
        try:
            if checksum.decode("ascii").split() != [digest, name]:
                raise ValueError("ZIP 与 .CHECKSUM 不一致")
            with ZipFile(BytesIO(compressed)) as z:
                expected = name.removesuffix(".zip") + ".csv"
                if z.namelist() != [expected] or z.getinfo(expected).file_size > LIMIT:
                    raise ValueError("ZIP 文件成员或大小无效")
                expanded += z.getinfo(expected).file_size
        except (BadZipFile, UnicodeDecodeError) as exc:
            raise ValueError("无效的 ZIP 或校验文件") from exc
        info.append({"period": period, "file": name, "sha256": digest})
    if len(symbols) != 1 or expanded > MAX_EXPANDED:
        raise ValueError("只支持单币；解压后的总大小不能超过 96 MiB")
    with TemporaryDirectory(prefix="crymon-audited-input-") as folder:
        root = Path(folder)
        for name, payload in files.items():
            (root / name).write_bytes(payload)  # Names validated above, not arbitrary paths.
        manifest = root / "sources.json"
        manifest.write_text(json.dumps({"schema": "binance_spot_minutes_v1", "symbol": symbols.pop(),
                                        "start": start, "end_exclusive": end, "archives": info}), encoding="utf-8")
        out = root / "audited"
        try:
            diag = write_inputs(manifest, out)
        except BadZipFile as exc:
            raise ValueError("ZIP CRC 或内容验证失败") from exc
        return PreparedArchiveBundle((out / "minutes.parquet").read_bytes(), (out / "audit.json").read_bytes(), diag)
