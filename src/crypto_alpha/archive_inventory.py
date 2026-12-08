"""Strict parsing of retrospective archive-directory metadata, not listings."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def parse_listing(payload, expected_prefix):
    root = ET.fromstring(payload)
    if root.tag != f"{{{NS['s']}}}ListBucketResult" or root.findtext("s:Prefix", namespaces=NS) != expected_prefix:
        raise ValueError("Unexpected archive-directory response or prefix")
    truncated = root.findtext("s:IsTruncated", namespaces=NS)
    token = root.findtext("s:NextContinuationToken", namespaces=NS)
    if truncated not in ("true", "false") or (truncated == "true" and not token):
        raise ValueError("Incomplete archive-directory pagination")
    prefixes = [e.text for e in root.findall("s:CommonPrefixes/s:Prefix", NS)]
    objects = []
    for element in root.findall("s:Contents", NS):
        key = element.findtext("s:Key", namespaces=NS)
        if not key or not key.startswith(expected_prefix):
            raise ValueError("Object outside requested archive prefix")
        objects.append({"key": key, "size": int(element.findtext("s:Size", namespaces=NS)),
                        "last_modified": element.findtext("s:LastModified", namespaces=NS),
                        "etag": element.findtext("s:ETag", namespaces=NS)})
    if any(not p or not p.startswith(expected_prefix) for p in prefixes):
        raise ValueError("Directory outside requested archive prefix")
    if len(set(prefixes)) != len(prefixes) or len({o["key"] for o in objects}) != len(objects):
        raise ValueError("Duplicate archive-directory records")
    return prefixes, objects, token if truncated == "true" else None


def summarize_archives(symbol, objects, start="2023-01", end="2024-12"):
    prefix = f"data/futures/um/monthly/klines/{symbol}/1h/"
    pattern = re.compile(re.escape(prefix + symbol + "-1h-") + r"(\d{4}-(?:0[1-9]|1[0-2]))\.zip")
    archives = []
    for obj in objects:
        match = pattern.fullmatch(obj["key"])
        if match and obj["size"] > 0:
            archives.append({"symbol": symbol, "month": match[1], **obj})
    months = sorted(a["month"] for a in archives)
    if len(set(months)) != len(months):
        raise ValueError("Duplicate monthly archive keys")
    study = [a for a in archives if start <= a["month"] <= end]
    return {"symbol": symbol, "first_archive_month": months[0] if months else None,
            "last_archive_month": months[-1] if months else None,
            "study_archive_months": len(study),
            "first_study_archive_month": min((a["month"] for a in study), default=None),
            "last_study_archive_month": max((a["month"] for a in study), default=None)}, study
