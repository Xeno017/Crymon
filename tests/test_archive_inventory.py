import pytest

from crypto_alpha.archive_inventory import parse_listing, summarize_archives


def listing_xml(prefix="data/", truncated="false", token=""):
    return f'''<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<Prefix>{prefix}</Prefix><IsTruncated>{truncated}</IsTruncated>{token}
<CommonPrefixes><Prefix>data/A/</Prefix></CommonPrefixes>
<Contents><Key>data/file.zip</Key><Size>12</Size><LastModified>2026-12-03</LastModified><ETag>not-sha</ETag></Contents>
</ListBucketResult>'''


def test_archive_pagination_cannot_silently_truncate_or_change_scope():
    prefixes, objects, token = parse_listing(listing_xml(), "data/")
    assert prefixes == ["data/A/"] and objects[0]["size"] == 12 and token is None
    with pytest.raises(ValueError, match="pagination"):
        parse_listing(listing_xml(truncated="true"), "data/")
    with pytest.raises(ValueError, match="prefix"):
        parse_listing(listing_xml(), "other/")
    with pytest.raises(ValueError, match="outside"):
        parse_listing(listing_xml().replace("data/file.zip", "other/file.zip"), "data/")
    page = listing_xml(truncated="true", token="<NextContinuationToken>next</NextContinuationToken>")
    assert parse_listing(page, "data/")[2] == "next"


def test_archive_month_inventory_keeps_old_names_and_separates_metadata_from_content():
    base = "data/futures/um/monthly/klines/OLDUSDT/1h/OLDUSDT-1h-"
    objects = [{"key": base + month + suffix, "size": size, "last_modified": "2026-12-03"}
               for month, suffix, size in [("2022-12", ".zip", 100), ("2023-01", ".zip", 100),
                                            ("2024-12", ".zip.CHECKSUM", 100), ("2024-01", ".zip", 0)]]
    summary, study = summarize_archives("OLDUSDT", objects)
    assert summary["first_archive_month"] == "2022-12"
    assert summary["last_archive_month"] == "2023-01"
    assert summary["study_archive_months"] == 1
    assert study[0]["month"] == "2023-01"
