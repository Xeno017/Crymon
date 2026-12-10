import json
from pathlib import Path

import pandas as pd
import pytest

from crypto_alpha.factor_registry import load_registry, rank_correlations
from crypto_alpha.factors import FACTOR_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "config/factor_registry.json"


def test_catalog_covers_core_and_links_checked_in_sources():
    specs = load_registry(REGISTRY)
    assert set(FACTOR_COLUMNS).issubset(specs)
    for factor in specs.values():
        assert (ROOT / factor.implementation).is_file()
        if factor.evidence:
            assert (ROOT / factor.evidence).is_file()
    assert specs["premium_reversion"].status == "rejected"


def test_duplicate_factor_is_not_silently_overwritten(tmp_path):
    raw = json.loads(REGISTRY.read_text())
    raw["factors"].append(raw["factors"][0])
    copy = tmp_path / "bad.json"
    copy.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="duplicate factor ID"):
        load_registry(copy)


def test_correlations_are_cross_sectional_and_exclude_constant_days():
    panel = pd.DataFrame({
        "timestamp": ["2024-01-01T01:00:00Z"] * 3 + ["2024-01-02T01:00:00Z"] * 3,
        "symbol": ["A", "B", "C"] * 2, "a": [1, 2, 3, 4, 4, 4], "b": [3, 2, 1, 1, 2, 3],
    })
    out = rank_correlations(panel, ["a", "b"], min_assets=3)
    assert out[0]["mean_spearman"] == pytest.approx(-1)
    assert out[0]["decision_times"] == 1
    assert out[0]["matched_asset_rows"] == 3


def test_duplicate_instant_with_different_offset_is_rejected():
    panel = pd.DataFrame({
        "timestamp": ["2024-01-01T01:00:00Z", "2024-01-01T09:00:00+08:00"],
        "symbol": ["A", "A"], "a": [2, 3], "b": [5, 6],
    })
    with pytest.raises(ValueError, match="unique timestamp/symbol"):
        rank_correlations(panel, ["a", "b"], min_assets=3)
