"""Read-only, cached data access for the Crymon research UI."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"


def _csv(name: str, **kwargs) -> pd.DataFrame:
    path = RESULTS / name
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)


def load_events() -> pd.DataFrame:
    path = ROOT / "outputs" / "rebound_expansion_events.csv.gz"
    if not path.exists():
        path = RESULTS / "rebound_expansion_events.csv.gz"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, parse_dates=["event_time"])
    frame["event_time"] = pd.to_datetime(frame.event_time, utc=True)
    return frame


def load_rebound_summary() -> pd.DataFrame:
    return _csv("rebound_expansion_summary.csv")


def load_patterns() -> pd.DataFrame:
    return _csv("rebound_pattern_diagnostics.csv")


def load_probability() -> pd.DataFrame:
    return _csv("rebound_probability_transfer.csv")


def load_factor_ic() -> pd.DataFrame:
    return _csv("horizon_ic.csv")


def load_new_factor_families() -> pd.DataFrame:
    return _csv("new_factor_families.csv")


def load_factor_decisions() -> pd.DataFrame:
    return _csv("factor_decisions.csv")


def load_altcoin_paths() -> pd.DataFrame:
    return _csv("altcoin_2024_2026_case_paths.csv")


def load_2024_screen() -> pd.DataFrame:
    return _csv("altcoin_2024_runup_screen.csv")


def load_universe_inventory() -> pd.DataFrame:
    return _csv("historical_universe_inventory.csv")


def load_usdt_archive_coverage() -> pd.DataFrame:
    return _csv("usdt_archive_coverage_2023_2026.csv")


def load_strategy_artifact(name: str) -> pd.DataFrame:
    return _csv(name)


def load_pit_snapshot(stamp: str) -> tuple[pd.DataFrame, dict]:
    stem = f"pit_universe_{stamp}T010000Z"
    frame = _csv(f"{stem}.csv")
    metadata_path = RESULTS / f"{stem}.json"
    meta = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    return frame, meta


def load_research_panel(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Read selected columns and return a small event window from cached panel."""
    path = ROOT / "data" / "research_panel.csv.gz"
    def sample_bars() -> pd.DataFrame:
        sample_path = RESULTS / "rebound_event_bar_sample.csv.gz"
        if not sample_path.exists():
            return pd.DataFrame()
        sample = pd.read_csv(sample_path, parse_dates=["timestamp"])
        sample.timestamp = pd.to_datetime(sample.timestamp, utc=True)
        sample.sample_event_time = pd.to_datetime(sample.sample_event_time, utc=True)
        expected_event = start + pd.Timedelta(hours=48)
        result = sample.loc[sample.symbol.eq(symbol) &
                            sample.sample_event_time.eq(expected_event) &
                            sample.timestamp.between(start, end)]
        if result.empty:
            return pd.DataFrame()
        result = result.set_index("timestamp").sort_index()
        result.attrs["sample_data"] = True
        return result

    if not path.exists():
        return sample_bars()
    pieces = []
    wanted = {"symbol", "open", "high", "low", "close", "quote_volume"}
    for chunk in pd.read_csv(path, compression="gzip", chunksize=250_000):
        timestamp_col = chunk.columns[0]
        if timestamp_col not in chunk:
            continue
        chunk[timestamp_col] = pd.to_datetime(chunk[timestamp_col], utc=True, errors="coerce")
        mask = (chunk.symbol.eq(symbol) & chunk[timestamp_col].between(start, end))
        if mask.any():
            cols = [c for c in chunk.columns if c in wanted]
            part = chunk.loc[mask, [timestamp_col, *cols]].set_index(timestamp_col)
            part.index.name = "timestamp"
            pieces.append(part)
    return pd.concat(pieces).sort_index() if pieces else sample_bars()


def result_inventory() -> pd.DataFrame:
    rows = []
    for filename, label in [
        ("rebound_expansion_summary.csv", "Rebound cross-year study"),
        ("rebound_expansion_events.csv.gz", "Rebound event table sample"),
        ("rebound_event_bar_sample.csv.gz", "Rebound OHLCV chart sample"),
        ("dashboard_sample_manifest.json", "Dashboard sample provenance"),
        ("rebound_pattern_diagnostics.csv", "Rebound pattern diagnostics"),
        ("rebound_probability_transfer.csv", "Rebound probability transfer"),
        ("new_factor_families.csv", "New factor-family screen"),
        ("horizon_ic.csv", "Factor IC comparison"),
        ("factor_decisions.csv", "Factor decision ledger"),
        ("altcoin_2024_2026_case_paths.csv", "Extreme altcoin case paths"),
        ("historical_universe_inventory.csv", "Historical contract inventory"),
        ("usdt_archive_coverage_2023_2026.csv", "2023–2026 USDT archive coverage"),
    ]:
        path = RESULTS / filename
        rows.append({"artifact": label, "file": filename,
                     "available": path.exists(),
                     "modified_utc": pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
                     if path.exists() else pd.NaT})
    return pd.DataFrame(rows)
