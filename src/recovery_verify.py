"""Offline evidence checks. No raw downloads, network or access to account credentials."""
import argparse
import json

import numpy as np
import pandas as pd

from recovery_boundary import sensitivity
from recovery_card import CARD, DEC, probability
from recovery_dashboard import EVENTS, TARGET
from recovery_events import OUT, PLAN, RESULTS, ROOT, digest, inventory
from recovery_forecast import auc
from recovery_peers import build_panel, spread
from recovery_rank import rank
from recovery_screen import read_events

MANIFEST = ROOT / "docs/RECOVERY_SHA256.json"


def pack():
    inputs = inventory(json.loads(PLAN.read_text())["source"])[["symbol", "month", "sha256"]]
    info = json.loads((OUT / "audit.json").read_text())
    (RESULTS / "hourly_audit.json").write_text(json.dumps(info, indent=2))
    z = build_panel(read_events())
    z = z.loc[z.decision.dt.year >= 2025, ["decision", "symbol", "n", "overhang", "pre_ret", "vol", "turnover",
                                        "ret_24", "ret_delay", "ret_4"]]
    for name, x in [("hourly_sources", inputs), ("rank_inputs", z)]:
        x.to_csv(RESULTS / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def read(name):
    return pd.read_csv(RESULTS / (name+".csv"))


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-11, equal_nan=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scores():
    card = json.loads(CARD.read_text())
    require(card["protocol"] == digest(DEC), "Scoring protocol")
    events = pd.read_csv(EVENTS)
    require(not events.duplicated(["symbol", "decision"]).any(), "Duplicate predicted timestamp")
    for key in ("baseline", "range"):
        same(probability(events, card[key]), events[key])
    valid = events.dropna(subset=["adverse"])
    summary = read("december")
    for row in summary.itertuples():
        z = valid if row.sample == "all" else valid[valid["sample"] == row.sample]
        high = z["range"] >= card["range"]["cutoff"]
        require(len(z) == row.n and high.sum() == row.high_n, "December denominator")
        same(z.loc[high, "adverse"].mean(), row.high_rate)
        same(z.loc[~high, "adverse"].mean(), row.low_rate)
        for key in ("baseline", "range"):
            same(((z[key]-z.adverse)**2).mean(), getattr(row, key+"_brier"))
            same(auc(z.adverse.to_numpy(), z[key].to_numpy()), getattr(row, key+"_auc"))
    print("Probability replay", len(events), "scored", len(valid), "observed")


def rankings():
    # Preserve binary ties around the quintile boundaries across different CSV parsers.
    columns = ["pre_ret", "vol", "overhang", "ret_24", "ret_delay", "ret_4"]
    inputs = pd.read_csv(RESULTS / "rank_inputs.csv.gz", parse_dates=["decision"],
                         converters={col: lambda value: float(value or "nan") for col in columns})
    require((inputs.groupby("decision").symbol.transform("size") == inputs.n).all(), "Lost peers")
    ranked = rank(inputs[["decision", "symbol", "pre_ret", "vol"]], 10)
    chk = inputs.merge(ranked, on=["decision", "symbol"], validate="1:1")
    require(len(chk) == len(inputs), "Incomplete ranks")
    same(chk.standardized, -chk.overhang)
    same(chk.simple_rank, chk.groupby("decision").pre_ret.rank())
    for key, report in [("overhang", read("peers").query("factor == 'overhang'")),
                        ("pre_ret", read("plain_comparison"))]:
        checks = spread(inputs, key, -1)
        for r in report.itertuples():
            z = checks if r.period == "later" else checks[checks.decision.dt.year == int(r.period)]
            same(z.ic.mean(), r.ic)
            if key == "overhang":
                same(z.net_24.mean(), r.net_24)
    print("Rank inputs", len(inputs), "decisions", inputs.decision.nunique())


def costs(prefix):
    legs = pd.read_csv(RESULTS / f"{prefix}_legs.csv.gz", parse_dates=["start"])
    same(legs.side*(legs.ret_24-legs.cash)-.001*(2+legs.ret_24), legs.net10)
    groups = legs.groupby("start")
    require((groups.side.sum() == 0).all(), "Unbalanced order set")
    clocks = groups.net10.mean().where(groups.size() == groups.net10.count())
    pnl = read(prefix+"_pnl")
    require((pd.to_datetime(pnl.decision, utc=True)+pd.Timedelta(hours=1)).tolist() == clocks.index.tolist(),
            "Wrong execution time")
    same(clocks, pnl.net10)
    row = read(prefix+"_costs").iloc[-1]
    same(clocks.mean(), row.net10)
    require(row.complete == clocks.count() and row.legs == len(legs), "Invalid coverage")


def capital():
    for name, ledger in [("account", "account_daily"), ("legacy_account", "legacy_daily")]:
        daily = pd.read_csv(RESULTS / f"{ledger}.csv.gz")
        for r in read(name).itertuples():
            z = daily[(daily.model == r.model) & (daily.fee == r.fee) &
                      (daily.missing_return == r.missing_return)]
            path = np.r_[0., z.pnl.cumsum()]/10000
            same(path[-1], r.return_on_initial)
            same(z.missing.sum(), r.missing_usd)
            same((path-np.maximum.accumulate(path)).min(), r.drawdown_initial)
    daily = pd.read_csv(RESULTS / "sizing_daily.csv.gz")
    for r in read("sizing").itertuples():
        z = daily[(daily["sample"] == r.sample) & (daily.strategy == r.strategy) &
                  (daily.no_hour_cross == r.no_hour_cross)]
        same(z.entry_notional.sum(), r.entry_notional)
        same(z.price_net10.sum()*1e4/r.entry_notional, r.bp_per_entry)
        same(z.weighted_tail.sum()/r.entry_notional, r.weighted_tail)
    print("Verified nominal allocations and daily accounting")


def boundary():
    ranks = pd.read_csv(RESULTS / "rank_inputs.csv.gz", parse_dates=["decision"])
    ranks["start"] = ranks.decision+pd.Timedelta(hours=1)
    paths = pd.read_csv(RESULTS / "boundary_exits.csv", parse_dates=["start"])
    summary = read("boundary")
    for name in ("plain", "peer"):
        corrected = paths[paths.model == name].drop(columns="model")
        check = pd.DataFrame(sensitivity(name, corrected, ranks[["start", "symbol", "turnover"]]))
        ref = summary[summary.model == name]
        same(check.net_usd, ref.net_usd)
        same(check.missing_price, ref.missing_price)
        same(check.missing_funding, ref.missing_funding)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", action="store_true", help="Rebuild compact evidence and reset manifest")
    args = p.parse_args()
    if args.pack:
        pack()
    scores()
    rankings()
    for name in ["plain", "peer", "peer_window", "plain_window", "legacy_window"]:
        costs(name)
    capital()
    boundary()
    if args.pack:
        files = [*RESULTS.glob("*"), TARGET, *ROOT.glob("config/*recovery*.json"),
                 ROOT / "config/isolation_v1.json", ROOT / "config/research.json",
                 *ROOT.glob("src/recovery_*.py"), ROOT / "src/minute_screen.py", ROOT / "src/minute_recovery.py",
                 ROOT / "src/rotation_report.py", ROOT / "dashboard/recovery.html", ROOT / "tests/test_recovery.py"]
        hashes = {f.relative_to(ROOT).as_posix(): digest(f) for f in files if f.is_file()}
        MANIFEST.write_text(json.dumps(hashes, sort_keys=True, indent=2))
    hashes = json.loads(MANIFEST.read_text())
    for name, expected in hashes.items():
        require(digest(ROOT/name) == expected, f"Changed file: {name}")
    print("Verified", len(hashes), "file hashes")


if __name__ == "__main__":
    main()
