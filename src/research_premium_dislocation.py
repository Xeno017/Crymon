"""Fixed premium-index dislocation experiment on reused 2023-2024 history."""
from __future__ import annotations

import json

import pandas as pd

from crypto_alpha.derivatives import simulate_perpetual
from crypto_alpha.spanning import spanning_alpha
from research_derivatives import ROOT, load_kind
from search_factors import metrics
from search_orderflow import bootstrap_mean_interval


def main() -> None:
    out = ROOT / "outputs"
    protocol = {
        "status": "running", "type": "post-screen exploratory; reused 2023-2024 only",
        "candidate": "negative(last24 completed premium-index close median minus preceding720h median, separated by24h)",
        "control": "existing seven-day settled funding score on identical date/asset mask",
        "universe": "fixed50; backward liquidity top40; complete-case common mask",
        "execution": "UTC00 bar completes UTC01; historical entry UTC01; next UTC01 exit",
        "cost_bps_one_way": [10, 30], "funding": "actual historical event cash flow",
        "limits": "premium index is not executable spot/perp spread; fixed survivors; no fresh holdout",
    }
    path = out / "premium_dislocation_protocol.json"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    manifest = pd.read_csv(out / "premium_index_2023_2024.csv")
    missing = manifest.loc[manifest.status.eq("unavailable"), ["symbol", "month"]]
    expected_missing = {("ARBUSDT", "2023-01"), ("ARBUSDT", "2023-02")}
    if (len(manifest) != 1200 or manifest.status.eq("error").any() or
            set(map(tuple, missing.to_numpy())) != expected_missing or
            manifest.status.eq("verified").sum() != 1198):
        raise ValueError("Full premium archive source manifest is incomplete")
    grid = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    raw = load_kind("premiumIndexKlines")
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    premium = raw.pivot(columns="symbol", values="close").reindex(index=grid, columns=symbols)
    near = premium.rolling(24, min_periods=24).median()
    prior = premium.shift(24).rolling(720, min_periods=720).median()
    signal = -(near - prior)
    carry = pd.read_csv(ROOT / "data/derivatives/daily_carry.csv.gz", index_col=0, parse_dates=True)
    price = pd.read_csv(ROOT / "data/derivatives/daily_price.csv.gz", index_col=0, parse_dates=True)
    funding = pd.read_csv(ROOT / "data/derivatives/daily_funding.csv.gz", index_col=0, parse_dates=True)
    eligible = pd.read_csv(ROOT / "data/derivatives/daily_eligible.csv.gz", index_col=0,
                           parse_dates=True).astype(bool)
    times = carry.index
    score = signal.reindex(index=times, columns=carry.columns)
    common = eligible & score.notna() & carry.notna()
    common.loc[common.sum(axis=1) < 10, :] = False
    rows, returns = [], {}
    for name, frame in (("carry_control", carry), ("premium_reversion", score)):
        for split, first, last in (("development", "2023-02-01", "2024-06-29"),
                                   ("validation", "2024-07-01", "2024-12-29")):
            mask = (times >= first) & (times <= last)
            for fee in (10, 30):
                result = simulate_perpetual(frame.loc[mask], price.loc[mask], funding.loc[mask],
                                            common.loc[mask], cost_bps=fee)
                returns[(name, split, fee)] = result.net
                ci = bootstrap_mean_interval(result.net)
                rows.append({"factor": name, "split": split, "fee_bps": fee,
                             **metrics(result.net), "price_sum": result.price.sum(),
                             "funding_sum": result.funding.sum(), "cost_sum": result.cost.sum(),
                             "ci_low": ci[0], "ci_high": ci[1],
                             "median_assets": common.loc[mask].sum(axis=1).median()})
                print(name, split, fee, f"net={rows[-1]['total_return']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "premium_dislocation.csv", index=False)
    incremental = []
    for split in ("development", "validation"):
        candidate, control = returns[("premium_reversion", split, 10)], returns[("carry_control", split, 10)]
        delta = candidate - control
        ci = bootstrap_mean_interval(delta)
        incremental.append({"split": split, **spanning_alpha(candidate, control),
                            "excess_mean_daily": delta.mean(), "excess_nw_t": metrics(delta)["nw_t"],
                            "excess_ci_low": ci[0], "excess_ci_high": ci[1]})
    pd.DataFrame(incremental).to_csv(out / "premium_dislocation_incremental.csv", index=False)
    protocol["status"] = "completed"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
