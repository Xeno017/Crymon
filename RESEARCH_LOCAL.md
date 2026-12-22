# Crymon — Empirical Cryptocurrency Asset Pricing and Systematic Trading Research Framework

**Repository:** [Xeno017/Crymon](https://github.com/Xeno017/Crymon)  
**Status:** research and paper-trading infrastructure; no validated profitable strategy or live order execution.

Crymon studies cross-sectional return signals and the gap between a statistical
result and an executable portfolio. Its original 50-asset Binance USDT panel
includes price/volume, order flow, perpetual funding and spot/perpetual basis.
The research record preserves failed hypotheses and consumed holdouts.

## Liquidation snapshots and five-minute price shocks

[Research note (中文)](docs/CASCADE_RESEARCH.md) · [Matched events](docs/results/net_alpha/cascade/matched.csv) · [Candidate ledger](docs/results/net_alpha/cascade/candidate_fills.csv.gz)

A matched study of 599 event pairs separates liquidation snapshots from a 43-month price-only replay. The strongest exploratory candidate has low daily correlation with both existing signals, but two symbols account for its entire 2026 profit. Run `python src/verify_cascade.py` for a standard-library cash-flow check.

## Net returns after execution costs · Persistent order flow

[Concentration and trend study (中文)](docs/DIVERSIFICATION.md) ·
[Minute execution audit](docs/results/net_alpha/diversify/transfer/minute.csv) ·
[Universe exclusions](docs/results/net_alpha/diversify/transfer/challenge.csv)

The 28-day trend portfolio had a daily net return correlation of 0.083 with buying
pressure in the 2025–November 2026 simulations. Most of its recent gains came
from directional exposure. The study compares a capped blend with a scaled
baseline and reruns execution after excluding the largest contributors.

[Research note (中文)](docs/NET_ALPHA_RESEARCH.md) ·
[Offline cost explorer](docs/NET_ALPHA_LAB.html) ·
[Matched-day comparisons](docs/results/net_alpha/paired.csv) ·
[Daily ledger](docs/results/net_alpha/unified_daily.csv.gz)

Can buying pressure persist long enough to pay for turnover? Compare seven portfolios
using historical funding, minute volume constraints and explicit execution costs.
The main candidate loses money over its worst rolling year in a longer hourly replay.
The recent windows have been reused for research. Treat the results as exploratory.

Download the HTML and open locally, or run `python src/net_alpha_report.py`
to reconcile 4,893 daily observations and rebuild it from the published ledger.

## Event study · Cross-sectional reversal and downside risk

[Research report (中文)](docs/RECOVERY_RESEARCH.md) ·
[Offline explorer](docs/RECOVERY_LAB.html) ·
[Model coefficients](docs/results/recovery/risk_model.json) ·
[Reproducibility checks](src/recovery_verify.py)

Across 1,065 complete common-shock cross sections in 2025 through November
2026, simple prior-day reversal has a mean 24-hour rank IC of 0.0558.
The full USDT archive includes traditional-asset contracts. The older-contract
subset retains positive rank IC but loses 13.28 bp per funded long-short
basket with 10 bp one-way costs. Reversal remains a ranking benchmark.

A separate frozen model uses the first five minutes after an individual
breakdown to estimate the risk of a 1% adverse move. In a December 1–18
historical replay, 51.57% of flagged events hit that threshold versus 23.68%
of the rest. Simple recovery volatility is competitive with the range ratio.
Reducing exposure to flagged trades did not improve net returns.

Open `docs/RECOVERY_LAB.html` locally or select **反转与下行风险** in Streamlit.
Run `python src/recovery_verify.py` to check the compact event and accounting
ledgers without downloading raw data.

The [multi-strategy framework](docs/MULTI_STRATEGY_FRAMEWORK.md) now registers
five independent research families, checks their data coverage, separates
forward validation windows and constrains approved family targets. These are
research interfaces, not five validated trading strategies; rebound remains
the primary empirical question and funding a comparison benchmark.

A [rebound probability transfer test](docs/REBOUND_PROBABILITY_TRANSFER.md)
finds that a 2024-trained seven-feature logistic model loses ranking and
calibration quality in 2025–2026; it is not promoted to a strategy.

A [new factor-family screen](docs/NEW_FACTOR_FAMILIES.md) compares four
directional candidates with a separate volatility-magnitude forecast. The
directional candidates fail cost and stability checks; volatility state is
retained only as a risk-budget research hypothesis.

## Quant research dashboard

Run `run_dashboard.bat` on Windows after installing
`requirements-dashboard.txt`, or follow the [dashboard guide](dashboard/README.md).
The local Streamlit terminal includes Overview, Market Explorer, Rebound
Scanner with historical event detail, Factor Lab, Extreme Altcoin Lab, ML
Research, Strategy & Risk and Research Registry. A compact checked-in sample
lets a fresh clone view 5,062 real rebound events and 18 real hourly chart
windows; full raw data remain local. It marks missing or unverified evidence
and does not fetch live prices or send orders.

## Four research deliverables

| Deliverable | What to inspect | Current evidence |
|---|---|---|
| **01 · Factor research** | [Research ledger](docs/RESEARCH_LEDGER.md), [methods](docs/RESEARCH_METHODOLOGY.md), [shakeout matched audit](docs/results/shakeout_matched_robustness.csv) | Rank IC, Newey–West and block bootstrap; funding remains a candidate, premium reversion failed, shakeout remains exploratory. |
| **02 · Portfolio research** | [Funding study](docs/results/funding_research_report.html), [risk and cost findings](docs/RESEARCH_FINDINGS.md) | Cross-sectional sizing, turnover, return, drawdown, concentration and cost sensitivity; frozen acceptance failed. |
| **03 · Execution simulation** | [Hourly replay](src/crypto_alpha/execution.py), [margin screen](src/crypto_alpha/margin.py), [execution tests](tests/test_execution.py) | Orders, partial fills, funding cash flows, spread/impact stress and censored margin breaches; no live routing or calibrated order-book fills. |
| **04 · Research report** | [Research case study](docs/CRYMON_RESEARCH_REPORT.md), [decision ledger](docs/RESEARCH_LEDGER.md) | Hypotheses, protocols, negative results, limitations and next independent validation gate. |

The [research case study](docs/CRYMON_RESEARCH_REPORT.md) is the short entry
point for a reviewer; the code and source-linked result snapshots support each
claim. Crymon is a research framework, not a live trading service.

## Current evidence

**Primary research question — rebound after an adverse shock.** A fixed
price/volume event rule was tested on the original 50 assets and 26 additional
speculative futures contracts over 2024–2026. The original-50 matched 24-hour
excess was +0.92 percentage points in 2024, -0.74 in 2025 and -0.11 in
2026 Jan–Nov; all three 14-day block intervals include zero. The simple
rebound rule is not validated. Sweep/reclaim, shock-hour close location,
prior run-up and BTC-relative strength did not produce a stable cross-year
factor. The [altcoin and rebound study](docs/ALTCOIN_REBOUND_STUDY.md)
records the full sample and negative results.

**Extreme-altcoin coverage.** A verified 2024 inventory screened 384
historical futures contract names; a separate 26-name case sample adds
2025–2026 daily and hourly archives. No contract in these samples showed a
100x path *after* the stated futures liquidity gate. Futures listing can
miss earlier decentralized-exchange gains; no coin is labeled manipulated
from price behavior alone.

**Funding is a benchmark and separate comparison**, not Crymon's sole
strategy. Its data-quality and execution findings remain relevant when
testing whether any rebound rule adds value.

**Data-integrity qualification:** a later audit found five unverified funding
gaps on 2026-06-24 (AXS, ENJ, KAVA, ZIL, ZRX). Official API cross-checks timed
out. All 2026 figures below are now provisional archive replays, not verified
complete cash-flow results. The default evaluator refuses to proceed until the
gaps are resolved. Existing frozen snapshots are retained for auditability.

The existing funding benchmark is **seven-day funding-rate ranking**: long
relatively low settled funding, short relatively high funding. It uses only
funding already settled when the signal is formed.

| Period | Net return, 10bps | Sharpe | Maximum drawdown |
|---|---:|---:|---:|
| Development: 2023-02 to 2024-06 | +2.93% | 0.24 | -14.96% |
| Reused validation: 2024-07 to 2024-12 | +19.45% | 2.71 | -5.25% |
| Frozen test: 2026-01 to 2026-11 | +16.29% | 1.31 | -13.85% |

**The frozen test did not pass the full predeclared acceptance rule.** Its
Newey-West t-statistic is 1.118 and its block-bootstrap mean interval crosses
zero. The positive test return is evidence worth investigating, not proof of
persistent alpha. At 30bps the test returns +6.98%; development at that cost is
negative. Execution-delay diagnostics retain +16.16%/+15.75% at one/two hours,
but capacity checks expose an additional problem: at a modeled initial $1m,
14.03% of daily rebalance orders exceed 1% of the previous hour's quote volume.
Flat 10bps costs therefore do not establish implementable returns at that scale.
Exchange-specific liquidation, calibrated market impact and a cash-yield
benchmark remain unmodeled. The fixed asset list still has
selection/survivorship limitations.

**Historical-universe audit:** On 2024-06-01 UTC, 261 instrument names had a
complete positive-volume trailing 168-hour window; 211 were outside the fixed
50. On 2024-12-01, the counts were 318 and 268. These are retrospective data
candidates, not confirmed tradable assets. Historical trading-status evidence
and executable delisting exits are still missing, so the new universe module
authorizes zero assets for trading from these archives alone. No strategy
returns have been recomputed on this broader universe.

[Research ledger](docs/RESEARCH_LEDGER.md) ·
[Next factor research program](docs/FACTOR_RESEARCH_PROGRAM.md) ·
[Shakeout and liquidation hypothesis](docs/SHAKEOUT_LIQUIDATION_STUDY.md) ·
[Methods](docs/RESEARCH_METHODOLOGY.md) ·
[Result chart](docs/results/funding_research.png) ·
[Detailed Chinese report](docs/results/funding_research_report.html)

The shakeout proxy's tighter same-coin/month/volatility/market-state matching
still shows a positive 2023 mean, but its 2024 14-day block interval crosses
zero, including after a unit-BTC market adjustment. It remains an exploratory
price-only hypothesis, not a liquidation-confirmed factor.

## What is implemented

- Binance monthly spot and derivatives archive caching.
- Official SHA-256 and ZIP CRC verification for derivatives.
- Daily-archive repair of discovered monthly mark-price gaps.
- Timestamp-aware settled-funding signals and actual payment events.
- Cross-sectional Rank IC, Newey-West inference, block bootstrap and exploratory
  multiple-test corrections.
- Daily partial adjustment with drift-aware positions and terminal fees.
- Separate futures price P&L, funding cash flow and transaction costs.
- An equal-base-quantity spot-long/perpetual-short carry comparator.
- Per-coin attribution, quarterly analysis, cost and concentration diagnostics.
- Hourly partial-fill paper replay, persistent/cancelled orders and constrained
  liquidation with disclosed residual positions; optional spread and
  uncalibrated impact stress with a separate slippage cash ledger.
- A point-in-time universe eligibility gate that does not equate historical
  archives or nonzero volume with verified exchange trading status.
- An optional adverse intrabar cross-margin screen in the hourly replay. A
  breach stops the path, records the margin event and open holdings, and
  suppresses a misleading full-period return rather than inventing a forced
  fill. This is a stress screen, not an exchange liquidation engine.
- Automated accounting, timing and attribution tests; GitHub Actions CI.

## Installation and verification

Python 3.10+; run from the project root.

For an exact dependency set, install `uv==0.13.13` and run
`uv sync --locked --extra dev`. The committed `uv.lock` is used by CI on
Python 3.10, 3.11 and 3.12.

```bash
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -e ".[dev]"
pytest -q -p no:cacheprovider
ruff check --config pyproject.toml src tests
```

Audit historical data candidates for a decision time (requires verified local
historical archives):

```bash
python src/report_pit_universe.py --decision 2024-06-01T01:00:00Z
```

Optional execution stress (scenario assumptions, not calibrated estimates):

```bash
python src/replay_funding_capacity.py --spread-bps 10 --impact-eta 0.5
```

To add a hypothetical 10% maintenance-margin breach screen to that replay,
use `--maintenance-rate 0.10`. The screen requires the archived hourly high
and low prices. It treats simultaneous adverse extrema across positions as a
stress bound; these extremes may not have occurred at the same instant. A
breach censors the performance series and leaves holdings open for audit.

This command stops on unresolved 2026 funding gaps unless explicitly run as
a provisional diagnostic with `--allow-unverified-funding`.

## Reproduce the funding study

Public market data needs no exchange account or API key. Downloads involve
thousands of archives and use the local cache on reruns.

```bash
python src/download_history.py --workers 8
python src/download_derivatives.py
python src/repair_mark_archives.py
python src/research_derivatives.py
python src/stress_funding.py
python src/research_hedged_carry.py
python src/stress_hedged_turnover.py
```

To reproduce the **already-consumed** frozen 2026 test:

```bash
python src/download_derivatives.py --start 2025-12 --end 2026-11 --manifest holdout2026_downloads.csv
python src/repair_holdout_marks.py
python src/audit_funding_gaps.py
# The following strict command stops while source gaps remain unresolved:
python src/evaluate_funding_holdout.py
```

Explicitly provisional diagnostics (do not promote these to validation):

```bash
python src/evaluate_funding_holdout.py --allow-unverified-funding
python src/audit_funding_execution.py --allow-unverified-funding
python src/replay_funding_capacity.py --allow-unverified-funding
python src/report_funding.py
```

Do not redesign the strategy against this test and continue calling it
untouched. The original freeze is in `config/funding_holdout_2026.json`.

## Earlier exploratory rounds

The50-asset open-interest/positioning screen is complete:36,459 daily archives
verified,91 unavailable. The fixed7 candidates include a matched funding control.
Account-crowding contra remains a research candidate: at60min assumed availability,
the$1m/1%-hourly-volume replay returned15.50% in development and18.05% in reused
validation at10bps;30bps reduced these to1.73% and13.69%. Statistical intervals
cross zero and return-spanning evidence is weak. No robust new alpha or fresh
holdout is claimed. See [full results and limitations](docs/OPEN_INTEREST_STUDY.md).
Removing its three largest development contributors changes development return
from+16.09% to-1.48%; concentration remains a material failure.

```bash
python src/download_metrics.py --workers 12
python src/audit_metrics.py --cache
python src/research_open_interest.py
python src/audit_open_interest.py
python src/replay_open_interest.py
python src/stress_open_interest.py
python src/research_account_components.py
python src/report_open_interest.py
python src/report_funding.py
```

```bash
python src/search_factors.py --archives --top 15 --tag universe50_top15
python src/search_factors.py --archives --top 40 --tag universe50_top40
python src/search_factors.py --archives --top 40 --exclude-majors --tag universe50_no_majors
python src/report_universe.py
python src/search_orderflow.py
```

Earlier one-month tutorials and the composite engine remain as historical
diagnostics. Use the newer funding ledger for derivatives results. The legacy
`research_panel.csv.gz` is the old 20-asset artifact; expanded studies read
the 50-asset archive cache instead.

## Repository map

```text
config/                 universe and frozen-test protocol
src/crypto_alpha/       factor, inference and portfolio accounting components
src/                    download, experiment, diagnostic and reporting commands
tests/                  offline synthetic tests (no market downloads in CI)
docs/                   methodology, ledger and compact result snapshots
data/                   local cache, excluded from Git
outputs/                generated reports and source bundle, excluded from Git
```

Funding timestamps include millisecond offsets. Signals form after hour00
closes, enter at hour01 open and hold until the next day01 open. Actual event
times assign funding to half-open holding windows. Event mark prices use hourly
mark opens as an explicit approximation. Cash interest is zero. This repository
is research infrastructure; real order routing is not implemented.

`crypto_alpha.monitor.funding_signal_snapshot` is the prospective signal core.
It requires actual UTC receipt times for funding events and completed hourly
bars. Incomplete or late inputs produce an explicit abstention; valid scores
produce net-zero/gross-one targets for the fixed50/top40 universe. This core
is now paired with `src/capture_prospective_signal.py`, a one-shot public REST
capture that records request times, response hashes, errors and a signal or
abstention under `outputs/prospective/`. Run it once per day starting inside
UTC01:00-02:00; it only forms a signal if the entire capture completes in that
window. Earliest paper execution is UTC02:00, one hour later than the historical
01:00 proxy. Scheduling, persistent paper fills and a successful live connection
remain unverified. It sends no orders. See `config/prospective_signal_protocol.json`.
Raw public responses are kept separately under ignored `data/prospective/`; the
record names each response and its SHA-256. `src/verify_prospective_capture.py`
rechecks those bytes and the exact protocol version used for that record before
any result is cited. Protocol versions are preserved under `config/protocol_versions/`
when safety rules change; older abstentions are not rewritten.
`python src/report_prospective_status.py` rebuilds a local status page from all
capture records, rechecking evidence first. The page currently contains only a
verified time-window abstention, no live market signal.

## Primary sources

- [Binance public-data specification](https://github.com/binance/binance-public-data)
- [Binance funding and payment mechanics](https://www.binance.com/en-NZ/support/faq/detail/360033525031)
- [Common Risk Factors in Cryptocurrency](https://www.nber.org/papers/w25882)

The candidate formulas are project hypotheses, not claimed replications of
the cited paper. MIT licensed; see `LICENSE` and `CONTRIBUTING.md`.
