# Crymon — Cryptocurrency Quantitative Research & Market Microstructure Platform

**Repository:** [Xeno017/Crymon](https://github.com/Xeno017/Crymon)  
**Status:** research and paper validation only; no validated profitable strategy or live order execution.

Crymon studies how crypto prices respond after a calm market breaks. Its
primary research path is event-driven rebound and liquidity recovery. The
platform retains earlier cross-sectional factor and machine-learning studies
as benchmarks, with failed experiments, market-data provenance, and costs
recorded alongside results.

- [Research priorities and validation gates](docs/RESEARCH_ROADMAP.md)
- [Single-coin event replay and audit workflow](docs/SINGLE_COIN_SHOCK.md)
- [Local interactive workbench and ML Lab](docs/ML_WORKBENCH.md)
- [Factor Lab and model benchmarks](docs/FACTOR_LAB.md)
- [Verified research archive](docs/research/2026-12-12/README.md)

## Portfolio and execution studies

- [Controlled pressure regressions and frozen portfolio protocol](docs/PRESSURE_FMB.md)
- [Research index and local dashboard](RESEARCH_LOCAL.md)
- [Order flow, trend and single-asset concentration](docs/DIVERSIFICATION.md)
- [Matched liquidation events and execution audit](docs/CASCADE_RESEARCH.md)
- [Liquidity recovery](docs/RECOVERY_RESEARCH.md)
- [Three-day options and trend direction](docs/OTM_TREND.md)

These historical experiments reuse selection dates. They provide exploratory
benchmarks only. The single-coin workbench below remains available. For the
separate portfolio dashboard, install `requirements-dashboard.txt` alongside
the project dependencies and run `streamlit run dashboard/app.py`.

## Start here: a single-coin experiment

1. **See an event.** Download and open the [standalone BTC replay](docs/examples/crymon-btc-dashboard.html).
   It shows a reused historical sample, not a live signal. For the long-only
   path interface without historical data, generate the synthetic fixture:
   `uv sync --locked --extra workbench`, then
   `uv run --no-sync python scripts/make_dashboard_smoke.py --long-only crymon-demo.html`.
2. **Train a comparable baseline.** Start the [local ML Workbench](docs/ML_WORKBENCH.md),
   choose the synthetic example, and click **回放并训练**. The app compares
   trailing positive frequency, Logistic and fixed shallow XGBoost on the
   same held-out labels. You can replay and inspect costs without fitting.
3. **Audit what was left out.** Open **Data Audit** for source and cutoff,
   **Path & Cost** for complete and incomplete decisions, or search the
   [archived evidence ledger](docs/research/2026-12-12/README.md). Missing
   outcomes stay missing; none becomes a zero return or negative class.

| Evidence | What it supports | What it doesn't |
|---|---|---|
| Synthetic fixture: 84 formed decisions, 39 shared held-out labels | The local replay, fit and evaluation code runs | A market result |
| Reused BTC 2025 H2: 26 shared scored events, only 2 calm | Logistic and XGBoost did not beat trailing frequency on those shared cases | Stable probability estimates, new holdout or trading P&L |
| Price and cost ledgers | Traceable 30-minute open-to-open price proxies and missingness | Executions, market impact or stable profitability |

Current scope is **single-coin**, with separate up/down diagnostics; the
long-only Workbench models only down-breaks. Earlier cross-sectional
experiments below are archived, not active signals.

## Local development

Use Python 3.12 and uv 0.13.13 with the committed dependency lock:

```bash
uv sync --locked --extra dev
uv run --no-sync pytest -q
```

See [ML Workbench](docs/ML_WORKBENCH.md) for the optional training environment.
The Linux x86-64 profile uses XGBoost's CPU-only distribution (model imports
are unchanged). A lock makes environments repeatable; it does not establish
independent market validation.

## Archived funding study and related audits

**Data-integrity qualification:** a later audit found five unverified funding
gaps on 2026-06-24 (AXS, ENJ, KAVA, ZIL, ZRX). Official API cross-checks timed
out. All 2026 figures below are now provisional archive replays, not verified
complete cash-flow results. The default evaluator refuses to proceed until the
gaps are resolved. Existing frozen snapshots are retained for auditability.

One earlier candidate was **seven-day funding-rate ranking**: long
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
Margin/liquidation, calibrated market impact and a cash-yield benchmark remain
unmodeled. The fixed asset list still has selection/survivorship limitations.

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
  archives or nonzero volume with verified exchange trading status. Status
  observations require explicit time zones; conflicting records at the latest
  observation time exclude the instrument rather than letting row order decide.
- Automated accounting, timing and attribution tests; GitHub Actions CI.

## Installation and verification

Python 3.10+; run from the project root.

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

## Factor Lab and rebound research

The [December 12 public research archive](docs/research/2026-12-12/README.md)
is the index for single-coin research, the offline dashboard example,
reproducibility archives, and earlier negative findings. It is research only.

The [single-coin shock replay](docs/SINGLE_COIN_SHOCK.md) is an independent
research path for sudden moves after a calm range. It makes no cross-sectional
ranking and does not place orders.

[Factor Lab V1](docs/FACTOR_LAB.md) catalogs 25 explicitly defined features and
adds a same-time rank-correlation audit plus purged rolling comparison of
equal weights, Ridge and XGBoost. The [2024 rebound pilot](docs/REBOUND_PILOT.md)
tested the lower wick and two selling-absorption proxies on 49 matched
historical decisions. None cleared the cost and incremental gates. The CLV
absorption proxy was directionally interesting before costs but not a validated
factor. The small retrospective ML comparison found no case for preferring
XGBoost over equal weights. A separate [OI interaction pilot](docs/REBOUND_OI_PILOT.md)
compares main effects against an interaction on common dated inputs. Funding
remains a control for this programme.

[2026-12-10 research update](docs/FACTOR_SCREEN_20261210.md) records the
cross-year results, why the 52-week-high screen failed, and new point-in-time
universe and liquidation-data evidence. No candidate passed the stability gate.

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
