# Crymon research case study

**Empirical Cryptocurrency Asset Pricing and Systematic Trading Research Framework**  
Status: research infrastructure and paper execution; no validated profitable
strategy or live order routing.

## Research question

Can cross-sectional cryptocurrency signals survive data-quality checks,
statistical testing, portfolio costs and executable-order constraints?
Crymon studies an original fixed 50-asset Binance USDT panel. The panel is a
conditional research universe; it is not survivorship-bias-free.

## 01 · Factor research

The main current research question is whether an abrupt adverse move inside
an existing trend predicts a rebound or instead a regime break. A fixed
price/volume shock rule has now been evaluated in the original 50 assets and
26 additional speculative futures contracts across 2024–2026. The matched
24-hour rebound excess did not persist: original-50 means were +0.92 pp in
2024, -0.74 pp in 2025 and -0.11 pp in 2026 Jan–Nov, all with block intervals
crossing zero. Five finite morphology and market-state diagnostics also failed
to establish a stable cross-year factor. [Full altcoin and rebound study](ALTCOIN_REBOUND_STUDY.md).

The funding benchmark ranks assets by seven days of **already-settled,
interval-normalized funding**: lower funding receives a higher long score and
higher funding a short score. Price, order-flow, open-interest, premium and
shakeout hypotheses are retained as comparisons, including failures.

The funding rank earned +2.93% in development (2023-02 to 2024-06) and +19.45%
in a reused 2024-07 to 2024-12 validation at modeled 10 bp one-way costs.
The consumed 2026 test showed a provisional +16.29%, but **failed its frozen
statistical acceptance**: Newey–West t=1.118 and the block-bootstrap interval
crossed zero. Five 2026 funding-event gaps remain unverified. These numbers
are historical diagnostics, not a proven alpha estimate.

Premium dislocation reversion returned -14.48% in development and -0.22% in
reused validation at 10 bp one-way costs; the hypothesis was rejected rather
than retuned. The price-only uptrend-dip shakeout proxy showed positive 2023
matched excess, while its 2024 14-day block interval crossed zero, including
after a unit-BTC adjustment. No historical liquidation label verifies its
proposed mechanism. See [research decisions](RESEARCH_LEDGER.md),
[premium results](results/premium_dislocation.csv) and
[shakeout audit](results/shakeout_matched_robustness.csv).

## 02 · Portfolio research

The funding candidate uses daily partial adjustment, target gross exposure
one and target net exposure zero. Accounting separates price return, funding
cash flow and transaction fees. The study reports Sharpe, drawdown, turnover,
per-coin attribution, cost sensitivity and concentration. At 30 bp one-way
cost, the provisional 2026 return falls to +6.98% and development is negative.
At a modeled $1 million scale, 14.03% of daily rebalance orders exceed 1% of
the previous hour's quote volume. The assumed flat fee therefore does not
establish trading capacity. See the [funding report](results/funding_research_report.html)
and [methodology](RESEARCH_METHODOLOGY.md).

## 03 · Execution simulation

The [hourly ledger](../src/crypto_alpha/execution.py) carries pending orders,
limits fills by prior and realized hourly volume, books funding on pre-fill
units, charges fees and optional spread/impact stress, and discloses residual
positions. The [margin screen](../src/crypto_alpha/margin.py) stops a path
when adverse intrabar extremes breach a hypothetical maintenance threshold;
it does not invent a forced execution price. Hourly VWAP and simultaneous
adverse extremes are stress approximations. Historical order-book depth,
calibrated impact, exchange margin tiers and latency remain research gaps.

## 04 · Research conclusion and next test

The strongest finding is methodological: a positive historical return is
insufficient when funding source gaps, survivor selection, statistical
uncertainty and execution capacity remain unresolved. A retrospective scan
found 261 data-active contract names on 2024-06-01, including 211 outside the
fixed 50, but no historical exchange-status evidence to authorize them as
tradable. The expanded universe has **not** been used to recompute returns.

The next independent evaluation requires a frozen rule, verified historical
contract status and exits, resolved funding events, and sustained prospective
captures with paper-order records. The existing 2025 and 2026 samples have
already been consumed and cannot become fresh holdouts again. The
[research ledger](RESEARCH_LEDGER.md) records the full decision trail.

## Reproduction boundary

The repository contains source code, tests, protocols, compact result
snapshots and an exact dependency lock. Raw exchange archives are excluded
from Git because of size; download and integrity steps are documented in the
[README](../README.md). GitHub CI checks the code and synthetic accounting
tests. Reproducing every historical result also requires downloading and
verifying the source archives; CI does not rerun the full market-data study.
