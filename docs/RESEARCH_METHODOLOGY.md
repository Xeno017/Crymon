# Research methodology

## The actual question

Can public market microstructure and price/volume information rank liquid
crypto assets by their next 1–24 hour returns after realistic execution and
cost assumptions?

The project is intentionally cross-sectional. Predicting which asset should
outperform is a more defensible target than predicting the absolute direction
of the entire crypto market from a small set of technical indicators.

## What makes this project different

The differentiator is not the number of indicators. It is the research
discipline and the crypto-specific hypotheses:

1. **Point-in-time execution:** signals use information through close(t), but
   positions begin at open(t+1). Same-close fills are forbidden.
2. **Market-risk removal:** BTC-beta-residual momentum tests whether an asset's
   own move matters after stripping out the common crypto market component.
3. **Order-flow pressure:** taker-buy quote volume estimates aggressive buying,
   smoothed over time instead of using a single noisy bar.
4. **Conditional reversal:** reversal is tested specifically after abnormal
   volume, when forced liquidations or attention shocks are more plausible.
5. **Overlapping-return inference:** Newey-West statistics are used because
   consecutive multi-hour forward returns overlap.
6. **Capacity awareness:** later portfolio tests must include turnover,
   fees, slippage, funding, and a participation cap based on traded volume.

## Dataset policy

Raw Binance archives are immutable local cache inputs and are not committed to
Git. A manifest records every requested symbol/month and whether it was
available. Missing pre-listing history is preserved as missing; it is never
backfilled.

The 50-symbol configuration is a development universe, not yet a claim of a
survivorship-bias-free universe. A publication-quality result must either:

- reconstruct a point-in-time eligible universe from all available USDT pairs;
  or
- clearly label the fixed-universe result as conditional on surviving assets.

## Frozen research splits

- Development: through 2024-06-30
- Validation: 2024-07-01 through 2024-12-31
- Original test: 2025-01-01 through 2025-12-31; consumed on 2026-12-02
- New frozen funding-only test: 2026-01-01 through 2026-11-29; consumed on
  2026-12-03. Rules were frozen in `config/funding_holdout_2026.json` before
  downloading this sample. The statistical acceptance condition failed.

Factor definitions and sign choices may be changed using development data.
Model/hyperparameter selection may use validation data. The test period is run
once for the final report. If the test result drives a redesign, it becomes
research data and a new future test period is required.

## Evidence required before calling a signal useful

A factor is a candidate only if it has:

- stable Rank IC sign across subperiods and market regimes;
- acceptable Newey-West significance, not just a large pooled correlation;
- monotonic return spread across ranked portfolios;
- performance across multiple reasonable formation/holding horizons;
- incremental value after controlling for existing factors;
- positive net performance after conservative trading costs;
- no dependence on one asset or one short event window.

No single threshold proves alpha. These checks reduce the chance that a result
is a product of noise, leakage, survivorship bias, or repeated testing.

## Historical limitations at version 0.1

- The checked-in example report uses only five assets and one month.
- Spot data does not yet include perpetual funding or open interest.
- The current BTC beta estimate is rolling and backward-looking but has not yet
  been stress-tested across regime changes.
- Portfolio construction, cost model, and walk-forward model comparison remain
  to be implemented.

## Current derivatives accounting

The 2026 sample has five unresolved event gaps detected by checking adjacent
declared settlement intervals, beyond the previous twelve-hour freshness
check. Source integrity must pass separately from statistical acceptance.
The default evaluator rejects these gaps; explicit provisional replays do not
constitute complete cash-flow evidence.

The newer derivatives study includes actual settled funding and futures
execution prices. Funding changes NAV but not contract quantity. Funding
events are assigned to half-open holding windows using millisecond timestamps.
Event mark prices are approximated by hourly mark opens. Verified official daily
archives repair missing event marks without overwriting monthly observations.
Margin liquidation, order-book capacity and cash opportunity costs are still
not modeled. Current results are in `docs/results/` and the research ledger.
