# Research findings — version 0.2

Run date: 2026-12-02

## Data

- 20 configured Binance USDT spot pairs
- Hourly observations from 2023-01 through 2025-12
- 720 requested symbol-month archives
- ARBUSDT correctly unavailable before its March 2023 listing
- Signals formed at close(t), execution assumed at open(t+1)

The universe is liquidity-filtered point in time inside a fixed 20-asset list.
It is not yet fully free of survivor selection.

## Stable cross-sectional effects

At the four-hour forward horizon, short-term reversal retained the same sign
across all frozen periods:

| Split | Mean Rank IC | Newey-West t-stat |
|---|---:|---:|
| Development | 0.0408 | 11.39 |
| Validation | 0.0297 | 4.69 |
| Test | 0.0201 | 4.04 |

Realized volatility also had a stable negative Rank IC:

| Split | Mean Rank IC | Newey-West t-stat |
|---|---:|---:|
| Development | -0.0425 | -8.01 |
| Validation | -0.0458 | -5.01 |
| Test | -0.0436 | -5.99 |

The interpretation is relative, not directional: recent underperformers and
lower-volatility assets tended to outperform their peers over the next four
hours in this fixed universe.

## What did not survive

Volume surprise looked promising in the original five-asset, one-month smoke
test. It did not retain useful four-hour Rank IC in the multi-year sample. This
is a concrete example of why short samples are not accepted as evidence.

Taker pressure was weak and inconsistent. BTC-residual momentum was generally
negative, indicating reversal rather than continuation, but it did not provide
a clear reason to prefer it over simpler reversal signals.

## Portfolio test and falsification

The first portfolio combined four-hour reversal and low volatility, selected
the 15 most liquid assets at each rebalance, and held equal-weight long and
short tails. Costs were set to 10 basis points one way.

The four-hour strategy averaged roughly 2.51 times gross turnover each
rebalance. Trading costs overwhelmed the signal. A daily version reduced the
number of rebalances but still averaged roughly 2.6 times turnover and failed
in validation before costs. Neither strategy qualifies as investable.

This is not a failed project result. It falsifies the naive conversion from IC
to a tradable extreme-rank portfolio and identifies turnover as the central
engineering problem.

## Test-set governance

The 2025 test period was inspected on 2026-12-02 and is now consumed. It must
not be described as untouched in future strategy iterations. Further portfolio
design should use development/validation data and reserve a later period (for
example, 2026 data when complete) for a new final test.

## Next hypotheses

The next version should test, using development and validation only:

1. rank-buffered entry and exit to reduce unnecessary constituent changes;
2. exponentially smoothed scores and partial position adjustment;
3. explicit turnover penalties in portfolio optimization;
4. event-triggered reversal after sufficiently large cross-sectional shocks;
5. perpetual futures funding and borrow feasibility for the short leg;
6. capacity limits based on a conservative fraction of hourly quote volume.

The acceptance criterion is positive validation performance after costs and
stability under multiple plausible cost assumptions—not a higher gross Sharpe.
