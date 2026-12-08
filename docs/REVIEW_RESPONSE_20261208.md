# Review response, 2026-12-08

The external review identified CI failure, survivor selection, bar-level
execution optimism, prospective-operation gaps, and reproducibility work.
This record separates implemented changes from remaining research gates.

## Implemented in this iteration

1. Removed unused imports and corrected test imports. Local Ruff passes;
   56 offline tests pass. GitHub Actions has not yet been rerun on this revision.
2. Added optional full bid/ask spread and square-root participation impact
   stress to the hourly execution replay. The impact proxy uses the prior
   completed bar's absolute open-to-close log move as volatility. Each fill
   records adverse basis points and actual execution price. The cash ledger
   reports slippage separately from mid-price P&L, funding and fees. Zero
   parameters retain the prior baseline. No coefficient is claimed calibrated.
3. Added a point-in-time universe eligibility gate. Past 168 completed hours
   must have positive quote turnover and valid close prices. A trading-status
   record observed before the decision and at most 24 hours old must say
   `TRADING`. Future or stale records cannot authorize a trade. The top 40
   liquidity rank applies only after both gates.
4. Rehashed all local source archives used for two historical decisions and
   saved per-instrument audit tables. At 2024-06-01 01:00 UTC, 261 of 384
   instrument names pass the data-only gate, 211 outside the fixed 50. At
   2024-12-01 01:00 UTC, 318 pass, 268 outside the fixed 50. Historical
   trading-status records were unavailable, so eligible-for-trading count is
   zero in both snapshots. These are archive observations, not a new backtest.

## Remaining gates

- Obtain and verify historical contract status and delisting/migration events;
  define an executable exit and liquidation policy before expanding returns.
- Calibrate spreads and impact using timestamped order-book/trade evidence.
  Add maker/taker tiers, latency, margin and maintenance liquidation.
- Resolve five 2026 funding-event gaps before any strict holdout result.
- Operate the prospective capture and paper-order ledger over the frozen
  protocol's 180 decision days, then assess the predeclared criteria.
- Lock dependencies, record commit/config/data hashes, and verify clean-environment
  reproduction and GitHub CI after publication.

The original fixed-50 returns remain conditional on those 50 survivors. The
two new universe tables do not establish an unbiased investment result.
