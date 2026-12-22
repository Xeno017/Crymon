# Crymon multi-strategy research framework

**Purpose:** study independent return mechanisms under a shared time, universe,
validation, portfolio and execution contract. Registration does not imply alpha.
The [current research ledger](RESEARCH_LEDGER.md) remains the record of failures
and consumed historical windows.

## Implemented interfaces

| Layer | Current implementation | Gate |
|---|---|---|
| Data and universe | Hourly research panel; archive checks; `daily_universe` requires contemporaneous status evidence | Missing status means ineligible |
| Factor families | `strategy_registry.FAMILIES`, `family_availability`, `family_scores` | Missing sources remain missing; no synthetic zeroes |
| Validation | Rank IC/Newey–West; `make_folds` and `split_fold` | Forward labels purged before later test; receipt after decision rejected |
| Strategy/portfolio | `allocate_family_scores` | Only explicitly approved families and eligible assets; family budgets, gross and asset caps |
| Execution/risk | Existing hourly replay, partial fills, costs, funding cash flows and margin screen | Bar approximation; no live orders |
| Monitoring | Existing receipt-gated prospective funding snapshot | Not yet a multi-family live monitor |

The five family contracts are momentum (24h–28d), rebound (1h–72h), order
flow (1h–24h), carry (8h–30d), and extreme altcoin (1h–180d). Each is a
**candidate**, with its own required features. Scores are simple within-time
ranks for exploration. Their equal-feature averaging is an interface baseline,
not a trained model or a recommended trading rule.

| Family | Already usable for research | Missing for stronger claims |
|---|---|---|
| Momentum | Price momentum and BTC residual momentum | Independent forward test and cost-aware portfolio |
| Rebound | Price/volume shock, matched controls, failed cross-year diagnostics | Verified liquidation labels and executable liquidity |
| Order flow | Hourly taker imbalance and historical analyses | Incremental return evidence after market and liquidity controls |
| Carry | Settled funding research and execution benchmark | Resolve funding gaps; independent prospective validation |
| Extreme altcoin | Historical futures path and tail-risk screen | Mint/pool-resolved DEX history, dead launches, holder and exit-depth data |

`allocate_family_scores` deliberately requires a separate approval map and
point-in-time eligibility table. It does not auto-approve a family because it
has code, a positive IC or a favorable historical backtest. Family budgets
not present at a timestamp stay unused. This prevents missing data from
silently increasing exposure to the remaining families. The allocator returns
targets, which must still pass the existing execution and risk simulation.

The first optional statistical benchmark has now been run on the rebound
events: a seven-feature logistic probability model trained on 2024. Its
[transfer study](REBOUND_PROBABILITY_TRANSFER.md) shows worse 2025–2026
calibration and no stable high-score excess. It is rejected as a trading signal.

## Validation contract

1. Record source timestamps and receipt timestamps. Form factors only from
   completed, observed data; targets start at the next open.
2. Freeze a hypothesis, universe policy, horizon and cost assumptions before
   treating a new period as a test. Reused 2024–2026 windows are exploratory.
3. Use forward calendar folds with a gap at least as long as the label horizon;
   add embargo for operational delays. Group by time across all symbols.
4. Report all five families, missing coverage, event counts, IC, confidence
   intervals, turnover and net executable returns. Preserve failed variants.
5. Add logistic or regularized linear models only as **optional benchmarks**
   after feature coverage and independent labels exist. Compare calibration,
   Brier/log loss and net portfolio outcomes against the transparent baseline.
   Tree models need a separate improvement claim and a fresh validation gate.

## Boundaries

This is the working architecture, not five finished strategies. There is no
validated multi-strategy portfolio, DEX execution model, calibrated liquidation
factor, cross-family prospective monitor or production trading router. A family
should enter the approval map only after its own frozen research and cost gate.
