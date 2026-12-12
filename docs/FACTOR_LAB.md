# Crymon Factor Lab V1

The [registry](../config/factor_registry.json) indexes 25 explicitly defined
features across seven families. It covers the original core panel and selected
research-script factors, plus five pilot features. It is not an exhaustive
archive and does not imply tradable alpha. Entries record formula, required
source fields, lookback, availability, implementation, decision and supporting
evidence. A null evidence field means this entry does not assert a tested result.
An EWM window is its span, not a hard cutoff. Funding and basis are control or
explanatory features in the rebound programme, not a new carry strategy.

See the [December 10 research update](FACTOR_SCREEN_20261210.md) for frozen
weekly screens, research-only risk results and the liquidation data audit.

From the repository root, after the normal editable install:

```bash
python src/factor_lab.py catalog --family reversal
python src/factor_lab.py catalog --id selling_absorption_clv
python src/factor_lab.py correlations --panel panel.parquet \
  --factors reversal_4h mom_4h --min-assets 5
```

Correlation input has one timezone-aware `timestamp` / `symbol` per row, plus
the already calculated registered factor columns. The tool performs no fill or
portfolio construction. It estimates per-timestamp Spearman scores on pairwise
matched assets, then averages across valid timestamps and reports coverage.
It is not a feature selection or causal inference result.

## Single-coin event replay

`shock-replay` reads an audited one-symbol 1-minute dataset and returns the
calm-to-break time-series event ledger. It is deliberately separate from
`correlations` and has no ranking or execution. `shock-outcomes` reports replayed price responses and
hypothetical costs without changing those signals. `shock-dashboard` exports
an offline, filterable view of the same ledger. See the
[single-coin replay and outcome contract](SINGLE_COIN_SHOCK.md).

## Model A: tightly scoped rebound comparison

```bash
python -m pip install -e ".[research-ml]"
python src/research_rebound_pilot.py
python src/research_rebound_models.py --panel outputs/rebound_pilot/model_panel.csv
```

The target is the 24h open-to-open **price** return after a one-hour execution
delay. No funding, financing, liquidation, spread, or capacity is assumed
observed. The pilot screens downside events on a fixed survivor-selected 12-name
universe. At each decision, the three registered features are converted to
cross-sectional percentile ranks. Compare simple reversal, equal weighting,
fixed Ridge, and a shallow XGBoost regressor. Early stopping sees only the
internal validation rows. The UTC-day splitter uses rolling 20/8/7 eligible
decision-date windows and removes any training or validation row with label end
at or after the next split's first decision. Later folds may learn from
earlier decisions only after their outcomes are available. No random splits,
hyperparameter search, or model selection on test performance was performed.

Three disjoint evaluation folds yielded **21 decision dates and 202 coin-days**
on reused 2024 history. A no-signal day has no price spread or turnover; its
Rank IC is undefined. Trading cost stress assumes complete exit and entry
(10/30 bps one-way); these figures are not net executable returns.

| Model | Mean Rank IC | Gross price bps/day | After 10 bps one-way | After 30 bps one-way |
|---|---:|---:|---:|---:|
| 4h reversal | -0.0898 | -17.11 | -37.11 | -77.11 |
| Equal weights | +0.0786 | +2.96 | -17.04 | -57.04 |
| Ridge | +0.0611 | -0.60 | -20.60 | -60.60 |
| XGBoost | +0.0807 (20 decisions) | -1.14 | -20.19 | -58.28 |

No model passes even the smaller cost assumption; XGBoost does not improve
gross or stressed price spread over equal weighting. Its slight Rank IC edge
is not a discovery. This is a retrospective engineering and falsification
exercise, not an untouched holdout or an investment recommendation. See
[rebound pilot](REBOUND_PILOT.md) for the separate factor-level comparisons.
Reproduction: Python 3.12, pandas 3.1.2, scikit-learn 1.10.0 and XGBoost CPU
3.4.1. The model panel SHA-256 is
`1c3cc72dc58dd352f4d8c63663a76f4557525ef3d9c80c0700b2a2b884ea7d06`.

## Research priorities

1. **Selling absorption × OI flush.** Test whether the CLV proxy adds value
   when OI contracts during an adverse price move. Use contract-count or
   base-unit OI, not USD notional that mechanically falls with price. Compare
   reversal, each main effect and the interaction on the exact same dates and
   assets, with delayed OI publication assumptions. See the [first OI interaction
   pilot](REBOUND_OI_PILOT.md) for the fixed protocol and its outcome.
2. **Historical breadth and exits before performance claims.** Require
   timestamped listing/trading/delisting evidence and executable exits before
   using the expanded historical universe; asset archives alone are not proof.
   Group extreme-asset comparisons by evidence known at decision time, not
   by ex-post winners.
3. **Different mechanisms, then modeling.** Compare BTC-residual reversal,
   lagged liquidity shock/recovery, and volatility compression × relative
   strength. Freeze formulas and simple controls. Study feature-family
   ablations on wider common samples, then keep truly forward observations
   untouched. Do not deploy a dashboard trading signal or choose a more
   complex model before earning this evidence. Defer broad cross-sectional
   Model B, L2, and on-chain work until their provenance and timing are sound.
