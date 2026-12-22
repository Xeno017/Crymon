# Factor Library V1

The executable definitions live in `src/crypto_alpha/factor_library.py` and `src/crypto_alpha/factors.py`. Factor Lab displays the same catalog. Every score is computed from an hourly bar after it closes; forward targets begin at the next hourly open. The library records hypotheses and computation rules, not verified alpha.

## Rebound research priorities

The first six added candidates are `lower_wick_ratio`, `close_location_value`, `failed_breakdown`, `selling_absorption`, `volatility_compression`, and `average_trade_size`. `failed_breakdown` compares the current low and close with the *previous* 24 hour low. `selling_absorption` requires aggressive sell share, a lower wick and unusual quote turnover on the same completed bar. This is a proxy for price rejection under sell pressure, not a direct liquidation or order book observation. Zero range or zero turnover produces a missing score. Missing OHLC or trade count also produces missing scores rather than fabricated values.

## Evaluation gate

Use the verified 2023–2026 USDT perpetual bar universe only after the archive and bar audits finish. Freeze contract existence and liquidity eligibility at each decision time. Evaluate each candidate against forward open to open returns at 4 and 24 hours. Report coverage, daily cross sectional Rank IC, block bootstrap interval, year by year effects, turnover and cost sensitivity. For rebound events, compare with matched non events by asset, time and volatility regime, then test whether absorption adds information beyond shock size and volume. Avoid tuning a threshold on the same period used for confirmation. A factor moves from candidate to research supported only after a dated, reproducible experiment; trading status requires a fresh forward sample and execution checks.

Existing `horizon_ic.csv` and other research outputs use different signal definitions and historical splits. They are deliberately not mapped into the new catalog as evidence. Logistic regression is the next transparent benchmark; XGBoost should be compared only on the same point in time feature matrix and chronological splits, with ablations and no repeated holdout selection. Neither is currently a validated signal.

## First empirical screen (reused 2023–2024 history)

`docs/results/new_factor_families.csv` now includes two extra candidates under the existing 15 asset, daily UTC00, next open protocol. In the July–December 2024 validation split, `failed_breakdown_24h` had 49 usable cross sections and Rank IC −0.047 (14 day bootstrap interval −0.102 to 0.004). `selling_absorption` had 162 usable cross sections and Rank IC 0.003 (interval −0.028 to 0.034). At 30 bps one way costs, their simulated cumulative returns were −9.5% and −4.6%. Neither passes the directional screen. The failed breakdown indicator is sparse; its IC is conditional on cross sections with rank variation and needs an event based matched design before interpretation. This is reused history, not a fresh holdout. No portfolio signal is approved from these findings.

## Data boundaries

Binance hourly kline taker buy fields permit an aggressive flow proxy. They do not reveal actual liquidations, top of book spreads, depth, DEX holder concentration or token supply unlocks. Those fields require separate sources and explicit availability timestamps. The historical USDT contract archive inventory is broader than the audited, investable universe; a listed archive alone does not establish a tradable contract at every hour.
