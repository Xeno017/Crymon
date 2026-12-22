# 2024–2026 extreme altcoin paths and rebound hypothesis

**Status:** exploratory, retrospective. No manipulation label, untouched
holdout, liquidation-confirmed factor or investment recommendation.

## Data and the meaning of “100x”

The 2024 screen rehashed 3,599 official Binance USD-M hourly archives covering
384 historical contract names. Of those, 366 had at least seven days of
positive daily closes and at least $100,000 futures quote turnover per day.
The measured label is the maximum *later daily close / earlier daily close*
after that seven-day activity gate. It is a hindsight path statistic, not a
return available to a trader entering at the low.

Under this definition, **zero 2024 futures contracts reached 100x** and
eight reached 10x. The leaders were 1000PEPE (29.83x), WIF (24.00x), OM
(19.92x) and REEF (16.22x). The [full screen](results/altcoin_2024_runup_screen.csv)
includes every qualifying name, not just winners.

A separately disclosed, retrospectively chosen 26-contract case sample adds
598 verified 2025–2026 daily archives and 598 verified hourly archives. The
2024–2026 path maximum was OM 39.64x, followed by 1000PEPE 29.83x, WIF
24.00x and REEF 16.22x. None crossed 100x *after the futures activity gate*.
Among its top ten paths, nine fell at least 30% from the hindsight peak within
30 days, five at least 50%. This peak-conditioned crash statistic is not a
forecast. See [case paths](results/altcoin_2024_2026_case_paths.csv),
[sample definition](../config/altcoin_case_study.json) and
[source protocol](results/altcoin_2024_2026_case_protocol.json).

For reproducible dashboard exploration, the repository includes a compressed
5,062-row rebound event table and 18 small OHLCV chart windows built from the
same local research panel. Their SHA-256 values and selection method are
recorded in [the dashboard sample manifest](results/dashboard_sample_manifest.json).
The complete hourly archives and full panel remain local.

These findings do **not** disprove 100x launch-to-peak moves on decentralized
exchanges: futures archives begin at listing and cannot measure earlier token
trades. A separate on-chain study must identify each token by mint/contract
address and pool, include dead launches, define a liquidity-qualified entry
price and audit executable exit depth. The [Binance archive specification](https://github.com/binance/binance-public-data)
describes the futures source used here. [CoinGecko's on-chain API guide](https://www.coingecko.com/learn/coingecko-api-troubleshooting-guide-and-solutions)
documents the historical-access boundary for DEX pool OHLCV. Academic work
finds sharp price, volume and volatility changes in *identified* crypto
pump-and-dump episodes, but those characteristics alone do not prove that any
contract in this sample was manipulated ([JFQA study](https://doi.org/10.1017/S0022109025000201)).

One independent [Pump.fun launch census](https://pumpdata.fun/research/pump-fun-deployers-2x-10x-100x)
reports 455 of 13,378,522 measured launches reaching a 100x *peak market cap*
relative to minute five within 24 hours. This is the data provider's reported
count, not a Crymon-reproduced estimate. Its 100x definition uses a single
peak trade, can include trading by the deployer's own wallets, and says nothing
about the size executable at that price. This distinct denominator and entry
point explain why the observation is compatible with zero post-futures-listing
100x paths in our screen; it supplies no evidence of a tradable 100x strategy.

## Fixed rebound event rule across more assets and years

The earlier rule remains unchanged: positive prior 24-hour trend; current
hour down at least 2.5 times prior 168-hour hourly volatility; current quote
turnover at least twice the previous 24-hour median; first event per coin after
a 24-hour cooldown. Enter at the next hour's open proxy and measure the next
24 hours. Five controls per event come from the same coin, month and trend
direction with high volume but no adverse shock, matched on past volatility,
trend strength and BTC prior return. The original 50 and outside 26 are
reported separately. All 2024–2026 dates are reused history, not a fresh test.

| Cohort | Year | Matched uptrend dips | 24h event return | Event minus control | 14-day block interval |
|---|---:|---:|---:|---:|---:|
| Original 50 | 2024 | 755 | +1.48% | +0.92 pp | -1.19 to +3.20 pp |
| Original 50 | 2025 | 621 | -0.57% | -0.74 pp | -2.56 to +0.81 pp |
| Original 50 | 2026 Jan–Nov | 658 | -0.13% | -0.11 pp | -1.11 to +0.84 pp |
| Outside 26 | 2024 | 169 | +1.60% | +0.40 pp | -2.47 to +3.47 pp |
| Outside 26 | 2025 | 344 | -0.58% | +0.40 pp | -1.69 to +2.29 pp |
| Outside 26 | 2026 Jan–Nov | 373 | +0.10% | +0.41 pp | -0.80 to +1.73 pp |

The simple price-only rebound rule is **not stable**. The 2024 fixed-50 mean
does not persist in 2025. BTC-unit-adjusted results and the full downtrend
spike falsification arm are in the [summary](results/rebound_expansion_summary.csv)
and [protocol](results/rebound_expansion_protocol.json). Matched controls can
be reused, have imperfect covariate overlap, and do not establish causality.
No funding, fees, spread, impact or liquidation labels are included here.

## Finite pattern diagnostics and decisions

The event set was held fixed while checking five mechanisms: (1) sweep below
the previous 24-hour low and close back above it; (2) shock-hour close in the
upper half of its range; (3) prior 30-day price at least 2x its trailing low;
(4) coin strength relative to BTC in the prior 24 hours; and (5) positive BTC
prior 24-hour return. These are **post-screen** diagnostics and are not
multiple-test-adjusted.

The sweep/reclaim group in the original 50 had +3.51 pp matched excess in
2024 (43 events), but only nine events in 2025 and -3.87 pp in 2026 (28
events, interval crossing zero). The high-close group similarly had +3.22 pp
in 2024 (28 events), only five in 2025, and -5.83 pp in 2026 (36 events,
interval crossing zero). Prior 2x run-up and relative strength splits also
lacked a reliable cross-year pattern. These attractive 2024 cells are **not
promoted to factors**. See every subgroup and its sample size in the
[pattern diagnostics](results/rebound_pattern_diagnostics.csv).

The next discriminating experiment needs actual timestamped forced-sell
liquidation observations, open interest and order-book depth, with missing
stream intervals treated as abstentions. Compare price-only shocks with
liquidation-conditioned shocks on the *same* future dates and coins, after
funding and execution costs. The prospective rule and thresholds must be
frozen before collecting those outcomes.
