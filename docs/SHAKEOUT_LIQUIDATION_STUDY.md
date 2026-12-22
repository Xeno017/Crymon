# Shakeout and liquidation hypothesis

Research status: historical price/volume proxy completed on reused 2023–2024 data; **no historical liquidation observations were available**. The proposed liquidation-conditioned factor is untested and must collect prospective data. This document does not authorize live trading.

## Mechanism and competing explanations

A pre-existing uptrend can suffer a rapid adverse move as leveraged longs are forcibly sold; if that flow exhausts, the price may resume upward. The mirror case is a downtrend with a forced short-covering spike. The same observed move can instead mark a real regime change, so the test has to compare continuation and reversal, rather than assume that every wick is a shakeout.

Forced liquidation is an economically plausible source of urgent flow: a [BitMEX liquidation study](https://arxiv.org/abs/2102.04591) reports substantial forced liquidation and aggressive execution. Research on [crypto order flow and returns](https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2025-Greece/papers/OrderFlowpaper.pdf) supports testing whether unusually large signed flow contains information, without proving this exact signal. A [study of seven BTC cascades](https://arxiv.org/abs/2607.27070) emphasizes event heterogeneity, so one spectacular episode should not define the rule.

## What Binance actually exposes

The [official USD-M all-market liquidation stream](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-futures/api/ws-streams/market) emits **only the largest liquidation order per symbol in each 1,000 ms window**. It is a sampled snapshot, not exhaustive market liquidation volume. The stream now merges USD-M and COIN-M; filter `st == 1`. Record exchange event time `E`, order trade time `T`, actual local receipt time, symbol `s`, order side `S`, filled quantity `z`, average price `ap`, raw response and connection gaps. `SELL` is consistent with forced closing of a long; `BUY` with forced closing of a short, but this position-side interpretation is an inference from the order direction. Do not sum sampled `z * ap` and call it total liquidations. Binance's [public-data issue on historical liquidation files](https://github.com/binance/binance-public-data/issues/420) documents historical availability problems; we have not found a complete, verifiable 2023–2024 force-order archive for the 50 assets.

## Fixed historical price-only proxy

For each asset and completed hour `t`, take the sign of the prior 24-hour close return, ending at `t-1`. Require its absolute size to exceed one prior 168-hour volatility scaled by `sqrt(24)`. Call hour `t` an adverse shock if its close return opposes that sign by at least 2.5 times the *prior* hourly volatility and its futures quote volume is at least twice the previous 24-hour median. Keep only the first event per asset after a 24-hour cooldown. Enter at the next hourly open proxy; also report a one-hour delayed entry. Outcomes are original-trend-signed 4-hour and 24-hour futures price returns, before funding and fees. This uses hourly closes, so it misses fast intrabar wicks. Source code: `src/research_shakeout_proxy.py`.

| Event | 4h event mean | 24h event mean | 24h excess vs matched high-volume trend hours | 24h favorable share |
|---|---:|---:|---:|---:|
| Uptrend dip | +0.42% | +1.45% | +1.19 percentage points | 59.3% |
| Downtrend spike | -0.17% | -1.22% | -0.77 percentage points | 40.2% |

The 24-hour uptrend-dip result uses 1,711 event observations across 50 assets. The comparison matches the same asset, calendar month and prior-trend direction, with at least 2× quote volume but **without** the adverse shock. It does not match volatility state, contemporaneous market regime inside the month, or order-book conditions. Events across assets can cluster on the same day; these are not independent trades. The one-hour delayed 24-hour mean was +1.41%, before costs.

For uptrend dips, the matched 24-hour excess was +1.40 percentage points in 2023 and +0.92 in 2024. Resampling the 12 monthly means gave a positive interval for 2023 (+0.46 to +1.88 percentage points), but the 2024 interval crossed zero (-0.62 to +2.21). Removing each year's three largest positive contributor coins after observing results left +1.25 and +0.76 percentage points, respectively; this is a concentration sensitivity check, not a selected strategy. Downtrend spikes did not show the mirror effect. The asymmetry is part of the finding, not a reason to invent a short signal.

## Prospective liquidation-conditioned test

Keep the historical proxy unchanged as the control. After 30 days of uninterrupted, receipt-time-stamped stream collection, test a single additional condition: within the completed shock hour, observed `SELL` force-order snapshot notional divided by independently observed futures trade quote notional is above its own trailing 30-day 90th percentile for that coin and time-of-day bucket. This is an **observed-snapshot intensity**, not total liquidation volume. Require OI to fall over the same completed hour under a separately audited availability lag; an OI fall is not proof of liquidation. A missing WebSocket interval, late receipt or incomplete hourly bar means abstention, never a zero-liquidation observation. The mirror `BUY` condition is reported as a falsification arm, with no automatic short trade.

Compare shock-only and shock-plus-observed-liquidation on identical dates/assets for 4h and 24h outcomes, with a one-hour execution delay, actual funding, 10/30 bp one-way fees, spread stress, month/coin concentration, and 14-day calendar-block uncertainty. Freeze formula and threshold before first prospective observation. Do not promote a factor unless the incremental result is positive across at least 180 prospective daily decisions and survives cost, capacity and missing-stream checks. The historical proxy is a promising lead for *uptrend dips only*; it is not evidence that liquidation data add predictive value.

Evidence snapshots: [event summary](results/shakeout_proxy_summary.csv), [year and month robustness](results/shakeout_proxy_robustness.csv), [protocol](results/shakeout_proxy_protocol.json). Full event rows are generated locally under ignored `outputs/`.

## Post-screen matched audit, 2026-12-08

The original event rule was held fixed. As a further *descriptive* check on
the reused 2023–2024 sample, each uptrend-dip event was compared with five
same-coin, same-month positive-trend, high-volume hours nearest in prior
168-hour volatility, prior 24-hour trend strength and BTC prior 24-hour
return. Candidate control hours within 24 hours of any adverse shock for that
coin were excluded. Matching uses only pre-outcome covariates. Uncertainty
resamples 14-day calendar blocks so same-day events across coins move
together.

| Year | Matched events | 24h event minus control | 14-day block interval | After unit-BTC subtraction, excluding BTC | Adjusted interval |
|---|---:|---:|---:|---:|---:|
| 2023 | 949/953 | +0.98 pp | +0.09 to +1.85 pp | +0.84 pp | +0.13 to +1.48 pp |
| 2024 | 754/758 | +0.91 pp | -1.19 to +3.19 pp | +0.50 pp | -1.52 to +2.52 pp |

The 2024 result remains statistically unresolved. Median squared scaled
matching distance is about 5 in both years, indicating imperfect overlap.
The BTC subtraction assumes a unit beta and is a diagnostic, not a fitted
hedge or executable return. Controls may be reused across events. These
results exclude funding, fees, spread, margin and historical liquidation
observations. They do not justify promoting the proxy into a trading rule.
See [matched results](results/shakeout_matched_robustness.csv) and
[protocol](results/shakeout_matched_protocol.json).
