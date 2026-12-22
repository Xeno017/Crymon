# Research ledger, 2026-12-03

## Later integrity qualification

Five 2026-06-24 gaps have adjacent four-hour funding declarations but eight
hours between observations: AXS, ENJ, KAVA, ZIL and ZRX. The official history
endpoint timed out for all five; a daily funding archive did not resolve the
case. Whether an event was omitted or actually skipped remains unverified.
All 2026 results below are therefore provisional. Default evaluation now
fails closed; explicit provisional replay writes separate files, preserving
the original frozen snapshot. No missing rate has been fabricated.

This document supersedes the older Day 1–3 interpretation. The purpose is to
record both supporting and contradicting evidence, not to promise alpha.

| Round | Finding | Decision |
|---|---|---|
| Five assets, one month | Volume surprise seemed useful | Rejected as evidence: failed larger sample |
| 20 assets | Reversal and low volatility had stable IC | Naive extreme-rank portfolio failed costs |
| 50 assets | Low-impact candidate failed universe expansion | Downgraded |
| Flow and trend extension | Efficient trend validation +11.87% | Development negative; top-three dependence |
| Six derivatives hypotheses | Seven-day funding rank validation +19.45% | Retain candidate; multiple-test q=0.142 |
| Funding stress | Validation +13.99% at 30bps | Development -8.53% at 30bps remains a weakness |
| Funding controls | Validation +8.45% after volume/vol neutralization | Diagnostic only; not final strategy |
| Equal-base spot/perp hedge | Validation +0.91% at 10bps | Low absolute carry; fails 30bps |
| Hedge no-trade band | No compelling turnover reduction | Retain failed comparison, including same-gross control |
| Frozen 2026 funding test | +16.29%, Sharpe 1.31, MDD -13.85% at 10bps | Positive but full acceptance FAILED |
| 2024–2026 rebound expansion | Original50 uptrend-dip matched excess +0.92pp (2024), -0.74pp (2025), -0.11pp (2026) | Simple price-only rebound rule rejected as stable factor; all block intervals cross zero |
| 26 speculative futures cases | 598 verified 2025–2026 daily and hourly archives; no 100x after futures activity gate | Descriptive cases only; pre-listing DEX phase and manipulation labels absent |
| Rebound shape and market-state splits | 2024 sweep/reclaim and high-close cells positive, 2026 cells negative or uncertain | Do not promote post-screen subgroup to strategy |

## Frozen test

The formula, universe rule, partial adjustment, trading costs and acceptance
conditions were written before the 2026 archives were downloaded. Its protocol
SHA-256 is recorded alongside the result. The sample contains 333 daily holding
periods; December 2025 is feature warm-up only.

At 30bps, the 2026 result remains +6.98%. At 10bps, Newey-West t=1.118 and the
14-day block-bootstrap daily mean interval spans zero. These fail the frozen
acceptance condition. Do not select a new version using this now-consumed test.

The 2026 arithmetic component sums are price +0.0454, funding +0.1552 and costs
-0.0417. These are sums of period return contributions, not compounded returns.
ENJ and AXS account for large funding contributions. Multiple midyear months
lost money; positive whole-period performance is not steady profitability.

## Source data integrity

Development and validation use 3,594 verified monthly archives; ARB lacks six
pre-listing archive requests. The frozen test uses another 1,800 verified
archives. SHA-256 and ZIP CRC checks are retained in manifests. Cross-checking
funding timestamps against marks detected a missing 2023-02-24 day in monthly
mark-price data; 49 official daily archives repair it. The holdout mark repair
uses another 50 official daily files. Daily patches fill absent timestamps only.

## Remaining work before a trading claim

- Reconstruct the universe without survivor selection.
- Account for intra-period margin/liquidation and executable spreads/capacity.
- Replace hourly event mark proxies with precise settlement marks where possible.
- Evaluate incremental returns above a cash/collateral yield benchmark.
- Collect prospective signals and simulated fills under the frozen rule.
- Reserve a genuinely new future period; do not relabel consumed data.

## Verification

The offline suite currently contains 42 tests, including future-price mutation,
funding direction/window ownership, funding-versus-unit accounting, equal-base
hedge cancellation, contribution reconciliation, checksum failure rejection,
and daily repairs that preserve existing monthly values. Added tests cover
delayed funding windows, adverse marks for both trade directions, and
single-asset caps after price drift. Source packages exclude raw market
archives and local tool installs.

## Execution and capacity audit

Post-selection 2026 diagnostics retain +16.16% with one-hour delay and +15.75%
with two-hour delay. Choosing adverse event-hour mark extrema gives +15.92%.
A 5% per-asset rebalance cap yields +14.79%, with -12.29% maximum drawdown.
None of these diagnostics changes the original frozen test's failed acceptance.

At modeled initial capital $1m, 14.03% of daily rebalance orders exceed 1% of
the previously observed hour's quote volume and 2.93% exceed 5%. The largest
is 131.70% of that hour's volume. Even at $100k, 1.27% exceed 1%. Terminal
liquidation participation is excluded from this diagnostic. The next required
test is constrained execution with pending orders; fixed fees alone are weak
evidence of tradability.

## Hourly constrained execution

This next test is now implemented. Prior-hour liquidity sizes submissions;
realized hour liquidity limits fills to1%, at an explicit hour-VWAP proxy.
Fills are booked at hour close and funding is paid on pre-fill units. Pending
quantities persist hourly, then are cancelled/replaced at the next daily target.
Liquidation obeys the same cap; data-end residuals are marked and disclosed.
No orders are routed to an exchange.

In the provisional2026 archive replay, net returns are15.61% at$100k,15.04%
at$1m and13.12% at$10m. Only the$100k run fully liquidates at data end.
Actual net exposure reaches18.68% at$1m and20.12% at$10m; theoretical target
neutrality does not imply realized neutrality. The five unresolved funding
gaps invalidate treating these as complete, verified cash-flow results.

The historical development and validation series pass the interval checks.
Their$1m constrained replay returns2.94% and19.40%, respectively, and closes
fully. Weak development performance remains; no robust-alpha claim is made.

## Full OI and account-crowding screen

The50-asset2023-2024 extension completed36,550 archive requests:36,459 verified,
91 unavailable, zero errors. Shared complete-case coverage, fixed7 candidates
and10/60min assumed publication lags were retained. No validation q passed0.1;
no2026 OI sample was loaded. The old development/validation splits remain reused.

Account-crowding contra was the most plausible new research candidate, positive
in both periods and weakly correlated with carry. Its net return-spanning
intercept HAC t is approximately1 or lower, paired excess intervals cross zero,
and only3/6 validation months outperform carry. OI growth did not improve the
funding interaction; OI/turnover reverses sign across periods. All negatives stay.

Post-screen hourly replay at1m USDT,1% hourly participation and60min assumed
availability returned15.50%/18.05% for account crowding development/validation
at10bps;1.73%/13.69% at30bps. Matched carry returned6.12%/19.42% at10bps,
and-6.11%/13.92% at30bps. All runs liquidated, but account crowding validation
gross drift reached111.68%, and absolute net exposure6.99%. These are diagnostics,
not fresh selection evidence. Precise prospective publication timestamps,
survivorship, asset-level controls and margin remain unresolved.

See OPEN_INTEREST_STUDY.md and compact result snapshots. The two added offline
tests cover benchmark replication/affine invariance of HAC spanning and rejection
of mismatched dates, missing returns and constant benchmarks.

Further post-screen score controls for volume, volatility and funding leave
account crowding at13.94%/18.96% under10bps, but-0.34%/14.29% under30bps.
Removing its top development contributors RUNE/BCH/SOL changes development
return to-1.48% at10bps. Higher validation results after that removal do not
justify selecting the excluded strategy. Concentration remains a failure.
Two additional tests verify cross-sectional residual orthogonality, independence
from excluded extremes, and exact-zero handling of completely explained ranks.
The full40-test suite and Ruff checks passed after these source changes.

Account-level decomposition then compared current score, prior30d mean,
deviation and own-history z score, with no window/sign optimization. Under shared
historical coverage the slow signal returned17.06%/2.16% across development/
validation; z-score changes returned1.28%/24.90% at10bps but-17.72%/16.82% at30bps.
All mean bootstrap intervals cross zero. Different components work in different
periods; retrospective switching would be outcome leakage. The matched baseline
differs from the original because historical availability restricts some assets.
No additional robust factor is claimed. Two added tests protect exclusion of
the current hour from historical statistics, future-data independence and exact
hourly history. The full42-test suite and Ruff checks passed.

## Funding shock follow-up

The post-screen one-day funding shock lost8.32%/5.65% in reused development/
validation at10bps, and28.53%/13.84% at30bps. Seven-day shock lost22.27% in
development and gained19.19% in validation at10bps; at30bps it lost33.14% in
development. Its matched carry control gained2.60%/19.45% at10bps. The seven-day
shock's paired excess was negative in both periods; the development excess
bootstrap interval excluded zero on the negative side. This mechanism failed the
cross-period and cost checks. See funding_shock.csv and funding_shock_incremental.csv.

## Leverage-fragility follow-up

OI growth relative to quote-volume growth was tested at fixed1d/7d windows and
60min assumed availability. At10bps,1d returned-17.99%/-5.10% in reused
development/validation;7d returned-13.26%/+13.46%. Matched carry returned
+5.55%/+19.49%. At30bps,1d returned-38.32%/-14.27% and7d returned
-29.50%/+5.50%. Both candidates had negative paired excess over carry in both
periods;1d validation excess bootstrap interval was entirely negative. This
mechanism failed. See leverage_fragility.csv and leverage_fragility_incremental.csv.

## Funding persistence follow-up

The seven-day sign-persistence score returned+22.78% in development but-9.72%
in reused validation at10bps;30bps changed these to+10.10%/-14.00%. Median
settled funding returned+12.08%/+17.20% at10bps and-2.65%/+11.46% at30bps.
The matched mean-funding control returned+2.93%/+19.45% at10bps. Persistence
fails cross-period stability; median improves development but trails the control
in validation and has no robust positive paired increment. Both are post-screen
exploratory diagnostics. See funding_persistence.csv and
funding_persistence_incremental.csv.

## Cumulative post-screen decision inventory

The four later studies jointly evaluated10 candidate definitions on reused
2023–2024 data. A common descriptive gate asks for positive net returns at10
and30bps in both splits and positive lower14-day-bootstrap bounds on paired
excess over the study's matched carry control in both splits. Zero of10 passes.
Only the large-position candidate had an explicit paired excess calculation
among the three positioning-divergence variants; missing incremental fields for
the other two are retained as missing, not fabricated. This gate was assembled
after the results and is not a formal prospective selection protocol. See
factor_decisions.csv and factor_decisions_protocol.json.

## Aggressive flow times rising open interest

An independent source check compared the archived five-minute taker-ratio
direction with hourly futures K-line taker-buy quote volume for all 50 symbols
in January 2024. The hourly directional sign agreed 84.5% on average; this
supports the broad interpretation but does not establish exact field units or
publication timing. The tested factor uses the K-line field, not the archived
ratio. See taker_field_pilot.csv and taker_field_pilot_protocol.json.

The post-screen contrarian hypothesis multiplied positive 1-day or 7-day OI
growth by the negative of aggressive buy imbalance, using a 60-minute assumed
OI lag. At 10bps, 1-day returned -30.36%/-9.44% and 7-day returned
-28.12%/-12.73% in reused development/validation. At 30bps, both were worse.
Matched carry returned +5.82%/+20.92% at 10bps on this study's common mask.
All four paired excess intervals over carry lie below zero. This sign and
mechanism failed. Reversing the sign after these results would be a new,
post-selected hypothesis, not a validated discovery. See
oi_aggressive_flow.csv and oi_aggressive_flow_incremental.csv. The 2026
holdout remains consumed and was not used for this study.

## Four-hour versus 24-hour price prediction

A separate post-screen diagnostic compared the fixed carry, account-crowding
and two OI-flow scores against subsequent futures open-to-open price returns.
It used daily UTC00 decisions, UTC01 entries and the same common 50-asset
top-40 coverage. This is rank prediction before funding and trading costs,
not an investable portfolio test. The 2023-2024 periods were reused.

Carry's mean four-hour Rank IC was -0.0025/-0.0013 in development/validation;
its 14-day bootstrap intervals both cross zero. The 24-hour values were
+0.0100/+0.0419. The development interval still crosses zero, while the
reused validation interval is positive. Account crowding had negative mean
IC at both horizons in both splits. Both OI-flow scores had negative 24-hour
IC in both splits; the seven-day score's development interval was entirely
negative. None supports a new four-hour alpha claim. The 24-hour carry
ranking is compatible with the earlier portfolio result but does not repair
its failed frozen 2026 statistical gate. See horizon_ic.csv and
horizon_ic_protocol.json.

## Carry mechanism attribution

The unmodified seven-day funding rule was decomposed period by period at
10bps, with price + funding - cost reconciled to net returns. These are
arithmetic sums of realized daily contributions, not counterfactual
compounded strategies. Development price/funding/cost sums were
+0.19%/+9.45%/-5.90%; the funding-minus-cost contribution was +3.55%.
Reused validation sums were +18.17%/+2.41%/-2.34%; funding minus cost was
only +0.06%, and four of six months had negative funding minus cost.
Thus the large 2024 validation gain was mostly cross-sectional repricing,
not a stable funding-payment yield.

The separately labeled provisional 2026 sums were +4.54% price, +15.52%
funding and -4.17% costs, with six of eleven months net negative. Its five
unresolved funding gaps and failed frozen statistical gate remain binding.
The change in component mix across periods weakens a simple carry-income
story; it does not create a new factor. See carry_mechanism.csv and
carry_mechanism_months.csv.

## Official premium-index dislocation follow-up

The 50-asset January 2024 pilot had 744 exact hourly premium observations per
symbol, with official SHA-256 and ZIP CRC checks. A full 2023-2024 source pull
verified 1,198 of 1,200 month/symbol archives; ARB's two pre-listing months
were unavailable. Premium-index quote-volume fields were zero and were not used
for liquidity. A fixed premium mean-reversion score lost 14.48% in development
and 0.22% in reused validation at 10bps, and lost 31.53%/8.06% at 30bps.
It underperformed matched carry in both periods and is rejected. This is an
exploratory historical comparison, not a new holdout. Details and source links
are in FACTOR_RESEARCH_PROGRAM.md.

## Countertrend shock and future liquidation confirmation

A fixed hourly price/volume proxy for a sharp adverse move during an existing
trend was studied on reused 2023-2024 data. Uptrend dips had +1.45% mean
next-24h original-trend-signed futures price return (1,711 events) and +1.19
percentage points against same-coin/month/trend high-volume hours without
the adverse shock. A one-hour delayed entry still averaged +1.41% before
funding and fees. The matched excess was positive in 2023 and 2024, but a
month-level 2024 bootstrap interval crossed zero. Downtrend spikes showed
negative original-trend continuation, not a symmetric short signal.

No historical actual liquidation data were joined: the official live stream
samples one largest order per symbol per second, while complete historical
archives were not verified. The finding is a price-only lead, not a
liquidation-confirmed or investable factor. See SHAKEOUT_LIQUIDATION_STUDY.md.
# Multi-strategy architecture update

Five candidate families now share an explicit feature-availability contract,
forward calendar folds with label purge, and an allocator requiring independent
approval and point-in-time eligibility. This is an infrastructure milestone,
not evidence of new alpha. See [framework](MULTI_STRATEGY_FRAMEWORK.md).

## New mechanism-led factor screen

Four directional candidates (lower-wick rejection, drawdown from 7-day high,
attention-weighted momentum and taker-confirmed momentum) failed the reused
validation IC/cost checks. A 24h/7d realized-volatility ratio predicted the
magnitude, not sign, of next-day returns in both old splits (validation rank
IC +0.0627, 14-day interval +0.0266 to +0.1025; BH q≈0.0025 across this finite
five-candidate screen). Keep it as an exploratory risk-budget feature only;
history is reused and it has no portfolio overlay test. See
[full factor-family study](NEW_FACTOR_FAMILIES.md).

