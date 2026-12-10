# Exploratory rebound pilot

The initial two candidates were specified before inspecting the data or results.
The CLV formula was added afterwards from the follow-up review and rerun
on exactly the same dates and matched coin-days; it is not independent validation.
The pilot uses
a convenience sample of 12 established Binance USD-M USDT perpetuals and
April–June 2024, a previously explored period; neither is an untouched holdout.

- One daily decision at 01:00 UTC, after the 00:00 hourly candle completes.
  Enter at 02:00 UTC open and exit at 02:00 UTC open the following day; both
  must exist. This is a bar-open proxy, not an executable quote.
- Four-hour reversal is negative log return from the close four hours earlier
  through the just-completed close. Compare only coins with a strictly adverse
  four-hour move and valid data for every feature. Skip days with fewer than
  six such coins. If any qualifying coin lacks an entry or exit price, skip
  the whole day instead of retrospectively changing its portfolio universe.
  Report missing-label counts.
- Lower wick = (min(open, close) - low) / (high - low). Selling absorption
  proxy = lower wick × (1 - taker-buy quote / total quote volume).
  Zero-range or zero-volume candles are missing, not filled or ranked.
  The follow-up review specifies a different proxy: max(0, 1 - 2 ×
  taker-buy quote / total quote volume) × (close - low) / (high - low).
  Neither proxy observes buyer intent, order books or liquidations.
- Compare simple reversal versus equal-weight averages of its within-day
  percentile rank and each candidate's within-day percentile rank. Report
  candidate rank correlation and outcome Rank IC over the same daily masks.
  Use deterministic symbol order for score ties. Long the top third and short
  the bottom third with equal weights per leg; each leg is half gross.
- Report mean daily gross price spread and stress standalone results by 10 and
  30 bps one-way, assuming a full exit and reentry, with no netting. Funding,
  execution impact, financing, and capacity are not modeled. Compare paired
  incremental spreads with a seven-decision circular block bootstrap (5,000
  draws, seed 17); same days and costs for every comparison.
- Require a positive paired 95% lower bound and positive stressed price
  spread at 30 bps before prioritizing prospective testing; passing would
  not establish a tradable or statistically confirmed factor.

## Observed results

All **36** [Binance public archives](https://github.com/binance/binance-public-data)
passed their published SHA-256 and ZIP CRC checks; all **26,208** bars matched
the expected hourly grid and close timestamps. Of 91 possible UTC decision
dates, **49** qualified (474 matched coin-days; mean 9.67 coins). The last
archive date lacked the next-day outcome for 11 qualifying coins and was
excluded; the first archive date lacked the reversal lookback. Eligible
decisions span April 2 to June 29 UTC.

| Price-only sleeve | Mean gross bps/day | After 10 bps one-way | After 30 bps one-way | Mean Rank IC | Paired gross delta vs. reversal, bps/day (95% interval) |
|---|---:|---:|---:|---:|---:|
| Four-hour reversal | +0.13 | -19.87 | -59.87 | -0.0478 | — |
| Reversal + lower wick | -4.04 | -24.04 | -64.04 | +0.0054 | -4.17 [-33.15, +23.62] |
| Reversal + selling absorption | +0.27 | -19.73 | -59.73 | +0.0211 | +0.14 [-33.93, +30.70] |
| Reversal + CLV selling absorption (review formula) | +8.40 | -11.60 | -51.60 | -0.0067 | +8.27 [-7.82, +21.67] |

Mean daily feature/reversal rank correlations were -0.0557 (wick) and -0.0392
(wick × selling share) and -0.0169 (CLV absorption). All candidates fail the cost and
incremental screens. Slightly better
rank correlation with outcomes did not translate to an economically useful
paired spread. Do not tune the wick definition, mix weights or date window
against this outcome. The screen covers a small survivor-selected universe
and active downside dates, uses archived data availability as a historical
proxy, and does not include perpetual funding or live fill evidence. The
bootstrap blocks are over eligible decisions, not calendar days; intervals
are descriptive and not adjusted for selection or multiplicity.

Reproduce from the repository root with
`python src/research_rebound_pilot.py`; the script caches raw public bytes
under `data/rebound_pilot/` and puts the evidence manifest and daily table in
`outputs/rebound_pilot/`. The manifest from this run had SHA-256
`a6b1b75ca1dd1bfd26989460cfa7a0d714e2e279133eec8fcfc629acdc7d039e`.
