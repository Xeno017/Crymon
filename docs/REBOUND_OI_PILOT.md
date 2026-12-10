# Exploratory CLV selling absorption × OI flush

## Fixed design before inspecting outcomes

- Same 12 established Binance USD-M perpetual symbols as the first rebound
  pilot, 2024-04-01 through 2024-04-21, an already reused period. Each day has
  one decision at 07:00 UTC using the just-completed 06:00 kline; enter at
  08:00 UTC open and exit at next day's 08:00 UTC open.
- Condition on a strictly adverse trailing four-hour close-to-close return.
  Baseline reversal = negative four-hour log return. CLV absorption =
  max(0, 1 − 2 × taker-buy quote / quote volume) × (close − low) /
  (high − low), matching the published factor definition in commit
  [da1fb9d](https://github.com/Xeno017/Crymon/commit/da1fb9d). A flat candle
  or invalid volume is missing. This is a bar proxy, not an observed
  bid-absorption or liquidation measure. The exact CLV definition and
  rank centering below were aligned to the registry before evaluating
  any outcomes.
- OI flush = negative four-hour log change in exchange-reported quantity
  `sum_open_interest`, not quote/notional `sum_open_interest_value`.
  It is not multiplied by the price shock: testing the pure OI main effect
  conditional on the adverse move keeps it distinct from reversal.
  Use the latest snapshot strictly earlier than each lagged cutoff, require
  maximum 10 minutes age at that cutoff, and never look through a malformed
  chosen observation. Lag 60 minutes is primary; lag 120 minutes is a
  sensitivity. Actual historical receipt time is unknown; both are assumed.
- Use a common availability mask across all arms and both delays before
  outcomes. Skip days with fewer than six feature-complete adverse names, or
  when any of those names lacks a forward price. A date is source-complete
  only if all 12 metrics archives verify. Require at least 19 complete
  archive dates (of 21) and eight eligible common dates for aggregate figures;
  otherwise report the coverage only. Do not expand dates after viewing results.
- Within each decision rank reversal (R), absorption (A), and OI flush (O)
  across qualifying names, percentile ranks with average ties. Compare R,
  R + A, R + O, R + A + O, and R + A + O + (A − mean(A))(O − mean(O)),
  centering within the matched date. Report the final increment against
  R + A + O so main effects are not mistaken for an interaction. Identical
  half-gross sides, evenly weighted thirds, symbol tie-break unless scores
  are all tied, in which case stay flat and incur no cost. Compare daily
  price returns, 10/30 bps one-way full-rebalance stresses, Rank IC and paired
  seven-decision circular-block intervals.
- Require a positive 95% paired lower bound versus additive at both delays
  and positive 30 bps stressed price spread at both delays before further
  investigation; even passing would not establish tradable alpha. No funding,
  liquidation labels, fill friction, financing, or capacity validation.

## Observed result: stopped at the coverage gate

All **252/252** [official Binance daily metrics archives](https://github.com/binance/binance-public-data)
and all **12/12** April hourly price archives passed their published SHA-256
and ZIP CRC checks (72,576 and 8,640 rows, respectively). All **21/21** dates
had metrics source coverage; 32 first-pass network timeouts were recovered
on retry. Source rows were sorted after validation since archive row order
is not necessarily chronological.

Only **6/21** days (58 coin-days) met the common 60/120-minute mask and the
six-asset adverse-move minimum. The other 15 days had too few such assets;
no qualifying row lacked a forward label. This misses the frozen
eight-date threshold. No aggregate returns, IC, cost-stressed spreads or
interaction result are reported; **this is insufficient eligible sampling,
not evidence for or against the factor**. Do not loosen the gate for this
sample. A separately predeclared, longer reused period can test the same
formulas and mask without cherry-picking these dates.

Reproduce from the repository root with
`python src/research_rebound_oi_pilot.py`; use `--cached-only` to reverify
without downloading. The script puts verification manifests under
`outputs/rebound_oi_pilot/`. This run's manifest SHA-256 values were
`f50eb15387b6b2eff36e4bb97988b7f70c227aae8a4dd16b5dbf2cc723b3b9f7` (metrics)
and `92d9f838516f168dccd9ae5889b23746573ef1c8ae17f027d827754b2c2c688b` (price).
