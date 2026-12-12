# BTC 2021 data-only: 12 exact daily matches, one minute stays quarantined

The [official Binance public spot trades](https://github.com/binance/binance-public-data)
for [January 11](https://data.binance.vision/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-2021-01-11.zip)
and [December 24](https://data.binance.vision/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-2021-12-24.zip)
contain 4,472,957 and 1,075,177 consecutive trade IDs, respectively. Both
tapes and all four paired kline archives passed official published SHA-256
and ZIP member/CRC checks. This is raw trade evidence from the same venue and
provider, not independent-venue validation. All 13 disputed UTC minutes had
trades and contiguous IDs spanning both neighboring brackets.

- Jan 11 08:01–08:10: all 10 daily klines match exact raw tape reconstruction
  in open/high/low/close, base and quote amount, raw trade count, aggressive
  buy base and quote, and the required standard close timestamp. The eight
  08:02–08:09 rows the monthly file reported as having no trades actually had
  40,491 consecutive trades.
- Dec 24 03:27 and 03:28: both daily klines match identically; trade counts
  were 638 and 924 versus 88 and 707 in the monthly edition.
- Dec 24 04:59: tape has 1,124 trades and agrees with monthly on all nine
  economic fields; daily has 1,126 and differs on close/base/quote/count.
  **Neither kline qualifies**: both edition close timestamps are open +54,362
  ms, not the standard +59,999 ms. Preserve as quarantined; don't rewrite its
  clock or assume execution.

The frozen source policy and 99.5% annual gate were not altered or rerun.
2021 remains blocked at 104,564/105,096 (99.4938%) under the existing
quarantine. No research event counts, economic outcomes, or P&L were
evaluated. A separately prelocked, source-vetting adapter would be needed
to admit the 12 exact replacements, leaving unmatched rows and documented
interruptions untouched before rerunning the exact coverage gate.

The machine-readable evidence is `spot_tape_audit_receipt.json`
(SHA-256 `7dfa51aa3e3f424a9fab029104de989c3c8bdd615b5c049dbfaac9d25778c45f`).
Reproduce with
`python spot_tape_audit_v2.py --out <new_receipt.json>`;
`PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_spot_tape_audit`
ran five passing offline checks. Original strict/masked design and both
new tape comparison seals independently verified.
