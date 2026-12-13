# Single-coin calm-to-shock replay

`calm_then_shock_v1` is an exploratory Factor Lab time-series detector. It does
not rank coins or send orders. It emits separate upward/downward candidates
and a clearly labeled comparison group. A valid break is not evidence that
reversion occurred, or that it is profitable.

- Build 5-minute UTC candles from five complete 1-minute bars. The **preceding**
  24 complete candles define a two-hour range. Calm requires a high/low minus
  one of at most 0.80% and absolute first-open-to-last-close drift at most 0.25%.
- The next 5-minute open starts inside the range and the close breaks the right
  edge by at least 10 log-bps. Its absolute open-to-close log move is at least
  50 bps; a calm event also requires at least four times the trailing 5-minute
  log-return RMS. A wick alone does not qualify. For the separate non-calm
  comparator, use the same absolute pulse and crossing rule but range width
  at least 1.20% or absolute drift at least 0.40%, with no additional RMS gate.
- The first observed candidate in each direction starts a 70-minute
  cooldown across both arms. `detected_at` is at or after the shock closes
  and accounts for the latest receipt in the whole signal window. A constituent
  minute arriving at or after the one-minute post-close deadline cannot
  backfill a signal. Unknown or disputed bars interrupt the window.

## Prepare an audited minute file

`shock-prepare` reads local [Binance Spot public archives](https://github.com/binance/binance-public-data)
and their ZIP `.CHECKSUM` sidecars. It does not download data or assume an
archive's publishing time was the market receipt time. Put the archives and
sidecars beneath the manifest folder and pin the intended SHA-256 for each.
For example (replace the SHA placeholder with the actual reviewed value):

```json
{
  "schema": "binance_spot_minutes_v1",
  "symbol": "BTCUSDT",
  "start": "2025-07-01",
  "end_exclusive": "2025-08-01",
  "archives": [
    {"period": "2025-07", "file": "archives/BTCUSDT-1m-2025-07.zip", "sha256": "<sha256>"}
  ]
}
```

For daily data `period` is `YYYY-MM-DD`. You may include a daily archive
and the corresponding monthly archive together. The tool checks the archive
hash, single member, CRC, unique UTC minute grid, source timestamp unit,
exact candle end, and finite positive trade activity. Conflicting overlapping
records are quarantined; it does not choose whichever source is convenient.
Exact non-overlapping daily or monthly source bars carry their own provenance.
Missing or invalid price fields are null, not interpolated, copied, or set to zero.
The complete minute clock provides an explicit `usable` flag, quarantine reason,
and source filenames, along with a separate hash-pinned `audit.json`. The
availability time on this export is modeled at candle close.

```bash
python src/factor_lab.py shock-prepare --manifest sources.json --output-dir audited-btc
python src/factor_lab.py shock-dashboard --minutes audited-btc/minutes.parquet \
  --as-of 2025-08-01T00:00:00Z --audit audited-btc/audit.json --output research.html
```

The preparer will not replace an existing output directory. A bad source can
leave an incomplete output on a write failure; only a bundle with both files
and the matching output SHA-256 is complete. It is a data-quality tool, not
a profitability screen.

## Run

```bash
python src/factor_lab.py shock-replay \
  --minutes audited_btc_1m.parquet --as-of 2025-11-01T00:00:00Z
```

Use CSV or Parquet with `symbol,timestamp,available_at,usable,open,high,low,close,
volume,quote_volume,trade_count`. Supply exactly one symbol. `timestamp` is
the aligned UTC minute-open instant, `available_at` a time-zoned, millisecond
receipt not before that minute's close, and `usable` an explicit boolean. Set
`usable=false` for any quarantined record. Missing minutes are never filled.
Duplicate instants and mixed symbols are rejected. Records received after the
requested `as-of` are not visible. On historical archive replays, a modeled
receipt time is an assumption, not proof of real-time observability.

The JSON output includes input SHA-256, decision times, directions, ranges and
signal diagnostics. It does not simulate fills, margin shorts, funding, fees
or returns. Do not feed these records into the cross-sectional panel or treat
`detected_at` as an execution price.

## Price-response and hypothetical cost ledger

```bash
python src/factor_lab.py shock-outcomes \
  --minutes audited_btc_1m.parquet --as-of 2025-11-01T00:00:00Z
```

This command reuses the detector and the stable event IDs. The scheduled
entry proxy is the open of the minute starting one full minute after the
shock closes; exits are opens 5, 30 (primary), and 60 minutes later. All
three horizons use the same valid window, including the delay minute and the
completed final exit candle. Outcomes are withheld until those candles can be
observed. A missing, quarantined, or not-yet-received minute cannot produce a
zero return. `waiting_for_clock`, `incomplete_or_unreceived`, and
`observed_price_proxy` distinguish the resulting states.

The ledger records raw signed price response and net proxies under 10/30
bps one-way charged on both entry and exit notionals. A 30-minute recross and
a price ending back inside the range are separate descriptive flags, not
reversal requirements or entries. Up-breaks are short-direction **price
diagnostics**, not executable spot shorts. Observed proxy is not proof of
fill, position availability, funding, or slippage. No orders are placed.

## Offline dashboard

```bash
python src/factor_lab.py shock-dashboard \
  --minutes audited_btc_1m.parquet --as-of 2025-11-01T00:00:00Z \
  --receipt-basis modeled --output crymon-btc-dashboard.html
```

Open the resulting self-contained HTML in a browser. It needs JavaScript but
does not contact a server. Choose the time horizon and hypothetical cost and
filter the event ledger by direction, treatment/control or outcome status.
The descriptive means group by direction and treatment/control, use only
observed price proxies, and do not imply matching, stable profits or execution.
The output also records the input SHA-256 and whether receipt times were
modeled, recorded, or unspecified. The command will not overwrite existing
output. Only share a report if sharing its embedded event rows is intended.

For a `shock-prepare` bundle, pass `--audit` with the accompanying JSON.
The exporter checks the actual Parquet SHA-256, symbol, full minute clock,
modeled close-time receipts, validity flags and quality totals before it
writes HTML. Its audit panel counts only minutes visible at `--as-of` and
does not embed report-wide counts or the archive inventory. The two displayed
input fingerprints identify the files; they do not independently authenticate
an archive or prove a historical receipt. Without a sidecar, the dashboard
explicitly marks provenance as unchecked.

Historical data conflicts still need reconciliation or quarantine before any
result can be promoted. Prospective validation and execution evidence are
separate requirements.

## Long-only price-path baseline

```bash
python src/factor_lab.py shock-long-study --minutes audited-btc/minutes.parquet \
  --as-of 2025-08-01T00:00:00Z
```

Only down-breaks qualify; calm events and ordinary shock controls stay
distinct. No event means no position is modeled. An entry proxy is scheduled
one minute after the shock closes and an exit proxy 30 minutes after entry.
Formed event IDs stay in the ledger even if the entry, exit or intermediate
price path is unavailable. A waiting or missing row has no imputed return.

Report MFE and signed MAE from the held minute ranges and exit open, the
first minute close at least 10 bps above entry, the first close back into
or beyond the prior lower boundary, closes above entry, best close recovery
toward that boundary, and a shock-low retest in a **later** minute after
the first +10 bps close. A minute bar does not resolve within-minute crossing
order. These are price diagnostics, not proven fills, capacity or independent
sample validation. Existing cross-sectional experiments remain separate.


For an offline readout with the same formed-decision denominator, including
missing and pending paths, use the long-only view. Filter by decision status
and group; switch assumed round-trip costs by changing the **one-way** input.
The monitoring summary never drops pending or unavailable decisions from its
count. No executable hedge or short is inferred.

```bash
python src/factor_lab.py shock-dashboard --study long-only --minutes audited-btc/minutes.parquet \
  --as-of 2025-08-01T00:00:00Z --audit audited-btc/audit.json --output long-rebound.html
```
