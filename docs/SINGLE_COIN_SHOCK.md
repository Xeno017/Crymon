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

Historical data conflicts still need reconciliation or quarantine before any
result can be promoted. Prospective validation and execution evidence are
separate requirements.
