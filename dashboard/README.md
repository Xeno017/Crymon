# Crymon Quant Research Terminal

The dashboard is a local, read-only research UI over Crymon's generated
historical artifacts. The only write action is an explicit form submission in
Research Registry, which appends a JSON experiment record under
`artifacts/experiments/`. It does not fetch live data or send orders.

## Start on Windows

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Or double-click `run_dashboard.bat`; it creates `.venv` if needed, installs
the small dashboard dependencies, and starts Streamlit. It prints a local URL,
normally `http://localhost:8501`.

## Pages

- **Overview:** current research status and result-file coverage.
- **Market Explorer:** 2024–2026 retrospective extreme-path cases and the
  two available point-in-time universe snapshots.
- **Rebound Scanner:** filter historical events, compare outcome groups and
  inspect the surrounding cached hourly OHLCV.
- **Factor Lab:** existing Rank IC, rebound subgroup and probability-transfer
  results, plus the five-factor mechanism screen. It does not optimize weights
  against the displayed history.
- **Extreme Altcoin Lab:** compares the 2024 activity-screened contract set
  with the hindsight high-runup group and shows the disclosed 2024–2026 cases.
- **ML Research:** displays AUC and Brier separately for the probability
  transfer study; no model training is run from the UI.
- **Strategy & Risk:** displays existing funding-benchmark monthly results,
  execution-capacity stress and rebound event evidence without mixing unlike
  return definitions into a synthetic portfolio.
- **Research Registry:** existing findings plus append-only local experiment
  records that fingerprint the selected source file.

The scanner exposes observed event-hour return, volatility shock size, volume
multiple, quote turnover, close location, lower-wick ratio, 24-hour outcome and
matched-control excess. Open-interest change and liquidation data are not
joined to these historical events and are shown as unavailable.

The large raw archives and generated full panel are local and ignored by Git.
A compact, real Binance-derived research snapshot includes the 5,062 rebound
event rows and hourly chart windows for 18 representative event selections,
so a GitHub clone can explore actual results immediately. Other event charts
use the full local panel when it exists. The sample manifest records hashes
and selection rules. Historical archive activity is not equivalent to
verified historical trading eligibility.
