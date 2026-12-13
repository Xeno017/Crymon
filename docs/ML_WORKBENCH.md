# Crymon interactive ML Workbench

The old offline HTML reports remain standalone. This optional workbench runs a
local Python process: start it from a checkout and open the address printed in
your terminal. Do not expose the port publicly. No market orders or account
credentials are used.

```bash
# Use uv 0.13.13 and Python 3.12 for the reproducible development profile.
uv sync --locked --extra workbench --extra research-ml
uv run --no-sync python -m streamlit run src/crymon_workbench.py --server.address 127.0.0.1 \
  --browser.gatherUsageStats false
```

Unpinned fallback if you cannot use uv: `python -m pip install -e '.[workbench,research-ml]'`.
Use the same Python version and identical archived inputs when comparing runs.
The package lock pins dependencies and public artifact hashes, not exchange
data, OS libraries, Python patch binaries or cross-platform floating point.

1. Start with the synthetic fixture to exercise the workflow, or select a
   single-symbol minute Parquet from `shock-prepare`. Optional cutoff must
   include a timezone. Optionally load the matching `audit.json`. A mismatch
   blocks replay and training. The Data Audit tab shows as-of minute quality and
   partitions all formed decisions by label and full prediction availability.
   A matching sidecar verifies consistency, not independent authenticity or
   historical arrival. Without it the input remains explicitly unverified.
2. Click **回放并训练**. Event Explorer lists down-breaks with long-only paths
   or their missing/awaiting status. ML Lab compares a trailing base rate,
   standardized Logistic and a shallow fixed XGBoost classifier.
3. Inspect the fold table and prediction rows or download audit JSON. There
   is no probability-based trade rule. Use separate calm and ordinary control
   scorecards; all comparisons use the same outcome-observed predictions.

**Frozen v1 protocol.** The binary response is strictly positive 30-minute
long price proxy after assumed 10 bp each way. The only inputs are pre-break
width, drift, signed shock size and distance beyond the band, all known by the
decision. For each fixed UTC 14-day block, fit using up to 180 previous days
of formed decisions; the outcome receipt must be strictly earlier than the
block start. At least 30 labels and five in each class are required. No method
chooses a threshold or fits on outcomes in the current test block. All formed
held-out decisions are kept; pending or missing outcomes are not negatives.
Held-out Brier measures probability error on the comparable
observed subset, not P&L, stability, execution, or an independent holdout if
the archive was previously used. No hyperparameter optimization.


The same training pipeline can run without a UI:

```bash
python src/factor_lab.py shock-train --minutes audited-btc/minutes.parquet \
  --as-of 2026-01-01T00:00:00Z > btc-ml-audit.json
```


### Probability reliability (descriptive)

The ML Lab bins the *same* labeled held-out predictions for all three models,
separately for calm down-breaks and ordinary controls. It displays mean
predicted probability and realized positive frequency in fixed 20-point bins.
A group needs at least 100 shared predictions, at least 20 positives and
negatives, and at least four scored folds. For a model, report rates only with
at least two bins of 20+ events each; smaller bins list counts only. These are
display floors, not independence or significance tests. The diagnostic does
not refit a calibrator, select a threshold, add features, or turn a consumed
archive into a fresh holdout. See the [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)
for the distinction between reliability diagrams and proper scores.


### Compare two saved training reports

After training, open **Run Compare** and select a prior workbench audit JSON
from the same dataset and experiment. Scores are recomputed from individual
predictions on matching event IDs, decision clocks, test folds and observed
labels, not from the headline score of either report. Different data
fingerprints, audit basis, protocols or contradictory labels prevent score
comparison. Runs with different replay cutoffs can still compare their shared
labeled events. Neither a file hash nor agreement is a proof of authenticity,
independence or market performance. Earlier exports without the necessary
per-event fold or synthetic fixture version must be re-exported by a compatible
version before comparison.


### Time breakdown of out-of-sample forecasts

**分时段留出表现** shows the existing fixed 14-day folds, including folds where
training or labels were unavailable. Per-fold Brier compares all three models
on the identical set of realized labels and requires ten or more shared
samples. With at least three reportable folds it also shows the mean of those
fold scores, giving each fold equal weight (different from the headline
event-weighted score). Below these floors the score is blank, not zero; the
counts are still visible. No threshold, refitting or strategy selection is
based on the table. Neither a score nor a display floor establishes independent
market regimes or stability.

### Reproduce a saved run

In **Data Audit → 训练复现信息**, record the effective UTC cutoff, exact input
and sidecar hashes (or versioned synthetic fixture), selected source-code
hashes, uv lock hash if present, Python/platform and model dependency
versions. These are also included in the downloaded audit JSON. Keep the
matching input files separately. Older exports without an environment record
can still compare shared predictions; matching environments will be reported
as unknown. A reported difference is not a score-comparison failure, nor
does it attribute the cause of differing predictions. This is diagnostic
metadata, not attestation, proof that the installed packages match the lock,
or a promise of bitwise portability.

### Inspect the actual price shape

In **Event Explorer**, select a formed down-break to see the preceding
two-hour range, minute close series, shock start, actual detector receipt
time and scheduled entry/exit. Values are charted at minute close, and no
row received after the selected replay cutoff is used. Missing, late and
unusable candles create visible breaks in the line, not interpolated prices.
Each minute's availability status is available below the chart. Scheduled
entry/exit markers are not fill evidence; viewing a chart does not refit
models or change the decision ledger.

### Separate price-path and cost diagnostics from ML scores

**Path & Cost** shows each down-break group separately. Every formed event
stays in its coverage count; awaiting, missing and incomplete outcomes are
not assigned a return or counted as losses. Gross, 10 bp and 30 bp per-side
scenarios summarize the same complete-price subset using the existing
30-minute open-to-open proxy and fees on the entry and exit notionals.
Recovery time is conditional on actually recovering the range. This is an
unmatched descriptive view, not a new strategy, independent comparison or
estimate of executable returns; no ML probabilities enter it.

### Replay without installing or running model packages

Install only `uv sync --locked --extra workbench` to browse events,
Path & Cost and input provenance without scikit-learn or XGBoost. Click
**只回放事件**. To train later, install the additional `research-ml` extra,
then click **训练模型** to use the already-validated ledger in the same
session or **回放并训练** for a fresh run. A failed fit does not invalidate
the price replay. Changing the data, sidecar, or cutoff clears stale
training outputs and requires a new run.

### Review the shape without seeing the outcome

Turn on **形态盲审** before replay to judge whether the detected down-breaks
actually look like a stable range followed by a sudden drop. Cases contain
only 120 pre-shock minutes and the five shock minutes that were known by the
case decision. Prices are relative to the last pre-shock close. Dates, group,
later returns, forecasts and outcomes are not shown in this view. The
reviewer can save one manual rating per case and export the ratings with
source fingerprints. Ratings are local/session-only, can be revised, and
never feed automatic training or change the detector. This view audits
already formed down-breaks; it cannot estimate how many events the detector missed.

To resume manual review in a new session, replay the same input and load the
previous rating JSON using **继续此前标注 → 导入标注**. The archive audit, if
used originally, must be the same. All rated cases must exist at the current
cutoff. Identical duplicates already in session are ignored; conflicts or
unrecognized rows reject the entire import without changing your ratings.
The file is an editable reviewer record, not authenticated ground truth or
a training label.

**Path & Cost → 下载回放事件审计 JSON（无需训练）** exports all formed events,
including missing paths as null, the fixed cost/path statistics and source
fingerprints. It does not include uploaded candles, raw files or training
predictions. The SHA-256 covers the UTF-8 canonical payload (ordered keys,
compact JSON, non-ASCII text unchanged) for reproducibility, not provenance
attestation. Results may still contain price proxies and decision times, so
only share the file with the intended research audience.

### Prepare minute inputs from local Binance ZIPs

Turn on **准备 Binance 归档数据** before replay. Select matching official spot
1-minute ZIPs and their original `.CHECKSUM` sidecars (one symbol, up to 16
pairs), provide UTC first date and exclusive end date, and generate the two
output files. The preparer applies the same audit/quarantine rules as
`shock-prepare`; it does not download or publish anything. Then turn the
preparation view off and upload both files together. The archive input
receipts are always modeled, not live market receipt evidence.

After preparing a pair, **用这组数据直接回放** keeps the matching Parquet and
audit bundled in the same local session. No second upload is needed; the
replay still verifies the pair. The two downloads remain available for
later sessions. Editing the archive files or date range invalidates the
previous prepared bundle.

如只收到同事分享的回放审计 JSON，勾选 **复查已导出的回放审计**。
无需原始行情或 ML 依赖。工作台会核对内容摘要、从账本重算事件分母、
缺失状态与成本摘要；复查报告不能用来训练，也不证明来源、时钟或真实成交。

**Data Audit → 横盘→冲击识别窗口** 区分完整但迟到、不能完整重建、和能按时重建的
窗口。分母以截止时已可见首末分钟为界，不覆盖之前或尾部未见的时段。
窗口之间有重叠，不能当作独立样本；通过数据闸口也不代表市场触发了信号。

同一页可展开**按时窗口判定**，区分未通过冲击、形态不归类、冷却排除、
下破和上破。上破只作筛选计数，不进入多头事件账本或模型。

**滚动验证折与训练样本** 会列出每个折的可用训练正负例、后来才收到的标签、
到回放截止仍缺的标签，以及分别欠多少总标签、正例和负例。
这些事后覆盖诊断不参与拟合，三种缺额不能相加。
