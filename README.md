<!-- markdownlint-disable MD013 -->
# Anomaly detection on SKAB (Skoltech Anomaly Benchmark)

Multivariate anomaly detection on a water-circulation testbed: 35 CSVs, 8 sensor channels,
1 Hz. Five detector families, two feature paths compared head to head, and a methodology
that is deliberately stricter than the benchmark's own.

The question this repository is built to answer is narrow and measurable:

> **What does feature engineering + PCA actually buy over raw scaled windows, at matched
> recall, and can a bootstrap CI resolve the difference?**

The answer is in [The central experiment](#the-central-experiment). Where the measurement
comes out negative or unresolvable, it says so.

---

## Quickstart

```bash
uv sync                                     # Python 3.11 env
./scripts/download_data.sh                  # fetch SKAB into data/raw (gitignored)
python -m src.run --config configs/session_feat_iforest.yaml
python -m src.compare                       # matched-recall experiment + bootstrap CI
python -m src.report                        # regenerate results/summary.md
pytest && mypy src tests
```

Every experiment variant is one YAML in `configs/`. `results/metrics.csv` gets one row per
run, keyed by run name, with the seed and library versions recorded in the row.

---

## The dataset, as measured rather than as advertised

Verified directly against `data/raw` (see `tests/test_splits.py::TestRealCorpus`):

| property | value |
|---|---|
| files | 35 (`anomaly-free` ×1, `other` ×14, `valve1` ×16, `valve2` ×4) |
| sensor channels | 8 |
| labelled rows | 37,401, of which 13,067 anomalous (**34.9 %**) |
| anomaly onsets | **34 — exactly one fault per labelled file** |
| changepoints | 129 |
| nominal-only data | `anomaly-free.csv`, 9,405 rows ≈ 2 h 46 m — the *only* dedicated nominal recording |
| missing cells | none |

Three things in the raw data shaped the whole design:

**1. Sampling is irregular.** Nominally 1 Hz, but of 46,805 inter-sample intervals: 44,222
are 1 s, 2,479 are 2 s, 61 are 3–5 s, and nine are long — 16, 19, 21, 33, 54, 64, 65, 76
and **247 s**.

**2. File wall-clock spans overlap.** `anomaly-free.csv` runs to 16:16:47 while
`other/5.csv` starts at 16:06:48; `other/2`/`other/3`, `other/10`/`other/11` and
`other/12`/`other/13` also overlap each other. Files are independent physical experiment
runs, so they are never concatenated onto a shared time axis.

**3. The testbed ran at a different operating point in every session.** This one is
load-bearing, so here are the nominal-only channel means:

| recording | date | Accel1 | Current | Temperature | Flow rate |
|---|---|---|---|---|---|
| `anomaly-free.csv` | 2020-02-08 | 0.268 | 2.403 | 89.5 | **125.2** |
| `other/5.csv` | 2020-02-08 | 0.269 | 2.441 | 88.7 | **126.4** |
| `other/1.csv` | 2020-03-01 | 0.132 | 1.547 | 93.5 | **76.7** |
| `valve1/0.csv` | 2020-03-09 | 0.040 | 1.014 | 78.2 | **32.1** |
| `valve2/0.csv` | 2020-03-09 | 0.039 | 0.968 | 68.9 | **32.3** |

The pump was run at a different setting each session. Nominal flow rate is 125 L/min on
02-08, 77 on 03-01 and 32 on 03-09. The training recording's flow-rate standard deviation
is 1.61 L/min, so the 03-09 *nominal* state sits about **58 σ** from the training
distribution — further away than any actual fault. The consequence is documented in
[Finding 1](#finding-1-cross-session-drift-dominates-the-anomaly-signal).

---

## Pipeline

### 1. Ingest and resample — the gap policy, stated explicitly

`src/data.py`. Per file, onto a fixed 1 s grid:

- **duplicate timestamps** → first occurrence kept;
- **gap ≤ `max_interp_gap_s` (default 5 s)** → sensor channels linearly interpolated in
  time; labels taken from the **nearest observed sample**;
- **gap > 5 s** → **not interpolated**. The recording is cut into separate *segments*, and
  a window never spans a break. The 247 s gap therefore splits one file in two rather than
  fabricating 246 samples. Six files split this way, giving 44 segments from 35 files.
- Windows never cross a file boundary either, since files are independent runs.

Every interpolated row is tracked (`Segment.observed`) and counted per split in
`results/splits_*.csv`. On the full corpus, 2,609 rows are interpolated.

### 2. Denoising — switchable, and honest about causality

`src/preprocess.py`, `preprocess.denoise: none | rolling_median | savgol`.

- `rolling_median` is **causal** — a trailing window, so the value at *t* uses only samples
  at or before *t*.
- `savgol` is **centred**, so it uses `(window−1)/2` future samples. Acceptable for offline
  benchmarking, not deployable as-is. Flagged again in [Limitations](#limitations).

Denoising is stateless — nothing is fitted, so it cannot leak across splits. The fitted
steps are scaling and PCA, and they are train-only.

### 3. Windowing

`window.length` (default 60), `window.stride` (default 1). Boundary behaviour is pinned by
`tests/test_windowing.py`: fewer samples than one window yields no windows (never
zero-padded), exactly one window at equality, and a trailing remainder is dropped rather
than padded.

Each window carries **two** labels, which is a deliberate distinction:

| label | definition | used for |
|---|---|---|
| `pure_nominal` | window contains **zero** anomalous points | selecting **training** windows |
| `label` | label at the window's **last** timestamp | scoring, keeping detection causal |

`pure_nominal` is strictly stricter. A window ending well after a short fault has
`label == 0` but `pure_nominal == False`, and must never train a model.

### 4. Two feature paths

| | path (a) `raw` | path (b) `engineered` |
|---|---|---|
| content | windows scaled per channel | statistics + differences + cross-correlations + spectral, then PCA |
| dimensionality | 60 × 8 = **480** | **196** engineered → **PCA to 95 % variance** |

Path (b), per window: per channel — mean, std, min, max, median, IQR, skew, kurtosis, RMS,
peak-to-peak, first-to-last slope, mean\|Δ\|, std Δ, mean\|Δ²\|, std Δ² (15 × 8); spectral
centroid, spectral entropy, dominant frequency and 3 rFFT band powers (6 × 8); plus all 28
within-window cross-channel Pearson correlations. 196 features total.

SKAB's flow-rate channel is constant across many windows, making skew, kurtosis and
correlation genuinely undefined there; those entries are set to 0 so scaling and PCA stay
finite. That substitution is deliberate and tested (`test_constant_channels_stay_finite`).

### 5. Models — all trained on nominal windows only

`src/models.py`, one `fit`/`score` surface:

| model | score |
|---|---|
| `dense_ae` (Keras) | reconstruction MSE |
| `lstm_ae` (Keras) | reconstruction MSE — **path (a) only** |
| `pca_recon` | reconstruction MSE (PCA residual) |
| `iforest` | `-score_samples` |
| `ocsvm` | `-decision_function`, train subsampled to 5,000 windows (seeded) |

Two honest deviations from the brief:

1. **`iforest` and `ocsvm` scores are not reconstruction errors.** They have no
   reconstruction; their native novelty scores are negated instead. The results row carries
   a `score_is_reconstruction_error` column so this is visible per run, not buried here.
2. **`lstm_ae` has no path (b) variant.** The engineered path summarises each window into a
   single vector, so there is no time axis left for an LSTM to model. Attempting it raises
   an explicit error rather than silently reshaping. It is therefore absent from the
   matched-recall comparison, which covers the four models that exist on both paths.

Autoencoders early-stop on reconstruction loss over the **nominal portion of validation**.
Validation is the legitimate place to stop early; test is never touched.

### 6. Thresholding

Maximise F1 on **validation**, then apply that threshold unchanged to test. For the
matched-recall experiment, thresholds are instead chosen on validation to hit a target
recall — still validation only.

---

## Splits

Three modes, all chronological, none shuffled. `src/data.py::build_splits`.

### `global_chrono` — strict global chronology

| split | content | onsets |
|---|---|---|
| train | `anomaly-free` 13:30:47–15:19:58 (first 70 %), **nominal only** | 0 |
| val | `anomaly-free` 15:19:59–16:06:47 + `other/1–14` | 14 |
| test | `valve1/0–15` + `valve2/0–3` | 20 |

`anomaly-free.csv` is truncated at **16:06:47** so the nominal train/val data strictly
precedes every labelled file in wall-clock time, removing the overlap noted above. Every
validation timestamp precedes every test timestamp. The cost, known in advance: the test
set contains valve faults only.

### `family_chrono` — chronological within each fault family

Within each of the four families (`other_0208`, `other_0301`, `valve1`, `valve2`) the
earliest files go to val and the latest to test, so both cover all fault types. Chronology
holds inside each family but not across families. Reported as a secondary table.

### `session_chrono` — inside one recording session

Because of the cross-session operating-point shift, this mode is where the feature-path
comparison is actually measurable. All data comes from the 2020-03-09 session (20 files),
split by file in time order: first 30 % train, next 30 % val, rest test.

| split | files | rows | onsets |
|---|---|---|---|
| train | `valve1/0–5` — **nominal stretches only** | 4,672 | 0 |
| val | `valve1/6–11` | 7,138 | 6 |
| test | `valve1/12–15`, `valve2/0–3` | 9,399 | 8 |

Training keeps only the contiguous nominal stretches of its files (the pre-fault run-up and
the post-recovery tail), so no anomalous sample is ever fitted on, while val and test keep
their faults for thresholding and scoring. Train, val and test files are disjoint and
strictly ordered in time.

### Methodology guarantees, enforced in code

`verify_splits` runs on every `build_splits` call and raises if:

- any split is empty;
- the train split contains a single anomalous point;
- a file appears in both train/test or val/test;
- any `(file, timestamp)` pair appears in two splits — the strongest disjointness statement
  available, and the one that catches a mis-cut nominal segment;
- chronology is violated (`train_end < val_start < ... < test_start` for `global_chrono` and
  `session_chrono`; per-family ordering for `family_chrono`).

---

## Metrics

**Headline: precision, recall, F1, PR-AUC, FAR.** Accuracy is deliberately absent — at
~35 % anomalous it rewards nothing useful and is not in any summary table.

- `FAR = FP / (FP + TN)` — the fraction of nominal points that raise an alarm.
- `MAR = FN / (FN + TP)` — reported only because SKAB's leaderboard quotes it.
- One window → one scored timestamp (the window's last). "Point-wise" metrics are over
  scored timestamps; the first `window − 1` points of each segment are unscored, and that
  count is in `results/metrics.csv` as `test_unscored_points`, never silently dropped.
- **Point-adjusted (PA)** metrics appear in `pa_`-prefixed columns *beside* the raw
  point-wise ones, never instead. PA credits an entire true anomaly segment once any single
  point in it fires. In this repo it typically lifts recall from ~0.1 to 1.0 on a
  single-hit example — see `test_adjustment_inflates_recall_but_not_false_alarms`. Treat
  every `pa_` number as inflated by construction.
- **Detection latency**: seconds from each anomaly onset to the first alarm inside that
  event, reported as median/IQR/max over detected events **plus** `detected / total`, so a
  flattering median cannot hide missed events.

Seeds: one `seed` per config seeds `random`, `numpy`, Keras and `PYTHONHASHSEED`, and
requests TF determinism. The seed is written into every results row.

---

## Results

Generated by `python -m src.report` into `results/summary.md`; tables below are copied from
it. All numbers are test-set, point-wise, at the validation-selected threshold.

<!-- RESULTS_PLACEHOLDER -->

---

## Limitations

<!-- LIMITATIONS_PLACEHOLDER -->

---

## Repository layout

```
configs/          one YAML per experiment variant, all extending base.yaml
src/data.py       ingest, resample + gap policy, the three split modes, verify_splits
src/preprocess.py switchable denoising (causal rolling median / centred Savitzky-Golay)
src/features.py   windowing, raw path, engineered path, PCA
src/models.py     dense AE, LSTM AE, PCA reconstruction, Isolation Forest, One-Class SVM
src/evaluate.py   point-wise + point-adjusted metrics, latency, file-level bootstrap
src/plots.py      PR curves, score-over-time, FAR-vs-recall
src/run.py        CLI: python -m src.run --config configs/<name>.yaml
src/compare.py    matched-recall experiment + bootstrap CI
src/report.py     regenerates results/summary.md from results/metrics.csv
tests/            windowing boundaries, split logic, leakage, metrics
results/          metrics.csv, comparison.csv, summary.md, plots/
scripts/          download_data.sh
```

## Data licence and citation

SKAB is GPL-3.0 and is **not** vendored here (`data/` is gitignored); fetch it with
`scripts/download_data.sh`.

```bibtex
@misc{skab,
  author = {Katser, Iurii D. and Kozitsin, Vyacheslav O.},
  title = {Skoltech Anomaly Benchmark (SKAB)},
  year = {2020},
  publisher = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/dsv/1693952}},
  DOI = {10.34740/KAGGLE/DSV/1693952}
}
```
