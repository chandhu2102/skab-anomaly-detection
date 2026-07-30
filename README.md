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

27 runs (3 splits × {4 models × 2 paths, + `lstm_ae` on path (a) only}), seed 42. Full
tables in [`results/summary.md`](results/summary.md), raw rows in
[`results/metrics.csv`](results/metrics.csv). Everything below is test-set, point-wise, at
the validation-selected threshold.

### Finding 1: cross-session drift dominates the anomaly signal

**On `global_chrono` and `family_chrono`, no validation-selected threshold transfers to
test.** All nine `global_chrono` runs land at exactly precision 0.363 / recall 1.000 /
F1 0.532 / **FAR 1.0000** — every test point flagged, by every model, on both feature paths.

That is the operating-point shift from the table above, not a modelling failure. The 03-09
nominal state sits ~58 σ from the 02-08 training distribution, so the val-selected threshold
falls below the *entire* test score distribution. `family_chrono` is milder but still
drift-dominated (test FAR 0.29–0.74).

Two things worth separating:

- **Threshold transfer fails completely.** Nothing rescues this without adapting to the
  test session, which the leakage constraint forbids.
- **Ranking survives partially.** Threshold-free PR-AUC on `global_chrono` still spreads
  0.336–0.650, with `lstm_ae` on raw windows the clear best at **0.650** against a 0.348
  no-skill baseline. The detectors are not blind; their decision boundary is simply
  calibrated for a different operating point.

This is why `session_chrono` exists, and why SKAB's own leaderboard code refits a model on
each file's first 400 points. Their protocol sidesteps the problem entirely; a single
global model with a held-out threshold cannot.

### Finding 2: headline metrics on `session_chrono`

| model | feature path | precision | recall | F1 | PR-AUC | FAR | latency median | events detected |
|---|---|---|---|---|---|---|---|---|
| `ocsvm` | (a) raw | 0.890 | 0.903 | **0.897** | 0.948 | 0.0645 | 43 s | 8/8 |
| `dense_ae` | (a) raw | 0.886 | 0.862 | **0.874** | 0.940 | 0.0642 | 52 s | 8/8 |
| `lstm_ae` | (a) raw | 0.846 | 0.903 | **0.873** | 0.951 | 0.0947 | 33 s | 8/8 |
| `dense_ae` | (b) eng+PCA | 0.916 | 0.776 | **0.841** | 0.924 | 0.0409 | 59 s | 8/8 |
| `ocsvm` | (b) eng+PCA | 0.869 | 0.772 | **0.818** | 0.909 | 0.0670 | 60 s | 8/8 |
| `iforest` | (b) eng+PCA | 0.846 | 0.770 | **0.806** | 0.896 | 0.0809 | 58 s | 8/8 |
| `pca_recon` | (b) eng+PCA | 0.830 | 0.732 | **0.778** | 0.864 | 0.0864 | 56 s | 8/8 |
| `iforest` | (a) raw | 0.648 | 0.826 | **0.726** | 0.806 | 0.2588 | 12 s | 8/8 |
| `pca_recon` | (a) raw | 0.370 | 1.000 | **0.540** | 0.796 | 0.9813 | 0 s | 8/8 |

Every run detects all 8 test anomaly events; they differ in false alarms and in how long
they take. `pca_recon` on raw windows is the degenerate case again — its best validation F1
is at "flag everything", so its 0 s latency and perfect recall are worthless.

### The central experiment

**What does feature engineering + PCA buy, at matched recall?**

Primary estimate, no test tuning: thresholds chosen **on validation** to hit each target
recall, applied unchanged to test, ΔFAR bootstrapped over the 8 test files (2,000 draws,
seed 42). Full table: [`results/comparison.md`](results/comparison.md).

| model | val-matched ΔFAR range | CIs excluding 0 | mean test-recall gap (eng − raw) | oracle-matched ΔFAR range |
|---|---|---|---|---|
| `pca_recon` | −0.416 … −0.157 | **6/6** | −0.172 | −0.158 … −0.004 |
| `iforest` | −0.221 … −0.025 | **5/6** | −0.046 | −0.127 … −0.014 |
| `dense_ae` | −0.009 … +0.008 | 5/6 | −0.127 | −0.003 … **+0.044** |
| `ocsvm` | −0.002 … +0.017 | 1/6 | −0.038 | +0.000 … **+0.122** |

**The primary estimate is confounded, and the size of the confound is in the table.**
Recall is matched on *validation*; val→test drift means the engineered path then lands at
systematically **lower test recall** — up to 0.21 lower for `pca_recon`. Part of its FAR
advantage is simply operating at a looser point. The oracle-matched column removes that
confound by equalising *test* recall, and it shrinks the effect by roughly 2.5× for
`pca_recon` (−0.416 → −0.158 at worst). **It also uses test labels to place the operating
point, so it is a diagnostic and not a headline number.** Both are reported because neither
alone is honest: the primary one is unbiased-by-construction but confounded; the diagnostic
is clean but not blind.

Reading them together:

- **Engineered features + PCA genuinely help the weak detectors.** For `pca_recon` and
  `iforest`, ΔFAR is negative at every matched recall under *both* estimators, and 11 of 12
  primary CIs exclude zero. `iforest` at 0.7 recall: FAR 0.217 → 0.033 (val-matched), or
  0.143 → 0.016 (oracle-matched). That is a real, resolvable reduction.
- **They do not help the strong detectors, and at high recall they hurt.** For `ocsvm` the
  primary comparison resolves nothing (5 of 6 CIs span zero) and the oracle-matched
  diagnostic is *positive* everywhere, reaching **+0.122 FAR at 0.8 recall**. `dense_ae`'s
  primary CIs mostly exclude zero but the effect is ≤0.009 FAR, and the diagnostic turns
  positive (+0.044) at high recall. Stated plainly: **for One-Class SVM and the dense
  autoencoder, engineered features + PCA buy nothing this experiment can resolve, and the
  cleaner of the two estimators says they make things worse at high recall.**
- **Feature engineering costs latency, unambiguously.** Median detection latency is
  **56–60 s on path (b) versus 0–52 s on path (a)** (median across models 58.5 s vs 33 s).
  Window statistics only move once the fault occupies a large share of the 60 s window,
  whereas raw windows respond as soon as the levels shift. If time-to-detect matters, path
  (b) is the wrong trade regardless of FAR.

So the honest one-line answer: **engineered features + PCA are a rescue for weak detectors,
not an improvement for good ones, and they cost ~25 s of detection latency.** The best
overall configuration in this project uses **raw** windows (`ocsvm`, F1 0.897).

Nothing above was tuned to produce this shape: 27 configs were generated mechanically, run
once at seed 42, and reported as they came out.

### Point-adjusted metrics (inflated — shown for completeness)

| model | feature path | PW recall | PA recall | PW F1 | PA F1 |
|---|---|---|---|---|---|
| `ocsvm` | (a) raw | 0.903 | 1.000 | 0.897 | 0.947 |
| `dense_ae` | (a) raw | 0.862 | 1.000 | 0.874 | 0.947 |
| `dense_ae` | (b) eng+PCA | 0.776 | 1.000 | 0.841 | 0.966 |
| `iforest` | (b) eng+PCA | 0.770 | 1.000 | 0.806 | 0.934 |
| `pca_recon` | (b) eng+PCA | 0.732 | 1.000 | 0.778 | 0.930 |
| `iforest` | (a) raw | 0.826 | 1.000 | 0.726 | 0.817 |

**Point adjustment drives recall to 1.000 for every single run**, because each test file
contains one long fault and every model fires somewhere inside it. PA F1 reaches 0.966 —
and it ranks `dense_ae`+eng *above* `ocsvm`+raw, reversing the point-wise order. This is
exactly why PA numbers are quarantined here: they compress away the differences the
point-wise metrics measure. Every `pa_`-prefixed column in `results/metrics.csv` is
inflated by construction.

### Beside the published SKAB leaderboard — **not comparable**

| algorithm (ours, best path) | our F1 | our FAR % | our MAR % | SKAB entry | SKAB F1 | SKAB FAR % | SKAB MAR % |
|---|---|---|---|---|---|---|---|
| `pca_recon` (b) | 0.778 | 8.64 | 26.80 | T-squared+Q (PCA-based) | 0.76 | 26.62 | 24.92 |
| `dense_ae` (a) | 0.874 | 6.42 | 13.79 | Vanilla AE | 0.39 | 2.59 | 75.15 |
| `lstm_ae` (a) | 0.873 | 9.47 | 9.75 | LSTM-AE | 0.74 | 29.96 | 25.92 |
| `iforest` (b) | 0.806 | 8.09 | 23.04 | Isolation forest | 0.29 | 2.56 | 82.89 |
| `ocsvm` (a) | 0.897 | 6.45 | 9.65 | *(no SKAB entry)* | — | — | — |

**These columns must not be read as a like-for-like win.** From SKAB's own
`core/utils.py` and notebooks, their protocol differs on four axes at once:

1. **34 models, not one.** `train_test_split(..., train_size=400, shuffle=False)` is applied
   *per file*: each model is refit on that file's own first 400 points and scored on the
   same file's remainder. That is per-file domain adaptation, and it is precisely what makes
   their numbers immune to the drift documented in Finding 1.
2. **No validation set.** Hyperparameters are hardcoded (e.g. `contamination=0.0005`) and
   there is no held-out threshold selection.
3. **Prediction smoothing.** Their outputs pass through `rolling(3).median()`.
4. **A different test pool.** They evaluate over all 34 files pooled (~35 % anomalous); our
   `session_chrono` test set is 8 files from one session (35.1 % anomalous, similar rate but
   a different and much smaller population).

Our setup is the harder one on axes 1–2 and the narrower one on axis 4. The only defensible
statement is directional: on this session, with one global model and a validation-selected
threshold, PCA-residual and Isolation-Forest detectors land in the same F1 neighbourhood as
their leaderboard entries, and our autoencoders score higher than theirs — but a fair
comparison would require re-running their per-file protocol, which this repo deliberately
does not do.

### Figures

`results/plots/` (57 figures). Per run: `pr_<run>.png` (precision-recall, val vs test with
no-skill baseline) and `scores_<run>.png` (anomaly score over time for three test files,
true anomalies shaded, validation-selected threshold marked). Per split:
`far_vs_recall_<split>.png` — false-alarm rate against achieved test recall with thresholds
swept on validation, which is the central experiment in one picture.

| | |
|---|---|
| ![PR, ocsvm raw](results/plots/pr_session_raw_ocsvm.png) | ![FAR vs recall](results/plots/far_vs_recall_session_chrono.png) |
| Best run: `ocsvm` on raw windows | The central experiment: FAR vs achieved recall |
| ![scores over time](results/plots/scores_session_raw_ocsvm.png) ||
| Score over time, `session_chrono` test files ||

---

## Limitations

Ordered by how much they should change your reading of the numbers.

1. **The headline splits are drift-degenerate, so `session_chrono` carries the argument.**
   `global_chrono` — the strict split, and the one originally intended as headline — yields
   FAR 1.0 for all nine runs. The feature-path comparison is only meaningful on
   `session_chrono`, whose test set is **8 files from a single 3-hour session**. That is a
   narrow base for a general claim about feature engineering.

2. **Matched recall is matched on validation, not on test.** Under val→test drift the
   engineered path lands up to 0.21 lower in test recall, which inflates its apparent FAR
   advantage. The oracle-matched diagnostic corrects for it but uses test labels. There is
   no estimator here that is both blind and unconfounded — that is a genuine limitation of
   the design, not an oversight in the reporting.

3. **`session_chrono` still shifts fault type across the split.** Train and val are
   inlet-valve (`valve1`) files; test is 4 `valve1` plus all 4 outlet-valve (`valve2`) files.
   The fault mechanism in half the test set is unseen in training.

4. **Training data is thin.** 4,672 nominal rows → 3,964 pure-nominal windows on
   `session_chrono` (6,552 → 6,493 on `global_chrono`). The Keras autoencoders in particular
   are training on very little, and their reported epoch counts reflect early stopping on a
   small nominal validation slice.

5. **No hyperparameter search, by design.** Architectures and hyperparameters were fixed
   before results were seen, and no tuning was done afterwards. The comparison is therefore
   between *untuned* representatives of each family; a tuned `ocsvm` or a tuned dense AE
   could move these numbers, and possibly the sign of the small `dense_ae` effect.

6. **Savitzky-Golay denoising is centred**, so it uses `(window−1)/2` future samples within
   its filter window. Fine for offline benchmarking, not deployable. The committed runs use
   causal `rolling_median`; `savgol` is available but not part of the reported grid.

7. **`iforest` and `ocsvm` scores are not reconstruction errors** — they have no
   reconstruction. Their native novelty scores are negated instead
   (`score_is_reconstruction_error` is `False` in their results rows).

8. **`lstm_ae` has no engineered-path counterpart**, since path (b) removes the time axis.
   It appears in the headline table but not in the matched-recall comparison.

9. **The first `window − 1` = 59 points of every segment are unscored** and excluded from all
   metrics — 531 points across the 9 `session_chrono` test segments, 1,416 on
   `global_chrono`. Separately, two segments left over from the long gaps are shorter than
   one window and yield no scored points at all (`test_segments_too_short = 2` on
   `family_chrono`, `val_segments_too_short = 2` on `global_chrono`; both are `other/13.csv`
   fragments of 4 and 6 rows).

10. **Bootstrap CIs rest on 8 test files** (`session_chrono`), resampled with replacement.
    File-level resampling is the right unit given temporal dependence, but 8 units is few —
    the intervals are wide, and "CI excludes zero" here is weaker evidence than the same
    statement over 50 files would be.

11. **Determinism is requested, not guaranteed bit-for-bit.** Seeds are set for `random`,
    `numpy`, Keras and `PYTHONHASHSEED`, and `TF_DETERMINISTIC_OPS=1` is exported, but
    TensorFlow on different hardware or thread counts can still differ in the last digits.
    The sklearn models are exactly reproducible.

12. **Labels on interpolated rows are inherited from the nearest observed sample.** For
    ≤5 s gaps this can shift a fault onset by up to 2 s, which feeds directly into the
    latency numbers.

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
