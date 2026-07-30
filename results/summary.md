## Generated results tables

### Splits used

| split_mode | split | files | rows | interpolated_rows | anomalous_rows | anomaly_frac | onsets | start | end |
|---|---|---|---|---|---|---|---|---|---|
| family_chrono | train | 1 | 6552 | 403 | 0 | 0.000 | 0 | 2020-02-08 13:30:47 | 2020-02-08 15:19:58 |
| family_chrono | val | 18 | 22113 | 1021 | 6679 | 0.302 | 17 | 2020-02-08 15:19:59 | 2020-03-09 16:36:30 |
| family_chrono | test | 17 | 20178 | 1185 | 7160 | 0.355 | 17 | 2020-02-08 17:47:44 | 2020-03-09 17:14:09 |
| global_chrono | train | 1 | 6552 | 403 | 0 | 0.000 | 0 | 2020-02-08 13:30:47 | 2020-02-08 15:19:58 |
| global_chrono | val | 15 | 18679 | 1066 | 5612 | 0.300 | 14 | 2020-02-08 15:19:59 | 2020-03-01 17:20:49 |
| global_chrono | test | 20 | 23612 | 1140 | 8227 | 0.348 | 20 | 2020-03-09 10:14:33 | 2020-03-09 17:14:09 |
| session_chrono | train | 6 | 4672 | 204 | 0 | 0.000 | 0 | 2020-03-09 10:14:33 | 2020-03-09 12:14:35 |
| session_chrono | val | 6 | 7138 | 311 | 2524 | 0.354 | 6 | 2020-03-09 12:14:36 | 2020-03-09 14:14:39 |
| session_chrono | test | 8 | 9399 | 518 | 3300 | 0.351 | 8 | 2020-03-09 14:14:40 | 2020-03-09 17:14:09 |

### `session_chrono` — test-set headline metrics (point-wise, raw)

| model | feature path | precision | recall | F1 | PR-AUC | FAR | latency median | events detected |
|---|---|---|---|---|---|---|---|---|
| `dense_ae` | (b) eng+PCA | 0.916 | 0.776 | **0.841** | 0.924 | 0.0409 | 59 s | 8/8 |
| `dense_ae` | (a) raw | 0.886 | 0.862 | **0.874** | 0.940 | 0.0642 | 52 s | 8/8 |
| `iforest` | (b) eng+PCA | 0.846 | 0.770 | **0.806** | 0.896 | 0.0809 | 58 s | 8/8 |
| `iforest` | (a) raw | 0.648 | 0.826 | **0.726** | 0.806 | 0.2588 | 12 s | 8/8 |
| `lstm_ae` | (a) raw | 0.846 | 0.903 | **0.873** | 0.951 | 0.0947 | 33 s | 8/8 |
| `ocsvm` | (b) eng+PCA | 0.869 | 0.772 | **0.818** | 0.909 | 0.0670 | 60 s | 8/8 |
| `ocsvm` | (a) raw | 0.890 | 0.903 | **0.897** | 0.948 | 0.0645 | 43 s | 8/8 |
| `pca_recon` | (b) eng+PCA | 0.830 | 0.732 | **0.778** | 0.864 | 0.0864 | 56 s | 8/8 |
| `pca_recon` | (a) raw | 0.370 | 1.000 | **0.540** | 0.796 | 0.9813 | 0 s | 8/8 |

### `session_chrono` — point-wise (PW) vs point-adjusted (PA)

Point adjustment credits an entire true anomaly segment once any single point
in it fires. It inflates recall heavily and is shown only beside the raw
point-wise numbers.

| model | feature path | PW precision | PA precision | PW recall | PA recall | PW F1 | PA F1 |
|---|---|---|---|---|---|---|---|
| `dense_ae` | (b) eng+PCA | 0.916 | 0.934 | 0.776 | 1.000 | 0.841 | 0.966 |
| `dense_ae` | (a) raw | 0.886 | 0.900 | 0.862 | 1.000 | 0.874 | 0.947 |
| `iforest` | (b) eng+PCA | 0.846 | 0.877 | 0.770 | 1.000 | 0.806 | 0.934 |
| `iforest` | (a) raw | 0.648 | 0.690 | 0.826 | 1.000 | 0.726 | 0.817 |
| `lstm_ae` | (a) raw | 0.846 | 0.859 | 0.903 | 1.000 | 0.873 | 0.924 |
| `ocsvm` | (b) eng+PCA | 0.869 | 0.896 | 0.772 | 1.000 | 0.818 | 0.945 |
| `ocsvm` | (a) raw | 0.890 | 0.899 | 0.903 | 1.000 | 0.897 | 0.947 |
| `pca_recon` | (b) eng+PCA | 0.830 | 0.870 | 0.732 | 1.000 | 0.778 | 0.930 |
| `pca_recon` | (a) raw | 0.370 | 0.370 | 1.000 | 1.000 | 0.540 | 0.540 |

### `session_chrono` — beside the published SKAB leaderboard

| algorithm (ours) | our F1 | our FAR % | our MAR % | SKAB entry | SKAB F1 | SKAB FAR % | SKAB MAR % | comparable? |
|---|---|---|---|---|---|---|---|---|
| `pca_recon` ((b) eng+PCA) | 0.778 | 8.64 | 26.80 | T-squared+Q (PCA-based) | 0.76 | 26.62 | 24.92 | **no** |
| `dense_ae` ((a) raw) | 0.874 | 6.42 | 13.79 | Vanilla AE | 0.39 | 2.59 | 75.15 | **no** |
| `lstm_ae` ((a) raw) | 0.873 | 9.47 | 9.75 | LSTM-AE | 0.74 | 29.96 | 25.92 | **no** |
| `iforest` ((b) eng+PCA) | 0.806 | 8.09 | 23.04 | Isolation forest | 0.29 | 2.56 | 82.89 | **no** |
| `ocsvm` ((a) raw) | 0.897 | 6.45 | 9.65 | (no SKAB entry) | — | — | — | **no** |

### `global_chrono` — test-set headline metrics (point-wise, raw)

| model | feature path | precision | recall | F1 | PR-AUC | FAR | latency median | events detected |
|---|---|---|---|---|---|---|---|---|
| `dense_ae` | (b) eng+PCA | 0.363 | 1.000 | **0.532** | 0.336 | 1.0000 | 0 s | 21/21 |
| `dense_ae` | (a) raw | 0.363 | 1.000 | **0.532** | 0.349 | 1.0000 | 0 s | 21/21 |
| `iforest` | (b) eng+PCA | 0.363 | 1.000 | **0.532** | 0.400 | 1.0000 | 0 s | 21/21 |
| `iforest` | (a) raw | 0.363 | 1.000 | **0.532** | 0.372 | 1.0000 | 0 s | 21/21 |
| `lstm_ae` | (a) raw | 0.363 | 1.000 | **0.532** | 0.650 | 1.0000 | 0 s | 21/21 |
| `ocsvm` | (b) eng+PCA | 0.363 | 1.000 | **0.532** | 0.363 | 1.0000 | 0 s | 21/21 |
| `ocsvm` | (a) raw | 0.363 | 1.000 | **0.532** | 0.363 | 1.0000 | 0 s | 21/21 |
| `pca_recon` | (b) eng+PCA | 0.363 | 1.000 | **0.532** | 0.342 | 1.0000 | 0 s | 21/21 |
| `pca_recon` | (a) raw | 0.363 | 1.000 | **0.532** | 0.424 | 1.0000 | 0 s | 21/21 |

### `global_chrono` — point-wise (PW) vs point-adjusted (PA)

Point adjustment credits an entire true anomaly segment once any single point
in it fires. It inflates recall heavily and is shown only beside the raw
point-wise numbers.

| model | feature path | PW precision | PA precision | PW recall | PA recall | PW F1 | PA F1 |
|---|---|---|---|---|---|---|---|
| `dense_ae` | (b) eng+PCA | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `dense_ae` | (a) raw | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `iforest` | (b) eng+PCA | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `iforest` | (a) raw | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `lstm_ae` | (a) raw | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `ocsvm` | (b) eng+PCA | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `ocsvm` | (a) raw | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `pca_recon` | (b) eng+PCA | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |
| `pca_recon` | (a) raw | 0.363 | 0.363 | 1.000 | 1.000 | 0.532 | 0.532 |

### `global_chrono` — beside the published SKAB leaderboard

| algorithm (ours) | our F1 | our FAR % | our MAR % | SKAB entry | SKAB F1 | SKAB FAR % | SKAB MAR % | comparable? |
|---|---|---|---|---|---|---|---|---|
| `pca_recon` ((b) eng+PCA) | 0.532 | 100.00 | 0.00 | T-squared+Q (PCA-based) | 0.76 | 26.62 | 24.92 | **no** |
| `dense_ae` ((b) eng+PCA) | 0.532 | 100.00 | 0.00 | Vanilla AE | 0.39 | 2.59 | 75.15 | **no** |
| `lstm_ae` ((a) raw) | 0.532 | 100.00 | 0.00 | LSTM-AE | 0.74 | 29.96 | 25.92 | **no** |
| `iforest` ((b) eng+PCA) | 0.532 | 100.00 | 0.00 | Isolation forest | 0.29 | 2.56 | 82.89 | **no** |
| `ocsvm` ((b) eng+PCA) | 0.532 | 100.00 | 0.00 | (no SKAB entry) | — | — | — | **no** |

### `family_chrono` — test-set headline metrics (point-wise, raw)

| model | feature path | precision | recall | F1 | PR-AUC | FAR | latency median | events detected |
|---|---|---|---|---|---|---|---|---|
| `dense_ae` | (b) eng+PCA | 0.423 | 0.655 | **0.514** | 0.467 | 0.5299 | 0 s | 15/18 |
| `dense_ae` | (a) raw | 0.375 | 0.927 | **0.534** | 0.365 | 0.9149 | 0 s | 18/18 |
| `iforest` | (b) eng+PCA | 0.393 | 0.790 | **0.525** | 0.470 | 0.7245 | 0 s | 18/18 |
| `iforest` | (a) raw | 0.380 | 0.994 | **0.549** | 0.399 | 0.9629 | 0 s | 18/18 |
| `lstm_ae` | (a) raw | 0.373 | 0.593 | **0.458** | 0.647 | 0.5911 | 0 s | 10/18 |
| `ocsvm` | (b) eng+PCA | 0.391 | 0.786 | **0.522** | 0.390 | 0.7267 | 0 s | 17/18 |
| `ocsvm` | (a) raw | 0.377 | 0.972 | **0.543** | 0.380 | 0.9548 | 0 s | 18/18 |
| `pca_recon` | (b) eng+PCA | 0.386 | 0.759 | **0.512** | 0.382 | 0.7156 | 0 s | 17/18 |
| `pca_recon` | (a) raw | 0.383 | 0.778 | **0.513** | 0.436 | 0.7427 | 0 s | 17/18 |

### `family_chrono` — point-wise (PW) vs point-adjusted (PA)

Point adjustment credits an entire true anomaly segment once any single point
in it fires. It inflates recall heavily and is shown only beside the raw
point-wise numbers.

| model | feature path | PW precision | PA precision | PW recall | PA recall | PW F1 | PA F1 |
|---|---|---|---|---|---|---|---|
| `dense_ae` | (b) eng+PCA | 0.423 | 0.477 | 0.655 | 0.815 | 0.514 | 0.602 |
| `dense_ae` | (a) raw | 0.375 | 0.393 | 0.927 | 1.000 | 0.534 | 0.565 |
| `iforest` | (b) eng+PCA | 0.393 | 0.450 | 0.790 | 1.000 | 0.525 | 0.621 |
| `iforest` | (a) raw | 0.380 | 0.381 | 0.994 | 1.000 | 0.549 | 0.552 |
| `lstm_ae` | (a) raw | 0.373 | 0.373 | 0.593 | 0.593 | 0.458 | 0.458 |
| `ocsvm` | (b) eng+PCA | 0.391 | 0.432 | 0.786 | 0.933 | 0.522 | 0.591 |
| `ocsvm` | (a) raw | 0.377 | 0.383 | 0.972 | 1.000 | 0.543 | 0.554 |
| `pca_recon` | (b) eng+PCA | 0.386 | 0.436 | 0.759 | 0.933 | 0.512 | 0.594 |
| `pca_recon` | (a) raw | 0.383 | 0.422 | 0.778 | 0.913 | 0.513 | 0.577 |

### `family_chrono` — beside the published SKAB leaderboard

| algorithm (ours) | our F1 | our FAR % | our MAR % | SKAB entry | SKAB F1 | SKAB FAR % | SKAB MAR % | comparable? |
|---|---|---|---|---|---|---|---|---|
| `pca_recon` ((a) raw) | 0.513 | 74.27 | 22.24 | T-squared+Q (PCA-based) | 0.76 | 26.62 | 24.92 | **no** |
| `dense_ae` ((a) raw) | 0.534 | 91.49 | 7.32 | Vanilla AE | 0.39 | 2.59 | 75.15 | **no** |
| `lstm_ae` ((a) raw) | 0.458 | 59.11 | 40.70 | LSTM-AE | 0.74 | 29.96 | 25.92 | **no** |
| `iforest` ((a) raw) | 0.549 | 96.29 | 0.62 | Isolation forest | 0.29 | 2.56 | 82.89 | **no** |
| `ocsvm` ((a) raw) | 0.543 | 95.48 | 2.79 | (no SKAB entry) | — | — | — | **no** |

### Matched-recall comparison

#### `family_chrono` — validation-matched recall (primary, no test tuning)

| model | target recall (val) | test recall raw / eng | test FAR raw | test FAR eng | ΔFAR (eng − raw) | 95% CI | resolves? |
|---|---|---|---|---|---|---|---|
| dense_ae | 0.3 | 0.447 / 0.095 | 0.4061 | 0.0485 | -0.3576 | [-0.5816, -0.1571] | yes — lower FAR |
| dense_ae | 0.4 | 0.571 / 0.302 | 0.5850 | 0.1886 | -0.3964 | [-0.5867, -0.1927] | yes — lower FAR |
| dense_ae | 0.5 | 0.593 / 0.438 | 0.5911 | 0.2565 | -0.3346 | [-0.5095, -0.1547] | yes — lower FAR |
| dense_ae | 0.6 | 0.593 / 0.539 | 0.5911 | 0.3399 | -0.2512 | [-0.3949, -0.1007] | yes — lower FAR |
| dense_ae | 0.7 | 0.593 / 0.625 | 0.5911 | 0.4400 | -0.1511 | [-0.2517, -0.0390] | yes — lower FAR |
| dense_ae | 0.8 | 0.593 / 0.660 | 0.5911 | 0.5488 | -0.0423 | [-0.1032, +0.0316] | no — CI spans 0 |
| iforest | 0.3 | 0.335 / 0.162 | 0.2942 | 0.0744 | -0.2199 | [-0.3368, -0.0958] | yes — lower FAR |
| iforest | 0.4 | 0.440 / 0.277 | 0.3968 | 0.1585 | -0.2383 | [-0.3645, -0.1076] | yes — lower FAR |
| iforest | 0.5 | 0.524 / 0.367 | 0.4962 | 0.2441 | -0.2521 | [-0.3819, -0.1182] | yes — lower FAR |
| iforest | 0.6 | 0.618 / 0.466 | 0.6175 | 0.3347 | -0.2828 | [-0.4071, -0.1474] | yes — lower FAR |
| iforest | 0.7 | 0.811 / 0.565 | 0.7741 | 0.4439 | -0.3302 | [-0.4497, -0.2253] | yes — lower FAR |
| iforest | 0.8 | 0.954 / 0.684 | 0.8888 | 0.5716 | -0.3172 | [-0.4580, -0.1868] | yes — lower FAR |
| ocsvm | 0.3 | 0.762 / 0.764 | 0.7415 | 0.6989 | -0.0426 | [-0.1070, +0.0016] | no — CI spans 0 |
| ocsvm | 0.4 | 0.762 / 0.764 | 0.7415 | 0.6989 | -0.0426 | [-0.1070, +0.0016] | no — CI spans 0 |
| ocsvm | 0.5 | 0.762 / 0.764 | 0.7415 | 0.6989 | -0.0426 | [-0.1070, +0.0016] | no — CI spans 0 |
| ocsvm | 0.6 | 0.762 / 0.764 | 0.7415 | 0.6989 | -0.0426 | [-0.1070, +0.0016] | no — CI spans 0 |
| ocsvm | 0.7 | 0.762 / 0.764 | 0.7415 | 0.6989 | -0.0426 | [-0.1070, +0.0016] | no — CI spans 0 |
| ocsvm | 0.8 | 0.762 / 0.764 | 0.7415 | 0.6989 | -0.0426 | [-0.1070, +0.0016] | no — CI spans 0 |
| pca_recon | 0.3 | 0.622 / 0.060 | 0.6043 | 0.0775 | -0.5268 | [-0.7414, -0.3085] | yes — lower FAR |
| pca_recon | 0.4 | 0.633 / 0.223 | 0.6102 | 0.2078 | -0.4023 | [-0.5780, -0.2300] | yes — lower FAR |
| pca_recon | 0.5 | 0.635 / 0.411 | 0.6112 | 0.3757 | -0.2355 | [-0.3599, -0.1150] | yes — lower FAR |
| pca_recon | 0.6 | 0.642 / 0.518 | 0.6153 | 0.5007 | -0.1147 | [-0.1872, -0.0500] | yes — lower FAR |
| pca_recon | 0.7 | 0.645 / 0.587 | 0.6169 | 0.5769 | -0.0401 | [-0.0712, -0.0142] | yes — lower FAR |
| pca_recon | 0.8 | 0.681 / 0.619 | 0.6577 | 0.6037 | -0.0540 | [-0.1138, -0.0100] | yes — lower FAR |

#### `global_chrono` — validation-matched recall (primary, no test tuning)

| model | target recall (val) | test recall raw / eng | test FAR raw | test FAR eng | ΔFAR (eng − raw) | 95% CI | resolves? |
|---|---|---|---|---|---|---|---|
| dense_ae | 0.3 | 1.000 / 0.000 | 1.0000 | 0.0000 | -1.0000 | [-1.0000, -1.0000] | yes — lower FAR |
| dense_ae | 0.4 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| dense_ae | 0.5 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| dense_ae | 0.6 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| dense_ae | 0.7 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| dense_ae | 0.8 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| iforest | 0.3 | 1.000 / 0.010 | 1.0000 | 0.0115 | -0.9885 | [-0.9941, -0.9814] | yes — lower FAR |
| iforest | 0.4 | 1.000 / 0.154 | 1.0000 | 0.1190 | -0.8810 | [-0.9036, -0.8572] | yes — lower FAR |
| iforest | 0.5 | 1.000 / 0.960 | 1.0000 | 0.9236 | -0.0764 | [-0.0984, -0.0556] | yes — lower FAR |
| iforest | 0.6 | 1.000 / 0.999 | 1.0000 | 0.9994 | -0.0006 | [-0.0014, +0.0000] | no — CI spans 0 |
| iforest | 0.7 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| iforest | 0.8 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| ocsvm | 0.3 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| ocsvm | 0.4 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| ocsvm | 0.5 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| ocsvm | 0.6 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| ocsvm | 0.7 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| ocsvm | 0.8 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| pca_recon | 0.3 | 1.000 / 0.000 | 1.0000 | 0.0000 | -1.0000 | [-1.0000, -1.0000] | yes — lower FAR |
| pca_recon | 0.4 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| pca_recon | 0.5 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| pca_recon | 0.6 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| pca_recon | 0.7 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |
| pca_recon | 0.8 | 1.000 / 1.000 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | no — CI spans 0 |

#### `session_chrono` — validation-matched recall (primary, no test tuning)

| model | target recall (val) | test recall raw / eng | test FAR raw | test FAR eng | ΔFAR (eng − raw) | 95% CI | resolves? |
|---|---|---|---|---|---|---|---|
| dense_ae | 0.3 | 0.709 / 0.492 | 0.0085 | 0.0000 | -0.0085 | [-0.0160, -0.0022] | yes — lower FAR |
| dense_ae | 0.4 | 0.733 / 0.589 | 0.0101 | 0.0052 | -0.0050 | [-0.0089, -0.0014] | yes — lower FAR |
| dense_ae | 0.5 | 0.742 / 0.607 | 0.0114 | 0.0076 | -0.0037 | [-0.0080, -0.0007] | yes — lower FAR |
| dense_ae | 0.6 | 0.761 / 0.618 | 0.0153 | 0.0078 | -0.0075 | [-0.0127, -0.0028] | yes — lower FAR |
| dense_ae | 0.7 | 0.792 / 0.740 | 0.0185 | 0.0133 | -0.0052 | [-0.0092, -0.0012] | yes — lower FAR |
| dense_ae | 0.8 | 0.829 / 0.758 | 0.0236 | 0.0311 | +0.0075 | [-0.0064, +0.0308] | no — CI spans 0 |
| iforest | 0.3 | 0.402 / 0.423 | 0.0284 | 0.0036 | -0.0249 | [-0.0520, -0.0016] | yes — lower FAR |
| iforest | 0.4 | 0.596 / 0.585 | 0.0816 | 0.0082 | -0.0734 | [-0.1652, +0.0032] | no — CI spans 0 |
| iforest | 0.5 | 0.680 / 0.616 | 0.1232 | 0.0105 | -0.1127 | [-0.2495, -0.0078] | yes — lower FAR |
| iforest | 0.6 | 0.728 / 0.659 | 0.1637 | 0.0119 | -0.1518 | [-0.3192, -0.0230] | yes — lower FAR |
| iforest | 0.7 | 0.788 / 0.738 | 0.2170 | 0.0334 | -0.1836 | [-0.3492, -0.0484] | yes — lower FAR |
| iforest | 0.8 | 0.882 / 0.781 | 0.3246 | 0.1040 | -0.2206 | [-0.3230, -0.1058] | yes — lower FAR |
| ocsvm | 0.3 | 0.563 / 0.509 | 0.0011 | 0.0012 | +0.0002 | [-0.0019, +0.0019] | no — CI spans 0 |
| ocsvm | 0.4 | 0.594 / 0.579 | 0.0037 | 0.0037 | +0.0000 | [-0.0021, +0.0015] | no — CI spans 0 |
| ocsvm | 0.5 | 0.615 / 0.607 | 0.0069 | 0.0080 | +0.0011 | [+0.0003, +0.0021] | yes — higher FAR |
| ocsvm | 0.6 | 0.660 / 0.637 | 0.0089 | 0.0084 | -0.0005 | [-0.0031, +0.0012] | no — CI spans 0 |
| ocsvm | 0.7 | 0.749 / 0.738 | 0.0151 | 0.0135 | -0.0016 | [-0.0044, +0.0007] | no — CI spans 0 |
| ocsvm | 0.8 | 0.883 / 0.765 | 0.0379 | 0.0549 | +0.0171 | [-0.0298, +0.0866] | no — CI spans 0 |
| pca_recon | 0.3 | 0.657 / 0.443 | 0.1610 | 0.0037 | -0.1573 | [-0.2617, -0.0747] | yes — lower FAR |
| pca_recon | 0.4 | 0.719 / 0.559 | 0.2286 | 0.0092 | -0.2193 | [-0.3551, -0.1103] | yes — lower FAR |
| pca_recon | 0.5 | 0.772 / 0.623 | 0.2968 | 0.0110 | -0.2858 | [-0.4398, -0.1621] | yes — lower FAR |
| pca_recon | 0.6 | 0.848 / 0.665 | 0.3829 | 0.0222 | -0.3606 | [-0.4977, -0.2378] | yes — lower FAR |
| pca_recon | 0.7 | 0.916 / 0.729 | 0.4986 | 0.0823 | -0.4163 | [-0.5266, -0.2929] | yes — lower FAR |
| pca_recon | 0.8 | 0.962 / 0.822 | 0.6630 | 0.3336 | -0.3294 | [-0.4528, -0.1862] | yes — lower FAR |
