"""Sliding-window segmentation and the two feature paths compared head to head.

Path (a) ``raw``        : windows scaled per channel, nothing else.
Path (b) ``engineered`` : per-window statistics, first/second differences, within-window
                          cross-channel correlations and spectral features, then PCA.

Everything fitted here (``StandardScaler``, ``PCA``) is fit on **train windows only** and
merely applied to val and test.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import numpy.typing as npt
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import FeatureConfig
from .data import SENSOR_COLUMNS, Segment

FloatArray = npt.NDArray[np.float64]
_EPS = 1e-12


@dataclass(frozen=True)
class WindowSet:
    """Windows plus the metadata evaluation needs, all row-aligned.

    A window is labelled two different ways on purpose:

    * :attr:`pure_nominal` — no anomalous point anywhere in the window. Used to select
      **training** windows, so a model never sees a single anomalous sample.
    * :attr:`label` — the label at the window's *last* timestamp. Used for scoring, which
      keeps detection causal: the score at time *t* is derived only from ``[t-W+1, t]``.
    """

    X: FloatArray
    end_ts: npt.NDArray[np.datetime64]
    files: npt.NDArray[np.str_]
    families: npt.NDArray[np.str_]
    seg_keys: npt.NDArray[np.str_]
    label: npt.NDArray[np.int_]
    pure_nominal: npt.NDArray[np.bool_]
    #: Points that never became a window end and so carry no score (the first
    #: ``length - 1`` of each segment, plus stride remainders, plus whole segments
    #: shorter than one window). Reported, never silently dropped.
    n_points_unscored: int
    n_segments_too_short: int

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[2])

    @property
    def window_length(self) -> int:
        return int(self.X.shape[1])

    def subset(self, mask: npt.NDArray[np.bool_]) -> WindowSet:
        return WindowSet(
            X=self.X[mask],
            end_ts=self.end_ts[mask],
            files=self.files[mask],
            families=self.families[mask],
            seg_keys=self.seg_keys[mask],
            label=self.label[mask],
            pure_nominal=self.pure_nominal[mask],
            n_points_unscored=self.n_points_unscored,
            n_segments_too_short=self.n_segments_too_short,
        )


def window_starts(n_samples: int, length: int, stride: int) -> npt.NDArray[np.int_]:
    """Start indices of every full window inside a segment of ``n_samples`` points.

    Boundary behaviour, which the tests pin down:

    * ``n_samples < length`` -> no windows at all (never zero-padded);
    * ``n_samples == length`` -> exactly one window;
    * a trailing remainder shorter than ``length`` is dropped rather than padded.
    """
    if length < 1:
        raise ValueError(f"window length must be >= 1, got {length}")
    if stride < 1:
        raise ValueError(f"window stride must be >= 1, got {stride}")
    if n_samples < length:
        return np.empty(0, dtype=np.int_)
    return np.arange(0, n_samples - length + 1, stride, dtype=np.int_)


def make_windows(segments: list[Segment], length: int, stride: int) -> WindowSet:
    """Cut windows from every segment. Windows never span a segment or file boundary."""
    blocks: list[FloatArray] = []
    end_ts: list[np.datetime64] = []
    files: list[str] = []
    families: list[str] = []
    seg_keys: list[str] = []
    labels: list[int] = []
    pure: list[bool] = []
    n_unscored = 0
    n_too_short = 0

    for segment in segments:
        values = segment.sensors()
        anomaly = segment.anomaly()
        stamps = segment.frame.index.to_numpy(dtype="datetime64[ns]")
        starts = window_starts(len(values), length, stride)
        if len(starts) == 0:
            n_too_short += 1
        n_unscored += len(values) - len(starts)
        if len(starts) == 0:
            continue

        offsets = np.arange(length, dtype=np.int_)
        idx = starts[:, None] + offsets[None, :]
        blocks.append(values[idx])
        ends = starts + length - 1
        end_ts.extend(stamps[ends].tolist())
        files.extend([segment.file] * len(starts))
        families.extend([segment.family] * len(starts))
        seg_keys.extend([segment.key] * len(starts))
        labels.extend(anomaly[ends].tolist())
        pure.extend((anomaly[idx].sum(axis=1) == 0).tolist())

    if blocks:
        stacked = np.concatenate(blocks, axis=0).astype(np.float64)
    else:
        stacked = np.empty((0, length, len(SENSOR_COLUMNS)), dtype=np.float64)

    return WindowSet(
        X=stacked,
        end_ts=np.asarray(end_ts, dtype="datetime64[ns]"),
        files=np.asarray(files, dtype=np.str_),
        families=np.asarray(families, dtype=np.str_),
        seg_keys=np.asarray(seg_keys, dtype=np.str_),
        label=np.asarray(labels, dtype=np.int_),
        pure_nominal=np.asarray(pure, dtype=np.bool_),
        n_points_unscored=n_unscored,
        n_segments_too_short=n_too_short,
    )


# --------------------------------------------------------------------------- #
# Engineered features (stateless; no fitting happens in this section)
# --------------------------------------------------------------------------- #

_STAT_NAMES: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "max",
    "median",
    "iqr",
    "skew",
    "kurtosis",
    "rms",
    "ptp",
    "slope",
    "d1_absmean",
    "d1_std",
    "d2_absmean",
    "d2_std",
)


def _per_channel_stats(X: FloatArray) -> tuple[FloatArray, list[str]]:
    """Per-window, per-channel summary statistics and difference features."""
    q75, q25 = np.percentile(X, [75, 25], axis=1)
    d1 = np.diff(X, n=1, axis=1)
    d2 = np.diff(X, n=2, axis=1) if X.shape[1] > 2 else np.zeros_like(X[:, :1, :])
    with warnings.catch_warnings():
        # SKAB's flow-rate channel is constant across many windows, so the third and
        # fourth moments are genuinely undefined there. engineer_features() maps the
        # resulting NaNs to 0; the precision warning is expected, not a symptom.
        warnings.filterwarnings("ignore", "Precision loss occurred", RuntimeWarning)
        skewness = np.asarray(skew(X, axis=1), dtype=np.float64)
        kurt = np.asarray(kurtosis(X, axis=1), dtype=np.float64)
    parts = [
        X.mean(axis=1),
        X.std(axis=1),
        X.min(axis=1),
        X.max(axis=1),
        np.median(X, axis=1),
        q75 - q25,
        skewness,
        kurt,
        np.sqrt(np.mean(np.square(X), axis=1)),
        X.max(axis=1) - X.min(axis=1),
        X[:, -1, :] - X[:, 0, :],
        np.abs(d1).mean(axis=1),
        d1.std(axis=1),
        np.abs(d2).mean(axis=1),
        d2.std(axis=1),
    ]
    names = [f"{stat}[{ch}]" for stat in _STAT_NAMES for ch in SENSOR_COLUMNS]
    return np.concatenate(parts, axis=1), names


def _spectral(X: FloatArray, n_bands: int) -> tuple[FloatArray, list[str]]:
    """rFFT features per window per channel: centroid, entropy, peak, band powers.

    Windows are mean-centred first so the DC term does not swamp the spectrum.
    """
    length = X.shape[1]
    centred = X - X.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred, axis=1)
    power = np.abs(spectrum) ** 2  # (n, F, C)
    freqs = np.fft.rfftfreq(length, d=1.0)  # cycles per sample at the resampled rate
    total = power.sum(axis=1) + _EPS  # (n, C)

    centroid = np.einsum("nfc,f->nc", power, freqs) / total
    normalised = power / total[:, None, :]
    entropy = -np.sum(normalised * np.log(normalised + _EPS), axis=1) / np.log(
        max(power.shape[1], 2)
    )
    dominant = freqs[np.argmax(power, axis=1)]

    parts = [centroid, entropy, dominant]
    names = [f"{stat}[{ch}]" for stat in ("spec_centroid", "spec_entropy", "spec_peak") for ch in SENSOR_COLUMNS]
    for band, chunk in enumerate(np.array_split(np.arange(power.shape[1]), n_bands)):
        parts.append(power[:, chunk, :].sum(axis=1) / total)
        names.extend([f"spec_band{band}[{ch}]" for ch in SENSOR_COLUMNS])
    return np.concatenate(parts, axis=1), names


def _cross_correlations(X: FloatArray) -> tuple[FloatArray, list[str]]:
    """Within-window Pearson correlation for all channel pairs (28 for 8 channels)."""
    n_channels = X.shape[2]
    centred = X - X.mean(axis=1, keepdims=True)
    cov = np.einsum("nwi,nwj->nij", centred, centred) / X.shape[1]
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    denom = sd[:, :, None] * sd[:, None, :] + _EPS
    corr = cov / denom
    i, j = np.triu_indices(n_channels, k=1)
    names = [f"corr[{a}|{b}]" for a, b in combinations(SENSOR_COLUMNS, 2)]
    return corr[:, i, j], names


def engineer_features(X: FloatArray, cfg: FeatureConfig) -> tuple[FloatArray, list[str]]:
    """Build the engineered feature matrix for windows ``X`` of shape ``(n, W, C)``.

    Zero-variance windows (SKAB's flow-rate channel is frequently constant) make skew,
    kurtosis and correlation undefined; those entries are replaced by 0 so downstream
    scaling and PCA stay finite. The substitution is deliberate, not incidental.
    """
    if X.shape[0] == 0:
        n_features = (
            len(_STAT_NAMES) * X.shape[2]
            + (3 + cfg.n_spectral_bands) * X.shape[2]
            + X.shape[2] * (X.shape[2] - 1) // 2
        )
        return np.empty((0, n_features), dtype=np.float64), []
    stats, stat_names = _per_channel_stats(X)
    spec, spec_names = _spectral(X, cfg.n_spectral_bands)
    corr, corr_names = _cross_correlations(X)
    features = np.concatenate([stats, spec, corr], axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features.astype(np.float64), stat_names + spec_names + corr_names


# --------------------------------------------------------------------------- #
# Fitted feature space
# --------------------------------------------------------------------------- #


@dataclass
class FeatureSpace:
    """A scaler (+ optional PCA) fit on train windows, applied unchanged elsewhere.

    ``raw`` transforms to ``(n, W, C)`` so the LSTM autoencoder keeps its time axis;
    consumers that want a flat matrix call :meth:`matrix`.
    ``engineered`` transforms to ``(n, n_components)``.
    """

    kind: str
    scaler: StandardScaler
    pca: PCA | None
    feature_names: list[str]
    config: FeatureConfig

    @property
    def n_components(self) -> int | None:
        return None if self.pca is None else int(self.pca.n_components_)

    @property
    def explained_variance(self) -> float | None:
        if self.pca is None:
            return None
        return float(self.pca.explained_variance_ratio_.sum())

    def transform(self, windows: WindowSet) -> FloatArray:
        if self.kind == "raw":
            n, length, channels = windows.X.shape
            flat = windows.X.reshape(-1, channels)
            scaled = np.asarray(self.scaler.transform(flat), dtype=np.float64)
            return scaled.reshape(n, length, channels)
        features, _ = engineer_features(windows.X, self.config)
        scaled = np.asarray(self.scaler.transform(features), dtype=np.float64)
        if self.pca is None:
            return scaled
        return np.asarray(self.pca.transform(scaled), dtype=np.float64)

    @staticmethod
    def matrix(transformed: FloatArray) -> FloatArray:
        """Flatten to 2D for models that do not consume sequences."""
        if transformed.ndim == 2:
            return transformed
        return transformed.reshape(transformed.shape[0], -1)


def fit_feature_space(train: WindowSet, cfg: FeatureConfig) -> FeatureSpace:
    """Fit the scaler (and PCA, engineered path only) on training windows alone."""
    if len(train) == 0:
        raise ValueError("cannot fit a feature space on zero training windows")

    if cfg.path == "raw":
        scaler = StandardScaler()
        scaler.fit(train.X.reshape(-1, train.n_channels))
        names = [f"{ch}[t-{train.window_length - 1 - t}]" for t in range(train.window_length) for ch in SENSOR_COLUMNS]
        return FeatureSpace(kind="raw", scaler=scaler, pca=None, feature_names=names, config=cfg)

    features, names = engineer_features(train.X, cfg)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    pca: PCA | None = None
    if cfg.pca_variance is not None:
        pca = PCA(n_components=cfg.pca_variance, svd_solver="full", random_state=0)
        pca.fit(scaled)
    return FeatureSpace(
        kind="engineered", scaler=scaler, pca=pca, feature_names=names, config=cfg
    )
