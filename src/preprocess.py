"""Switchable denoising, applied per segment before windowing.

Denoising here is a *stateless* filter: nothing is fitted, so applying it to val and test
cannot leak information across splits. Scaling and PCA are the fitted steps and live in
:mod:`src.features`, where they are fit on train only.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import savgol_filter

from .config import PreprocessConfig
from .data import SENSOR_COLUMNS, Segment


def denoise_array(
    values: npt.NDArray[np.float64], cfg: PreprocessConfig
) -> npt.NDArray[np.float64]:
    """Denoise a ``(n_samples, n_channels)`` block column-wise.

    * ``rolling_median`` is **causal**: a trailing window, so the value at time *t* uses
      only samples at or before *t*. The first ``denoise_window - 1`` samples fall back to
      the shortest available window rather than being dropped.
    * ``savgol`` is **centred** and therefore uses ``(denoise_window - 1) / 2`` future
      samples. That is fine for offline benchmarking but is not deployable as-is; the
      README flags it.
    """
    if cfg.denoise == "none":
        return values.astype(np.float64, copy=True)

    window = int(cfg.denoise_window)
    if window < 1:
        raise ValueError(f"denoise_window must be >= 1, got {window}")
    n_samples = values.shape[0]
    if n_samples == 0:
        return values.astype(np.float64, copy=True)

    if cfg.denoise == "rolling_median":
        frame = pd.DataFrame(values)
        smoothed = frame.rolling(window=min(window, n_samples), min_periods=1).median()
        return smoothed.to_numpy(dtype=np.float64)

    if cfg.denoise == "savgol":
        # savgol needs an odd window strictly greater than polyorder, and no longer than
        # the segment. Short segments degrade gracefully to no smoothing.
        effective = min(window, n_samples if n_samples % 2 == 1 else n_samples - 1)
        if effective % 2 == 0:
            effective -= 1
        if effective <= cfg.savgol_polyorder:
            return values.astype(np.float64, copy=True)
        return np.asarray(
            savgol_filter(
                values, window_length=effective, polyorder=cfg.savgol_polyorder, axis=0
            ),
            dtype=np.float64,
        )

    raise ValueError(f"unknown denoise kind {cfg.denoise!r}")  # pragma: no cover


def denoise_segment(segment: Segment, cfg: PreprocessConfig) -> Segment:
    """Return a copy of ``segment`` with its sensor channels denoised; labels untouched."""
    if cfg.denoise == "none":
        return segment
    frame = segment.frame.copy()
    frame.loc[:, list(SENSOR_COLUMNS)] = denoise_array(segment.sensors(), cfg)
    return replace(segment, frame=frame)


def denoise_segments(segments: list[Segment], cfg: PreprocessConfig) -> list[Segment]:
    return [denoise_segment(s, cfg) for s in segments]
