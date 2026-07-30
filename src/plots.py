"""Result figures: PR curves and score-over-time traces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to results/, never displayed

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from .evaluate import PRCurve, find_events
from .features import WindowSet

FloatArray = npt.NDArray[np.float64]

_ANOMALY_SHADE = "#d62728"
_SCORE_LINE = "#1f3f8f"
_THRESHOLD_LINE = "#e6820e"


def _time_formatter() -> Any:
    """matplotlib's DateFormatter is untyped; isolate the one call site here."""
    formatter: Any = mdates.DateFormatter
    return formatter("%H:%M:%S")


def plot_pr_curves(
    curves: dict[str, PRCurve],
    out_path: Path,
    title: str,
    baseline_rate: float | None = None,
) -> None:
    """Overlay precision-recall curves; the dashed line is the no-skill baseline."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0), constrained_layout=True)
    for label, curve in sorted(curves.items()):
        ax.plot(
            curve.recall,
            curve.precision,
            linewidth=1.8,
            label=f"{label} (AP={curve.average_precision:.3f})",
        )
    if baseline_rate is not None:
        ax.axhline(
            baseline_rate,
            linestyle="--",
            color="#888888",
            linewidth=1.0,
            label=f"no-skill ({baseline_rate:.3f})",
        )
    ax.set_xlabel("Recall (point-wise)")
    ax.set_ylabel("Precision (point-wise)")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scores_over_time(
    windows: WindowSet,
    scores: FloatArray,
    threshold: float,
    out_path: Path,
    title: str,
    files: list[str] | None = None,
    max_panels: int = 3,
) -> None:
    """Anomaly score against time for a few test files, with true anomalies shaded.

    One panel per file because files are independent experiments; plotting them on a
    shared axis would imply continuity that does not exist.
    """
    chosen = files or [str(f) for f in dict.fromkeys(windows.files.tolist())][:max_panels]
    chosen = chosen[:max_panels]
    if not chosen:
        return

    fig, axes = plt.subplots(
        len(chosen), 1, figsize=(11, 2.6 * len(chosen)), constrained_layout=True
    )
    axis_list = np.atleast_1d(axes).tolist()

    for ax, name in zip(axis_list, chosen, strict=True):
        mask = windows.files == name
        subset = windows.subset(mask)
        times = subset.end_ts.astype("datetime64[s]").astype("O")
        ax.plot(times, scores[mask], linewidth=0.9, color=_SCORE_LINE, label="anomaly score")
        ax.axhline(
            threshold,
            color=_THRESHOLD_LINE,
            linestyle="--",
            linewidth=1.2,
            label="threshold (chosen on validation)",
        )
        for event in find_events(subset):
            ax.axvspan(
                times[event.start],
                times[min(event.stop, len(times) - 1)],
                color=_ANOMALY_SHADE,
                alpha=0.15,
                linewidth=0,
            )
        ax.set_title(f"{name}", fontsize=9, loc="left")
        ax.set_ylabel("score")
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.xaxis.set_major_formatter(_time_formatter())

    axis_list[0].legend(loc="upper left", fontsize=8, frameon=False)
    axis_list[-1].set_xlabel("time")
    fig.suptitle(f"{title}  (shaded = true anomaly)", fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_far_vs_recall(
    series: dict[str, tuple[list[float], list[float]]], out_path: Path, title: str
) -> None:
    """False-alarm rate against achieved test recall for the matched-recall comparison."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0), constrained_layout=True)
    for label, (recalls, fars) in sorted(series.items()):
        order = np.argsort(recalls)
        ax.plot(
            np.asarray(recalls)[order],
            np.asarray(fars)[order],
            marker="o",
            markersize=4,
            linewidth=1.6,
            label=label,
        )
    ax.set_xlabel("Achieved test recall (point-wise)")
    ax.set_ylabel("Test false-alarm rate  FP / (FP + TN)")
    ax.set_title(title)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
