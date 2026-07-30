"""Metrics, threshold selection, detection latency, and the file-level bootstrap.

Conventions used throughout, and stated in the README so no number is ambiguous:

* One window -> one scored timestamp (the window's **last** timestamp). "Point-wise"
  metrics are therefore computed over scored timestamps; the first ``window - 1`` points
  of each segment are unscored and excluded, and that count is reported.
* Headline metrics are precision, recall, F1, PR-AUC and **FAR = FP / (FP + TN)**, the
  fraction of nominal points that raise an alarm. Accuracy is deliberately absent: at
  ~35 % anomalous it rewards nothing useful.
* Point-adjusted (PA) metrics are reported **alongside** raw point-wise ones and never
  instead of them. PA marks an entire true anomaly segment as detected if any single
  point in it fires, which inflates recall heavily.
* Thresholds are always chosen on validation and applied unchanged to test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, precision_recall_curve

from .features import WindowSet

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Contingency:
    """Point-wise confusion counts, with the headline rates derived from them."""

    tp: int
    fp: int
    tn: int
    fn: int

    def __add__(self, other: Contingency) -> Contingency:
        return Contingency(
            self.tp + other.tp, self.fp + other.fp, self.tn + other.tn, self.fn + other.fn
        )

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return float(self.tp / denom) if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return float(self.tp / denom) if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return float(2 * p * r / (p + r)) if (p + r) else 0.0

    @property
    def false_alarm_rate(self) -> float:
        """FP / (FP + TN): the share of nominal points that raise an alarm."""
        denom = self.fp + self.tn
        return float(self.fp / denom) if denom else 0.0

    @property
    def missed_alarm_rate(self) -> float:
        """FN / (FN + TP), reported because SKAB's leaderboard quotes MAR."""
        denom = self.fn + self.tp
        return float(self.fn / denom) if denom else 0.0


def contingency(y_true: IntArray, y_pred: IntArray) -> Contingency:
    truth = y_true.astype(bool)
    pred = y_pred.astype(bool)
    return Contingency(
        tp=int(np.sum(truth & pred)),
        fp=int(np.sum(~truth & pred)),
        tn=int(np.sum(~truth & ~pred)),
        fn=int(np.sum(truth & ~pred)),
    )


# --------------------------------------------------------------------------- #
# Anomaly events (contiguous label runs), used for latency and point adjustment
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AnomalyEvent:
    """A contiguous run of anomalous scored points inside one segment."""

    seg_key: str
    file: str
    start: int
    stop: int  # exclusive
    onset_ts: np.datetime64

    @property
    def length(self) -> int:
        return self.stop - self.start


def find_events(windows: WindowSet) -> list[AnomalyEvent]:
    """Locate anomaly events, never merging runs across a segment boundary."""
    events: list[AnomalyEvent] = []
    label = windows.label.astype(bool)
    n = label.size
    if n == 0:
        return events

    seg_keys = windows.seg_keys
    start: int | None = None
    for i in range(n):
        new_segment = i > 0 and seg_keys[i] != seg_keys[i - 1]
        if start is not None and (new_segment or not label[i]):
            events.append(
                AnomalyEvent(
                    seg_key=str(seg_keys[start]),
                    file=str(windows.files[start]),
                    start=start,
                    stop=i,
                    onset_ts=windows.end_ts[start],
                )
            )
            start = None
        if label[i] and start is None:
            start = i
    if start is not None:
        events.append(
            AnomalyEvent(
                seg_key=str(seg_keys[start]),
                file=str(windows.files[start]),
                start=start,
                stop=n,
                onset_ts=windows.end_ts[start],
            )
        )
    return events


def point_adjust(y_pred: IntArray, events: list[AnomalyEvent]) -> IntArray:
    """Standard point adjustment: one hit inside an event marks the whole event detected.

    False positives outside events are left untouched. Reported only next to the raw
    point-wise numbers, which is the whole reason this function is separate.
    """
    adjusted = y_pred.copy()
    for event in events:
        if adjusted[event.start : event.stop].any():
            adjusted[event.start : event.stop] = 1
    return adjusted


# --------------------------------------------------------------------------- #
# Detection latency
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LatencyStats:
    n_events: int
    n_detected: int
    median_s: float | None
    mean_s: float | None
    p25_s: float | None
    p75_s: float | None
    max_s: float | None
    per_event_s: tuple[float | None, ...]

    @property
    def detection_rate(self) -> float:
        return float(self.n_detected / self.n_events) if self.n_events else 0.0


def detection_latency(
    windows: WindowSet, y_pred: IntArray, events: list[AnomalyEvent]
) -> LatencyStats:
    """Seconds from each anomaly onset to the first alarm inside that event.

    Because scores are attributed to a window's last timestamp, the earliest possible
    alarm is at the onset itself, so latency is never negative. Events with no alarm at
    all are counted as missed rather than being dropped from the average -- a good median
    over a handful of easy events would otherwise hide the misses.
    """
    per_event: list[float | None] = []
    for event in events:
        window_pred = y_pred[event.start : event.stop].astype(bool)
        hits = np.flatnonzero(window_pred)
        if hits.size == 0:
            per_event.append(None)
            continue
        first = windows.end_ts[event.start + int(hits[0])]
        delta = (first - event.onset_ts) / np.timedelta64(1, "s")
        per_event.append(float(delta))

    detected = [v for v in per_event if v is not None]
    if detected:
        array = np.asarray(detected, dtype=np.float64)
        stats = (
            float(np.median(array)),
            float(np.mean(array)),
            float(np.percentile(array, 25)),
            float(np.percentile(array, 75)),
            float(np.max(array)),
        )
    else:
        stats = (None, None, None, None, None)  # type: ignore[assignment]
    return LatencyStats(
        n_events=len(events),
        n_detected=len(detected),
        median_s=stats[0],
        mean_s=stats[1],
        p25_s=stats[2],
        p75_s=stats[3],
        max_s=stats[4],
        per_event_s=tuple(per_event),
    )


# --------------------------------------------------------------------------- #
# Threshold selection (validation only)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PRCurve:
    precision: FloatArray
    recall: FloatArray
    thresholds: FloatArray
    average_precision: float


def pr_curve(y_true: IntArray, scores: FloatArray) -> PRCurve:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    return PRCurve(
        precision=np.asarray(precision, dtype=np.float64),
        recall=np.asarray(recall, dtype=np.float64),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        average_precision=float(average_precision_score(y_true, scores)),
    )


def select_threshold_f1(y_true: IntArray, scores: FloatArray) -> tuple[float, float]:
    """Threshold maximising F1 on the given (validation) split, and that F1."""
    curve = pr_curve(y_true, scores)
    # precision_recall_curve returns one more precision/recall point than thresholds.
    precision = curve.precision[:-1]
    recall = curve.recall[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(
            (precision + recall) > 0, 2 * precision * recall / (precision + recall), 0.0
        )
    if f1.size == 0:
        return float(np.max(scores)), 0.0
    best = int(np.argmax(f1))
    return float(curve.thresholds[best]), float(f1[best])


def select_threshold_at_recall(
    y_true: IntArray, scores: FloatArray, target_recall: float
) -> float:
    """Highest threshold that still reaches ``target_recall``.

    Highest, not lowest: among thresholds meeting the recall target, the largest one
    raises the fewest false alarms, which is the operating point a plant engineer would
    actually pick.
    """
    curve = pr_curve(y_true, scores)
    recall = curve.recall[:-1]
    eligible = np.flatnonzero(recall >= target_recall)
    if eligible.size == 0:
        # Not even "flag everything" reaches the target (possible only if the split has
        # no positives). Fall back to the most permissive threshold.
        return float(np.min(scores))
    return float(curve.thresholds[int(eligible[-1])])


def apply_threshold(scores: FloatArray, threshold: float) -> IntArray:
    return (scores >= threshold).astype(np.int_)


# --------------------------------------------------------------------------- #
# Bootstrap over test files
# --------------------------------------------------------------------------- #

Statistic = Literal["far", "recall", "precision", "f1"]


@dataclass(frozen=True)
class BootstrapResult:
    point_estimate: float
    lo: float
    hi: float
    alpha: float
    draws: int

    @property
    def straddles_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def format(self, digits: int = 4) -> str:
        return f"{self.point_estimate:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def per_file_contingency(
    files: npt.NDArray[np.str_], y_true: IntArray, y_pred: IntArray
) -> dict[str, Contingency]:
    """Confusion counts per source file, the unit the bootstrap resamples."""
    out: dict[str, Contingency] = {}
    for name in np.unique(files):
        mask = files == name
        out[str(name)] = contingency(y_true[mask], y_pred[mask])
    return out


def _statistic(counts: Contingency, statistic: Statistic) -> float:
    if statistic == "far":
        return counts.false_alarm_rate
    if statistic == "recall":
        return counts.recall
    if statistic == "precision":
        return counts.precision
    return counts.f1


def bootstrap_difference(
    counts_a: dict[str, Contingency],
    counts_b: dict[str, Contingency],
    statistic: Statistic = "far",
    draws: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    """Percentile CI for ``statistic(b) - statistic(a)``, resampling **whole test files**.

    Files are the resampling unit rather than individual points: consecutive points in a
    time series are strongly dependent, so a point-level bootstrap would report a
    confidence interval several times too narrow.
    """
    names = sorted(set(counts_a) & set(counts_b))
    if not names:
        raise ValueError("no files in common between the two prediction sets")
    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=np.float64)
    n = len(names)
    for draw in range(draws):
        picks = rng.integers(0, n, size=n)
        total_a = Contingency(0, 0, 0, 0)
        total_b = Contingency(0, 0, 0, 0)
        for pick in picks:
            name = names[int(pick)]
            total_a = total_a + counts_a[name]
            total_b = total_b + counts_b[name]
        deltas[draw] = _statistic(total_b, statistic) - _statistic(total_a, statistic)

    observed_a = sum((counts_a[n_] for n_ in names[1:]), counts_a[names[0]])
    observed_b = sum((counts_b[n_] for n_ in names[1:]), counts_b[names[0]])
    return BootstrapResult(
        point_estimate=_statistic(observed_b, statistic) - _statistic(observed_a, statistic),
        lo=float(np.percentile(deltas, 100 * alpha / 2)),
        hi=float(np.percentile(deltas, 100 * (1 - alpha / 2))),
        alpha=alpha,
        draws=draws,
    )


def bootstrap_statistic(
    counts: dict[str, Contingency],
    statistic: Statistic = "far",
    draws: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    """Percentile CI for a single statistic, resampling whole test files."""
    names = sorted(counts)
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=np.float64)
    n = len(names)
    for draw in range(draws):
        picks = rng.integers(0, n, size=n)
        total = Contingency(0, 0, 0, 0)
        for pick in picks:
            total = total + counts[names[int(pick)]]
        values[draw] = _statistic(total, statistic)
    observed = sum((counts[n_] for n_ in names[1:]), counts[names[0]])
    return BootstrapResult(
        point_estimate=_statistic(observed, statistic),
        lo=float(np.percentile(values, 100 * alpha / 2)),
        hi=float(np.percentile(values, 100 * (1 - alpha / 2))),
        alpha=alpha,
        draws=draws,
    )


# --------------------------------------------------------------------------- #
# Full evaluation of one operating point
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Evaluation:
    """Everything measured at one threshold on one split."""

    split: str
    threshold: float
    n_points: int
    n_positive: int
    raw: Contingency
    pa: Contingency
    pr_auc: float
    latency: LatencyStats
    n_points_unscored: int
    n_segments_too_short: int

    def as_row(self, prefix: str = "") -> dict[str, float | int | None]:
        """Flatten for the metrics CSV. ``pa_`` marks point-adjusted values."""
        return {
            f"{prefix}threshold": self.threshold,
            f"{prefix}n_points": self.n_points,
            f"{prefix}n_positive": self.n_positive,
            f"{prefix}precision": self.raw.precision,
            f"{prefix}recall": self.raw.recall,
            f"{prefix}f1": self.raw.f1,
            f"{prefix}pr_auc": self.pr_auc,
            f"{prefix}far": self.raw.false_alarm_rate,
            f"{prefix}mar": self.raw.missed_alarm_rate,
            f"{prefix}tp": self.raw.tp,
            f"{prefix}fp": self.raw.fp,
            f"{prefix}tn": self.raw.tn,
            f"{prefix}fn": self.raw.fn,
            f"{prefix}pa_precision": self.pa.precision,
            f"{prefix}pa_recall": self.pa.recall,
            f"{prefix}pa_f1": self.pa.f1,
            f"{prefix}pa_far": self.pa.false_alarm_rate,
            f"{prefix}latency_events": self.latency.n_events,
            f"{prefix}latency_detected": self.latency.n_detected,
            f"{prefix}latency_detection_rate": self.latency.detection_rate,
            f"{prefix}latency_median_s": self.latency.median_s,
            f"{prefix}latency_mean_s": self.latency.mean_s,
            f"{prefix}latency_p25_s": self.latency.p25_s,
            f"{prefix}latency_p75_s": self.latency.p75_s,
            f"{prefix}latency_max_s": self.latency.max_s,
            f"{prefix}unscored_points": self.n_points_unscored,
            f"{prefix}segments_too_short": self.n_segments_too_short,
        }


def evaluate_split(
    split: str, windows: WindowSet, scores: FloatArray, threshold: float
) -> Evaluation:
    """Score one split at a fixed threshold, raw and point-adjusted side by side."""
    y_true = windows.label
    y_pred = apply_threshold(scores, threshold)
    events = find_events(windows)
    return Evaluation(
        split=split,
        threshold=threshold,
        n_points=int(y_true.size),
        n_positive=int(y_true.sum()),
        raw=contingency(y_true, y_pred),
        pa=contingency(y_true, point_adjust(y_pred, events)),
        pr_auc=float(average_precision_score(y_true, scores))
        if y_true.sum() and y_true.sum() < y_true.size
        else float("nan"),
        latency=detection_latency(windows, y_pred, events),
        n_points_unscored=windows.n_points_unscored,
        n_segments_too_short=windows.n_segments_too_short,
    )
