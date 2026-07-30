"""Metrics, point adjustment, latency, threshold selection, and the bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import LABEL_COLUMNS, SENSOR_COLUMNS, Segment
from src.evaluate import (
    Contingency,
    apply_threshold,
    bootstrap_difference,
    bootstrap_statistic,
    contingency,
    detection_latency,
    evaluate_split,
    find_events,
    per_file_contingency,
    point_adjust,
    select_threshold_at_recall,
    select_threshold_f1,
)
from src.features import make_windows


def _labelled_segment(labels: list[int], file: str = "f.csv", index: int = 0) -> Segment:
    n = len(labels)
    frame = pd.DataFrame(
        {c: np.zeros(n) for c in SENSOR_COLUMNS},
        index=pd.date_range("2020-01-01", periods=n, freq="1s"),
    )
    for column in LABEL_COLUMNS:
        frame[column] = 0.0
    frame["anomaly"] = np.asarray(labels, dtype=float)
    return Segment(
        file=file, family="fam", index=index, frame=frame, observed=np.ones(n, dtype=bool)
    )


def _windows_from_labels(labels: list[int], file: str = "f.csv", index: int = 0):  # type: ignore[no-untyped-def]
    """Window length 1 so window rows map one-to-one onto the labels given."""
    return make_windows([_labelled_segment(labels, file, index)], length=1, stride=1)


class TestContingency:
    def test_rates(self) -> None:
        counts = Contingency(tp=8, fp=2, tn=88, fn=2)
        assert counts.precision == pytest.approx(0.8)
        assert counts.recall == pytest.approx(0.8)
        assert counts.f1 == pytest.approx(0.8)
        assert counts.false_alarm_rate == pytest.approx(2 / 90)
        assert counts.missed_alarm_rate == pytest.approx(0.2)

    def test_far_is_fp_over_all_nominal_points(self) -> None:
        # Flagging every point gives FAR 1 regardless of how many positives exist.
        y_true = np.array([0, 0, 0, 1], dtype=np.int_)
        counts = contingency(y_true, np.ones(4, dtype=np.int_))
        assert counts.false_alarm_rate == pytest.approx(1.0)
        assert counts.recall == pytest.approx(1.0)

    def test_degenerate_denominators_do_not_raise(self) -> None:
        empty = Contingency(0, 0, 0, 0)
        assert empty.precision == 0.0
        assert empty.recall == 0.0
        assert empty.f1 == 0.0
        assert empty.false_alarm_rate == 0.0

    def test_addition_is_elementwise(self) -> None:
        total = Contingency(1, 2, 3, 4) + Contingency(10, 20, 30, 40)
        assert (total.tp, total.fp, total.tn, total.fn) == (11, 22, 33, 44)


class TestEvents:
    def test_contiguous_runs_are_one_event_each(self) -> None:
        windows = _windows_from_labels([0, 1, 1, 1, 0, 0, 1, 1, 0])
        events = find_events(windows)
        assert [(e.start, e.stop) for e in events] == [(1, 4), (6, 8)]

    def test_event_touching_the_end_is_closed(self) -> None:
        events = find_events(_windows_from_labels([0, 0, 1, 1]))
        assert [(e.start, e.stop) for e in events] == [(2, 4)]

    def test_event_touching_the_start_is_captured(self) -> None:
        events = find_events(_windows_from_labels([1, 1, 0]))
        assert [(e.start, e.stop) for e in events] == [(0, 2)]

    def test_events_never_merge_across_segments(self) -> None:
        # Two segments each ending/starting anomalous: naive scanning would merge them.
        a = _labelled_segment([0, 1, 1], file="a.csv")
        b = _labelled_segment([1, 1, 0], file="b.csv")
        windows = make_windows([a, b], length=1, stride=1)
        events = find_events(windows)
        assert [(e.start, e.stop) for e in events] == [(1, 3), (3, 5)]
        assert [e.file for e in events] == ["a.csv", "b.csv"]

    def test_no_events_when_nothing_is_anomalous(self) -> None:
        assert find_events(_windows_from_labels([0, 0, 0])) == []


class TestPointAdjustment:
    def test_one_hit_marks_the_whole_event(self) -> None:
        windows = _windows_from_labels([0, 1, 1, 1, 1, 0])
        events = find_events(windows)
        y_pred = np.array([0, 0, 0, 1, 0, 0], dtype=np.int_)
        adjusted = point_adjust(y_pred, events)
        assert adjusted.tolist() == [0, 1, 1, 1, 1, 0]

    def test_no_hit_leaves_the_event_undetected(self) -> None:
        windows = _windows_from_labels([0, 1, 1, 0])
        y_pred = np.array([1, 0, 0, 0], dtype=np.int_)
        adjusted = point_adjust(y_pred, find_events(windows))
        assert adjusted.tolist() == [1, 0, 0, 0]  # the FP outside the event survives

    def test_adjustment_inflates_recall_but_not_false_alarms(self) -> None:
        windows = _windows_from_labels([0] * 10 + [1] * 10)
        events = find_events(windows)
        y_pred = np.zeros(20, dtype=np.int_)
        y_pred[15] = 1  # a single lucky hit inside a 10-point event
        raw = contingency(windows.label, y_pred)
        adjusted = contingency(windows.label, point_adjust(y_pred, events))
        assert raw.recall == pytest.approx(0.1)
        assert adjusted.recall == pytest.approx(1.0)  # this is the inflation, made visible
        assert adjusted.false_alarm_rate == raw.false_alarm_rate


class TestLatency:
    def test_latency_counts_seconds_from_onset(self) -> None:
        windows = _windows_from_labels([0, 0, 1, 1, 1, 1, 0])
        events = find_events(windows)
        y_pred = np.zeros(7, dtype=np.int_)
        y_pred[4] = 1  # onset at index 2, alarm at index 4 -> 2 seconds
        stats = detection_latency(windows, y_pred, events)
        assert stats.n_events == 1
        assert stats.n_detected == 1
        assert stats.median_s == pytest.approx(2.0)
        assert stats.per_event_s == (2.0,)

    def test_alarm_at_onset_is_zero_latency(self) -> None:
        windows = _windows_from_labels([0, 1, 1])
        y_pred = np.array([0, 1, 0], dtype=np.int_)
        stats = detection_latency(windows, y_pred, find_events(windows))
        assert stats.median_s == pytest.approx(0.0)

    def test_missed_events_are_counted_not_dropped(self) -> None:
        # One easy event detected instantly, one missed entirely. A median over detected
        # events alone would read 0 s and hide the miss, so detection_rate must show it.
        a = _labelled_segment([0, 1, 1, 0], file="a.csv")
        b = _labelled_segment([0, 1, 1, 0], file="b.csv")
        windows = make_windows([a, b], length=1, stride=1)
        events = find_events(windows)
        y_pred = np.zeros(8, dtype=np.int_)
        y_pred[1] = 1
        stats = detection_latency(windows, y_pred, events)
        assert stats.n_events == 2
        assert stats.n_detected == 1
        assert stats.detection_rate == pytest.approx(0.5)
        assert stats.median_s == pytest.approx(0.0)
        assert stats.per_event_s == (0.0, None)

    def test_nothing_detected_gives_no_statistics(self) -> None:
        windows = _windows_from_labels([0, 1, 1])
        stats = detection_latency(windows, np.zeros(3, dtype=np.int_), find_events(windows))
        assert stats.n_detected == 0
        assert stats.median_s is None
        assert stats.detection_rate == 0.0


class TestThresholdSelection:
    def test_f1_max_finds_the_separating_threshold(self) -> None:
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int_)
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        threshold, f1 = select_threshold_f1(y_true, scores)
        assert f1 == pytest.approx(1.0)
        assert 0.4 < threshold <= 0.6

    def test_recall_target_is_met_and_far_is_minimised(self) -> None:
        rng = np.random.default_rng(0)
        y_true = np.concatenate([np.zeros(400), np.ones(100)]).astype(np.int_)
        scores = np.concatenate([rng.normal(0, 1, 400), rng.normal(2.5, 1, 100)])
        for target in (0.3, 0.5, 0.8):
            threshold = select_threshold_at_recall(y_true, scores, target)
            counts = contingency(y_true, apply_threshold(scores, threshold))
            assert counts.recall >= target - 1e-9
            # A *lower* threshold would also hit the target but raise more false alarms.
            looser = contingency(y_true, apply_threshold(scores, threshold * 0.5))
            assert looser.false_alarm_rate >= counts.false_alarm_rate

    def test_higher_recall_target_never_lowers_achieved_recall(self) -> None:
        rng = np.random.default_rng(1)
        y_true = np.concatenate([np.zeros(300), np.ones(100)]).astype(np.int_)
        scores = np.concatenate([rng.normal(0, 1, 300), rng.normal(1.5, 1, 100)])
        recalls = [
            contingency(
                y_true, apply_threshold(scores, select_threshold_at_recall(y_true, scores, t))
            ).recall
            for t in (0.2, 0.4, 0.6, 0.8)
        ]
        assert recalls == sorted(recalls)

    def test_threshold_is_inclusive_at_the_boundary(self) -> None:
        scores = np.array([1.0, 2.0, 3.0])
        assert apply_threshold(scores, 2.0).tolist() == [0, 1, 1]


class TestBootstrap:
    def test_identical_predictions_give_a_zero_delta(self) -> None:
        counts = {f"f{i}.csv": Contingency(tp=5, fp=2, tn=90, fn=3) for i in range(6)}
        result = bootstrap_difference(counts, dict(counts), draws=200, seed=0)
        assert result.point_estimate == pytest.approx(0.0)
        assert result.lo == pytest.approx(0.0)
        assert result.hi == pytest.approx(0.0)
        assert result.straddles_zero

    def test_a_consistent_improvement_gives_a_ci_below_zero(self) -> None:
        worse = {f"f{i}.csv": Contingency(tp=5, fp=20, tn=70, fn=5) for i in range(8)}
        better = {f"f{i}.csv": Contingency(tp=5, fp=2, tn=88, fn=5) for i in range(8)}
        result = bootstrap_difference(worse, better, draws=500, seed=0)
        assert result.point_estimate < 0
        assert result.hi < 0
        assert not result.straddles_zero

    def test_heterogeneous_files_widen_the_interval(self) -> None:
        # Half the files improve, half worsen -> the CI should span zero.
        a: dict[str, Contingency] = {}
        b: dict[str, Contingency] = {}
        for i in range(8):
            if i % 2:
                a[f"f{i}.csv"] = Contingency(5, 20, 70, 5)
                b[f"f{i}.csv"] = Contingency(5, 2, 88, 5)
            else:
                a[f"f{i}.csv"] = Contingency(5, 2, 88, 5)
                b[f"f{i}.csv"] = Contingency(5, 20, 70, 5)
        result = bootstrap_difference(a, b, draws=1000, seed=0)
        assert result.straddles_zero

    def test_bootstrap_is_reproducible_from_the_seed(self) -> None:
        # Files must be heterogeneous for which files get resampled to matter at all;
        # with identical files every draw yields the same statistic and the test below
        # would pass for the wrong reason.
        counts_a = {f"f{i}.csv": Contingency(5, 2 + 8 * i, 95 - 8 * i, 5) for i in range(6)}
        counts_b = {f"f{i}.csv": Contingency(6, 40 - 7 * i, 57 + 7 * i, 4) for i in range(6)}
        first = bootstrap_difference(counts_a, counts_b, draws=300, seed=11)
        again = bootstrap_difference(counts_a, counts_b, draws=300, seed=11)
        different = bootstrap_difference(counts_a, counts_b, draws=300, seed=12)
        assert (first.lo, first.hi) == (again.lo, again.hi)
        assert (first.lo, first.hi) != (different.lo, different.hi)

    def test_single_statistic_ci_brackets_the_estimate(self) -> None:
        counts = {f"f{i}.csv": Contingency(5, 5 + i, 90 - i, 5) for i in range(10)}
        result = bootstrap_statistic(counts, "far", draws=500, seed=3)
        assert result.lo <= result.point_estimate <= result.hi

    def test_disjoint_file_sets_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="no files in common"):
            bootstrap_difference(
                {"a.csv": Contingency(1, 1, 1, 1)},
                {"b.csv": Contingency(1, 1, 1, 1)},
                draws=10,
            )

    def test_per_file_contingency_partitions_the_rows(self) -> None:
        files = np.array(["a.csv"] * 4 + ["b.csv"] * 6, dtype=np.str_)
        y_true = np.array([0, 1, 1, 0, 0, 0, 1, 1, 1, 0], dtype=np.int_)
        y_pred = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 0], dtype=np.int_)
        counts = per_file_contingency(files, y_true, y_pred)
        total = counts["a.csv"] + counts["b.csv"]
        whole = contingency(y_true, y_pred)
        assert (total.tp, total.fp, total.tn, total.fn) == (
            whole.tp,
            whole.fp,
            whole.tn,
            whole.fn,
        )


class TestEvaluateSplit:
    def test_reports_raw_and_adjusted_side_by_side(self) -> None:
        windows = _windows_from_labels([0] * 10 + [1] * 10)
        scores = np.concatenate([np.zeros(10), np.zeros(9), np.ones(1)])
        ev = evaluate_split("test", windows, scores, threshold=0.5)
        assert ev.raw.recall == pytest.approx(0.1)
        assert ev.pa.recall == pytest.approx(1.0)
        row = ev.as_row(prefix="test_")
        assert "test_accuracy" not in row  # accuracy is deliberately not reported
        assert row["test_pa_recall"] == pytest.approx(1.0)
        assert row["test_recall"] == pytest.approx(0.1)
        assert row["test_far"] == pytest.approx(0.0)

    def test_unscored_point_counts_are_carried_into_the_row(self) -> None:
        segment = _labelled_segment([0] * 50 + [1] * 50)
        windows = make_windows([segment], length=10, stride=1)
        ev = evaluate_split("test", windows, np.zeros(len(windows)), threshold=0.5)
        assert ev.n_points_unscored == 9
        assert ev.as_row()["unscored_points"] == 9
