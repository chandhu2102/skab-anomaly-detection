"""Windowing boundary conditions and the two window-label notions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FeatureConfig
from src.data import LABEL_COLUMNS, SENSOR_COLUMNS, Segment
from src.features import engineer_features, make_windows, window_starts


def _segment(n: int, *, anomaly_from: int | None = None, file: str = "f.csv") -> Segment:
    index = pd.date_range("2020-01-01", periods=n, freq="1s")
    frame = pd.DataFrame(
        {c: np.arange(n, dtype=float) + i for i, c in enumerate(SENSOR_COLUMNS)},
        index=index,
    )
    for column in LABEL_COLUMNS:
        frame[column] = 0.0
    if anomaly_from is not None:
        frame.loc[frame.index[anomaly_from:], "anomaly"] = 1.0
    return Segment(
        file=file, family="fam", index=0, frame=frame, observed=np.ones(n, dtype=bool)
    )


class TestWindowStarts:
    def test_shorter_than_window_yields_nothing(self) -> None:
        assert window_starts(59, length=60, stride=1).size == 0
        assert window_starts(0, length=60, stride=1).size == 0

    def test_exactly_one_window(self) -> None:
        assert window_starts(60, length=60, stride=1).tolist() == [0]

    def test_one_more_sample_yields_two_windows(self) -> None:
        assert window_starts(61, length=60, stride=1).tolist() == [0, 1]

    def test_stride_drops_trailing_remainder_rather_than_padding(self) -> None:
        # 10 samples, window 4, stride 3 -> starts 0, 3, 6; start 9 would overrun.
        assert window_starts(10, length=4, stride=3).tolist() == [0, 3, 6]

    def test_stride_larger_than_span(self) -> None:
        assert window_starts(10, length=4, stride=100).tolist() == [0]

    def test_window_of_one(self) -> None:
        assert window_starts(3, length=1, stride=1).tolist() == [0, 1, 2]

    @pytest.mark.parametrize(("length", "stride"), [(0, 1), (-1, 1), (5, 0), (5, -2)])
    def test_invalid_parameters_rejected(self, length: int, stride: int) -> None:
        with pytest.raises(ValueError):
            window_starts(100, length=length, stride=stride)


class TestMakeWindows:
    def test_shapes_and_end_timestamps(self) -> None:
        windows = make_windows([_segment(100)], length=60, stride=1)
        assert windows.X.shape == (41, 60, len(SENSOR_COLUMNS))
        # The score for a window is attributed to its LAST timestamp (causal scoring).
        assert windows.end_ts[0] == np.datetime64("2020-01-01T00:00:59")
        assert windows.end_ts[-1] == np.datetime64("2020-01-01T00:01:39")

    def test_windows_never_span_a_segment_boundary(self) -> None:
        # Two segments of 60 samples give exactly one window each; a naive implementation
        # that concatenated first would produce 61.
        windows = make_windows(
            [_segment(60, file="a.csv"), _segment(60, file="b.csv")], length=60, stride=1
        )
        assert len(windows) == 2
        assert sorted(set(windows.files.tolist())) == ["a.csv", "b.csv"]
        for row in range(len(windows)):
            block = windows.X[row]
            # Within a segment each channel is a contiguous ramp; a straddling window
            # would show a discontinuity.
            assert np.allclose(np.diff(block[:, 0]), 1.0)

    def test_short_segments_are_counted_not_padded(self) -> None:
        windows = make_windows([_segment(10), _segment(60)], length=60, stride=1)
        assert len(windows) == 1
        assert windows.n_segments_too_short == 1
        # 10 unscored points from the short segment + 59 leading points of the long one.
        assert windows.n_points_unscored == 10 + 59

    def test_unscored_point_count_accounts_for_stride(self) -> None:
        windows = make_windows([_segment(100)], length=10, stride=5)
        assert len(windows) == 19  # starts 0,5,...,90
        assert windows.n_points_unscored == 100 - 19

    def test_empty_input(self) -> None:
        windows = make_windows([], length=60, stride=1)
        assert len(windows) == 0
        assert windows.X.shape == (0, 60, len(SENSOR_COLUMNS))

    def test_pure_nominal_and_last_timestamp_labels_differ_as_designed(self) -> None:
        # Anomaly starts at index 70 of a 100-sample segment; windows are length 60.
        windows = make_windows([_segment(100, anomaly_from=70)], length=60, stride=1)
        starts = np.arange(41)
        ends = starts + 59

        # label = anomaly at the window's last timestamp.
        assert windows.label.tolist() == (ends >= 70).astype(int).tolist()
        # pure_nominal = the window contains no anomalous point at all, i.e. it ends
        # before the onset. Strictly stricter than `label == 0`.
        assert windows.pure_nominal.tolist() == (ends < 70).tolist()

        overlapping = (~windows.pure_nominal) & (windows.label == 0)
        assert overlapping.sum() == 0  # with stride 1 and a trailing anomaly these coincide

    def test_partially_anomalous_window_is_not_pure_nominal(self) -> None:
        # Anomaly occupies only indices 10..19 of a 40-sample segment. A window ending at
        # index 39 is labelled nominal but is NOT pure, so it must never train a model.
        index = pd.date_range("2020-01-01", periods=40, freq="1s")
        frame = pd.DataFrame({c: np.zeros(40) for c in SENSOR_COLUMNS}, index=index)
        frame["anomaly"] = 0.0
        frame["changepoint"] = 0.0
        frame.loc[frame.index[10:20], "anomaly"] = 1.0
        segment = Segment(
            file="f.csv", family="fam", index=0, frame=frame, observed=np.ones(40, bool)
        )
        windows = make_windows([segment], length=30, stride=1)
        assert len(windows) == 11
        assert windows.label.sum() == 0  # every window ends at index >= 29, all nominal
        assert windows.pure_nominal.sum() == 0  # ...yet every window covers the anomaly

    def test_subset_preserves_alignment(self) -> None:
        windows = make_windows([_segment(100, anomaly_from=70)], length=60, stride=1)
        mask = windows.label == 1
        subset = windows.subset(mask)
        assert len(subset) == int(mask.sum())
        assert subset.label.all()
        assert subset.end_ts.tolist() == windows.end_ts[mask].tolist()


class TestEngineeredFeatureShape:
    def test_feature_count_matches_names(self) -> None:
        windows = make_windows([_segment(200)], length=60, stride=1)
        cfg = FeatureConfig(path="engineered", n_spectral_bands=3)
        features, names = engineer_features(windows.X, cfg)
        n_channels = len(SENSOR_COLUMNS)
        expected = 15 * n_channels + (3 + 3) * n_channels + n_channels * (n_channels - 1) // 2
        assert features.shape == (len(windows), expected)
        assert len(names) == expected
        assert np.isfinite(features).all()

    def test_constant_channels_stay_finite(self) -> None:
        # Zero-variance windows make skew, kurtosis and correlation undefined.
        index = pd.date_range("2020-01-01", periods=120, freq="1s")
        frame = pd.DataFrame({c: np.full(120, 3.0) for c in SENSOR_COLUMNS}, index=index)
        frame["anomaly"] = 0.0
        frame["changepoint"] = 0.0
        segment = Segment(
            file="f.csv", family="fam", index=0, frame=frame, observed=np.ones(120, bool)
        )
        windows = make_windows([segment], length=60, stride=1)
        features, _ = engineer_features(windows.X, FeatureConfig(path="engineered"))
        assert np.isfinite(features).all()
