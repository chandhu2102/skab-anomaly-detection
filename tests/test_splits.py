"""Split logic: chronology, nominal-only training, disjointness, and gap handling."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import Config, DataConfig
from src.data import (
    LABEL_COLUMNS,
    SENSOR_COLUMNS,
    build_splits,
    describe_splits,
    family_of,
    load_segments,
    resample_to_segments,
    verify_splits,
)
from tests.conftest import _frame, requires_real_data


class TestFamilyAssignment:
    def test_other_is_split_by_session_date(self) -> None:
        assert family_of("other/5.csv", pd.Timestamp("2020-02-08 16:06:48")) == "other_0208"
        assert family_of("other/1.csv", pd.Timestamp("2020-03-01 15:44:06")) == "other_0301"

    def test_valve_and_nominal_families(self) -> None:
        assert family_of("valve1/0.csv", pd.Timestamp("2020-03-09")) == "valve1"
        assert family_of("valve2/3.csv", pd.Timestamp("2020-03-09")) == "valve2"
        assert (
            family_of("anomaly-free/anomaly-free.csv", pd.Timestamp("2020-02-08"))
            == "anomaly-free"
        )


class TestResampleGapPolicy:
    def test_short_gap_is_interpolated_within_one_segment(self) -> None:
        frame = _frame("2020-01-01 00:00:00", 20, drop=(10,))  # a single 2 s gap
        segments = resample_to_segments(frame, "1s", max_interp_gap_s=5)
        assert len(segments) == 1
        resampled, observed = segments[0]
        assert len(resampled) == 20
        assert observed.sum() == 19 and (~observed).sum() == 1
        assert not resampled.isna().to_numpy().any()

    def test_long_gap_splits_instead_of_inventing_samples(self) -> None:
        # Drop 10 consecutive samples -> an 11 s gap, well over the 5 s policy limit.
        frame = _frame("2020-01-01 00:00:00", 40, drop=tuple(range(10, 20)))
        segments = resample_to_segments(frame, "1s", max_interp_gap_s=5)
        assert len(segments) == 2
        assert [len(s) for s, _ in segments] == [10, 20]
        for resampled, observed in segments:
            assert observed.all()  # nothing was fabricated on either side

    def test_gap_exactly_at_the_limit_is_interpolated(self) -> None:
        frame = _frame("2020-01-01 00:00:00", 20, drop=(10, 11, 12, 13))  # 5 s gap
        segments = resample_to_segments(frame, "1s", max_interp_gap_s=5)
        assert len(segments) == 1
        assert len(segments[0][0]) == 20

    def test_gap_one_second_over_the_limit_splits(self) -> None:
        frame = _frame("2020-01-01 00:00:00", 20, drop=(10, 11, 12, 13, 14))  # 6 s gap
        segments = resample_to_segments(frame, "1s", max_interp_gap_s=5)
        assert len(segments) == 2

    def test_duplicate_timestamps_keep_the_first_occurrence(self) -> None:
        frame = _frame("2020-01-01 00:00:00", 5)
        doubled = pd.concat([frame, frame.iloc[[2]] + 100.0])
        segments = resample_to_segments(doubled, "1s", max_interp_gap_s=5)
        resampled, _ = segments[0]
        assert len(resampled) == 5
        assert resampled.iloc[2][SENSOR_COLUMNS[0]] == pytest.approx(
            frame.iloc[2][SENSOR_COLUMNS[0]]
        )

    def test_interpolated_labels_come_from_the_nearest_observed_sample(self) -> None:
        frame = _frame("2020-01-01 00:00:00", 20, anomaly_from=12, drop=(10,))
        resampled, observed = resample_to_segments(frame, "1s", max_interp_gap_s=5)[0]
        assert resampled["anomaly"].to_numpy()[:12].sum() == 0
        assert resampled["anomaly"].to_numpy()[12:].all()

    def test_empty_frame(self) -> None:
        empty = pd.DataFrame(
            columns=list(SENSOR_COLUMNS) + list(LABEL_COLUMNS),
            index=pd.DatetimeIndex([], name="datetime"),
        )
        assert resample_to_segments(empty, "1s", 5) == []


class TestGlobalChronoSplit:
    def test_expected_file_assignment(self, synthetic_config: Config) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        assert {s.file for s in splits.train} == {"anomaly-free/anomaly-free.csv"}
        assert {s.family for s in splits.val} == {
            "anomaly-free",
            "other_0208",
            "other_0301",
        }
        assert {s.family for s in splits.test} == {"valve1", "valve2"}

    def test_train_is_strictly_nominal(self, synthetic_config: Config) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        assert sum(int(s.anomaly().sum()) for s in splits.train) == 0

    def test_chronological_ordering_holds(self, synthetic_config: Config) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        assert max(s.end for s in splits.train) < min(s.start for s in splits.val)
        assert max(s.end for s in splits.val) < min(s.start for s in splits.test)

    def test_timestamps_are_disjoint_across_splits(self, synthetic_config: Config) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        stamps = {
            name: {(s.file, ts) for s in group for ts in s.frame.index}
            for name, group in splits.as_dict().items()
        }
        assert not stamps["train"] & stamps["val"]
        assert not stamps["train"] & stamps["test"]
        assert not stamps["val"] & stamps["test"]

    def test_nominal_cut_respects_the_configured_fraction(
        self, synthetic_config: Config
    ) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        train_rows = sum(len(s.frame) for s in splits.train)
        nominal_val_rows = sum(
            len(s.frame) for s in splits.val if s.family == "anomaly-free"
        )
        total = train_rows + nominal_val_rows
        assert train_rows == int(0.7 * total)

    @pytest.mark.parametrize("frac", [0.5, 0.9])
    def test_other_fractions(self, synthetic_config: Config, frac: float) -> None:
        cfg = dataclasses.replace(
            synthetic_config,
            split=dataclasses.replace(synthetic_config.split, nominal_train_frac=frac),
        )
        splits = build_splits(load_segments(cfg), cfg)
        train_rows = sum(len(s.frame) for s in splits.train)
        nominal_val = sum(len(s.frame) for s in splits.val if s.family == "anomaly-free")
        assert train_rows == int(frac * (train_rows + nominal_val))

    @pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
    def test_degenerate_fractions_rejected(
        self, synthetic_config: Config, frac: float
    ) -> None:
        cfg = dataclasses.replace(
            synthetic_config,
            split=dataclasses.replace(synthetic_config.split, nominal_train_frac=frac),
        )
        with pytest.raises(ValueError):
            build_splits(load_segments(cfg), cfg)


class TestFamilyChronoSplit:
    def test_both_splits_cover_every_fault_family(self, synthetic_config: Config) -> None:
        cfg = dataclasses.replace(
            synthetic_config,
            split=dataclasses.replace(synthetic_config.split, mode="family_chrono"),
        )
        splits = build_splits(load_segments(cfg), cfg)
        labelled_val = {s.family for s in splits.val} - {"anomaly-free"}
        labelled_test = {s.family for s in splits.test}
        assert labelled_val == labelled_test == {
            "other_0208",
            "other_0301",
            "valve1",
            "valve2",
        }

    def test_within_family_val_precedes_test(self, synthetic_config: Config) -> None:
        cfg = dataclasses.replace(
            synthetic_config,
            split=dataclasses.replace(synthetic_config.split, mode="family_chrono"),
        )
        splits = build_splits(load_segments(cfg), cfg)
        for family in ("other_0208", "other_0301", "valve1", "valve2"):
            val_starts = [s.start for s in splits.val if s.family == family]
            test_starts = [s.start for s in splits.test if s.family == family]
            assert max(val_starts) < min(test_starts)

    def test_train_still_nominal_and_earliest(self, synthetic_config: Config) -> None:
        cfg = dataclasses.replace(
            synthetic_config,
            split=dataclasses.replace(synthetic_config.split, mode="family_chrono"),
        )
        splits = build_splits(load_segments(cfg), cfg)
        assert sum(int(s.anomaly().sum()) for s in splits.train) == 0
        labelled_start = min(
            s.start for s in splits.val + splits.test if s.family != "anomaly-free"
        )
        assert max(s.end for s in splits.train) < labelled_start


class TestVerifySplitsCatchesViolations:
    def test_anomalous_training_data_is_rejected(self, synthetic_config: Config) -> None:
        segments = load_segments(synthetic_config)
        splits = build_splits(segments, synthetic_config)
        poisoned = dataclasses.replace(splits.train[0])
        poisoned.frame.loc[poisoned.frame.index[:1], "anomaly"] = 1.0
        with pytest.raises(AssertionError, match="nominal-only"):
            verify_splits(
                dataclasses.replace(splits, train=[poisoned]), synthetic_config
            )

    def test_a_file_in_both_val_and_test_is_rejected(
        self, synthetic_config: Config
    ) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        leaky = dataclasses.replace(splits, val=[*splits.val, splits.test[0]])
        with pytest.raises(AssertionError):
            verify_splits(leaky, synthetic_config)

    def test_out_of_order_split_is_rejected(self, synthetic_config: Config) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        # Hand the LAST test-era segment to val and remove it from test. Files stay
        # disjoint, so only the chronology assertion can fire: val now ends after test
        # begins, which is exactly the violation this check exists to catch.
        moved = splits.test[-1]
        swapped = dataclasses.replace(
            splits, val=[*splits.val, moved], test=splits.test[:-1]
        )
        assert max(s.end for s in swapped.val) > min(s.start for s in swapped.test)
        with pytest.raises(AssertionError, match="val ends"):
            verify_splits(swapped, synthetic_config)

    def test_empty_split_is_rejected(self, synthetic_config: Config) -> None:
        splits = build_splits(load_segments(synthetic_config), synthetic_config)
        with pytest.raises(ValueError, match="empty"):
            verify_splits(dataclasses.replace(splits, test=[]), synthetic_config)


class TestMissingData:
    def test_missing_corpus_gives_an_actionable_error(self, tmp_path: object) -> None:
        cfg = Config(name="x", data=DataConfig(raw_dir=str(tmp_path)))
        with pytest.raises(FileNotFoundError, match="download_data"):
            load_segments(cfg)


@requires_real_data
class TestRealCorpus:
    def test_corpus_matches_the_documented_shape(self, base_config: Config) -> None:
        segments = load_segments(base_config)
        files = {s.file for s in segments}
        assert len(files) == 35
        labelled = [s for s in segments if s.family != "anomaly-free"]
        anomaly = np.concatenate([s.anomaly() for s in labelled])
        onsets = int(np.sum((anomaly[1:] == 1) & (anomaly[:-1] == 0))) + int(anomaly[0] == 1)
        assert onsets == 34  # one fault per labelled file
        assert len({s.file for s in labelled}) == 34

    def test_long_gaps_actually_split_real_recordings(self, base_config: Config) -> None:
        segments = load_segments(base_config)
        per_file: dict[str, int] = {}
        for segment in segments:
            per_file[segment.file] = per_file.get(segment.file, 0) + 1
        assert per_file["other/13.csv"] > 1  # contains the 247 s gap
        assert sum(v > 1 for v in per_file.values()) >= 5

    def test_headline_split_shape(self, base_config: Config) -> None:
        splits = build_splits(load_segments(base_config), base_config)
        rows: dict[Any, Any] = (
            describe_splits(splits).set_index("split").to_dict(orient="index")
        )
        summary: dict[str, dict[str, Any]] = {str(k): v for k, v in rows.items()}
        assert summary["train"]["anomalous_rows"] == 0
        assert summary["val"]["onsets"] == 14
        assert summary["test"]["onsets"] == 20
        assert summary["test"]["families"] == "valve1,valve2"
        assert summary["train"]["rows"] > 6000

    def test_nominal_truncation_removes_the_overlap_with_the_first_labelled_file(
        self, base_config: Config
    ) -> None:
        splits = build_splits(load_segments(base_config), base_config)
        nominal_end = max(
            s.end for s in splits.train + splits.val if s.family == "anomaly-free"
        )
        first_labelled = min(
            s.start for s in splits.val if s.family != "anomaly-free"
        )
        assert nominal_end < first_labelled
        assert nominal_end <= pd.Timestamp(str(base_config.data.truncate_nominal_at))
