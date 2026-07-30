"""SKAB ingest, resampling with explicit gap handling, and chronological splitting.

Facts about the corpus that shape this module (all verified against ``data/raw``):

* 35 CSVs, ``;``-separated, whole-second timestamps. 8 sensor channels.
* ``anomaly-free/anomaly-free.csv`` (9,405 rows) carries **no label columns** — it is
  implicitly all-nominal and is the only dedicated nominal recording.
* 34 labelled files hold 37,401 rows, 13,067 anomalous points (34.9 %) and exactly
  34 anomaly onsets: one fault per file, each file a self-contained experiment.
* Sampling is nominally 1 Hz but irregular: 44,222 gaps of 1 s, 2,479 of 2 s, 61 of
  3-5 s, and 9 long ones (16, 19, 21, 33, 54, 64, 65, 76 and 247 s).
* Files are independent physical runs whose wall-clock spans sometimes **overlap**
  (``anomaly-free`` vs ``other/5``; ``other/2`` vs ``other/3``; ``other/10`` vs ``11``;
  ``other/12`` vs ``13``). They are therefore never concatenated onto one time axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from .config import Config

SENSOR_COLUMNS: tuple[str, ...] = (
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
)
LABEL_COLUMNS: tuple[str, ...] = ("anomaly", "changepoint")

NOMINAL_FAMILY = "anomaly-free"
#: Labelled fault families, in chronological order of first recording.
LABELLED_FAMILIES: tuple[str, ...] = ("other_0208", "other_0301", "valve1", "valve2")


@dataclass(frozen=True)
class Segment:
    """A gap-free, uniformly sampled stretch of one recording.

    A segment is the unit that windows are cut from: windows never span a segment
    boundary, so they never cross a long data gap nor a file boundary.
    """

    file: str
    family: str
    index: int
    frame: pd.DataFrame
    #: True where the row came from the source CSV, False where it was interpolated.
    observed: npt.NDArray[np.bool_]

    @property
    def key(self) -> str:
        """Identity of this segment, unique even after a time-cut splits one in two."""
        return f"{self.file}#{self.index}@{self.frame.index[0]}"

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame.index[0])

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame.index[-1])

    @property
    def n_interpolated(self) -> int:
        return int((~self.observed).sum())

    def sensors(self) -> npt.NDArray[np.float64]:
        return self.frame.loc[:, list(SENSOR_COLUMNS)].to_numpy(dtype=np.float64)

    def anomaly(self) -> npt.NDArray[np.int_]:
        return self.frame["anomaly"].to_numpy(dtype=np.int_)


@dataclass(frozen=True)
class Splits:
    train: list[Segment]
    val: list[Segment]
    test: list[Segment]

    def as_dict(self) -> dict[str, list[Segment]]:
        return {"train": self.train, "val": self.val, "test": self.test}


def family_of(relative_path: str, start: pd.Timestamp) -> str:
    """Map a file to a fault family.

    ``other/`` mixes two recording sessions with different fault types (2020-02-08:
    rotor imbalance / cavitation / water level; 2020-03-01: leaks and additions), so it
    is split by date rather than treated as one family.
    """
    top = relative_path.split("/")[0]
    if top == "other":
        return f"other_{start.strftime('%m%d')}"
    return top


def load_file(path: Path) -> pd.DataFrame:
    """Read one SKAB CSV into a datetime-indexed frame with sensor + label columns.

    ``anomaly-free.csv`` has no label columns; zeros are inserted for it because the
    whole recording is nominal by construction.
    """
    frame = pd.read_csv(path, sep=";", index_col="datetime", parse_dates=True)
    missing_sensors = [c for c in SENSOR_COLUMNS if c not in frame.columns]
    if missing_sensors:
        raise ValueError(f"{path} is missing sensor columns {missing_sensors}")
    for column in LABEL_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0
    frame = frame.loc[:, list(SENSOR_COLUMNS) + list(LABEL_COLUMNS)]
    frame = frame.astype({c: "float64" for c in SENSOR_COLUMNS})
    frame[list(LABEL_COLUMNS)] = frame[list(LABEL_COLUMNS)].astype("float64")
    return frame.sort_index()


def resample_to_segments(
    frame: pd.DataFrame, freq: str = "1s", max_interp_gap_s: int = 5
) -> list[tuple[pd.DataFrame, npt.NDArray[np.bool_]]]:
    """Put a recording on a fixed grid, splitting rather than inventing data at big gaps.

    Gap policy (the whole point of this function):

    * duplicate timestamps -> first occurrence kept;
    * gap <= ``max_interp_gap_s`` -> sensors linearly interpolated in time, labels taken
      from the nearest observed sample;
    * gap > ``max_interp_gap_s`` -> **no** interpolation. The recording is cut here into
      separate segments, so the 247 s gap in the corpus splits one file in two instead of
      fabricating 246 samples.

    Returns one ``(frame, observed_mask)`` pair per segment.
    """
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    if frame.empty:
        return []

    deltas = frame.index.to_series().diff()
    break_after_gap = deltas > pd.Timedelta(seconds=max_interp_gap_s)
    piece_id = break_after_gap.cumsum()

    segments: list[tuple[pd.DataFrame, npt.NDArray[np.bool_]]] = []
    for _, piece in frame.groupby(piece_id, sort=True):
        grid = pd.date_range(piece.index[0], piece.index[-1], freq=freq)
        sensors = (
            piece.loc[:, list(SENSOR_COLUMNS)]
            .reindex(grid)
            .interpolate(method="time", limit_area="inside")
        )
        labels = piece.loc[:, list(LABEL_COLUMNS)].reindex(grid, method="nearest")
        resampled = pd.concat([sensors, labels], axis=1)
        resampled.index.name = "datetime"
        observed = np.isin(
            grid.to_numpy(dtype="datetime64[ns]"),
            piece.index.to_numpy(dtype="datetime64[ns]"),
        )
        if resampled.isna().to_numpy().any():  # pragma: no cover - defensive
            raise AssertionError("NaNs survived resampling; gap policy is broken")
        segments.append((resampled, observed))
    return segments


def load_segments(cfg: Config) -> list[Segment]:
    """Load every CSV, resample it, and return all segments in chronological order."""
    raw_dir = Path(cfg.data.raw_dir)
    paths = sorted(raw_dir.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"no CSVs under {raw_dir.resolve()} — run scripts/download_data.sh first"
        )

    segments: list[Segment] = []
    for path in paths:
        relative = path.relative_to(raw_dir).as_posix()
        frame = load_file(path)
        family = family_of(relative, pd.Timestamp(frame.index[0]))
        if family == NOMINAL_FAMILY and cfg.data.truncate_nominal_at is not None:
            # Drop the tail of the nominal recording that overlaps the first labelled
            # file, so nominal train/val strictly precede every labelled file.
            frame = frame.loc[frame.index <= pd.Timestamp(cfg.data.truncate_nominal_at)]
        for index, (piece, observed) in enumerate(
            resample_to_segments(frame, cfg.data.freq, cfg.data.max_interp_gap_s)
        ):
            segments.append(
                Segment(
                    file=relative,
                    family=family,
                    index=index,
                    frame=piece,
                    observed=observed,
                )
            )
    segments.sort(key=lambda s: (s.start, s.file, s.index))
    return segments


def _split_nominal(
    nominal: list[Segment], train_frac: float
) -> tuple[list[Segment], list[Segment]]:
    """Cut the nominal recording chronologically into train and val-nominal parts."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"nominal_train_frac must be in (0, 1), got {train_frac}")
    total = sum(len(s.frame) for s in nominal)
    n_train = int(math.floor(train_frac * total))

    train: list[Segment] = []
    val: list[Segment] = []
    used = 0
    for segment in nominal:
        length = len(segment.frame)
        if used + length <= n_train:
            train.append(segment)
        elif used >= n_train:
            val.append(segment)
        else:  # the cut falls inside this segment
            cut = n_train - used
            train.append(
                replace(
                    segment,
                    frame=segment.frame.iloc[:cut],
                    observed=segment.observed[:cut],
                )
            )
            val.append(
                replace(
                    segment,
                    frame=segment.frame.iloc[cut:],
                    observed=segment.observed[cut:],
                )
            )
        used += length
    return train, val


def _family_files_in_time_order(segments: list[Segment], family: str) -> list[str]:
    starts: dict[str, pd.Timestamp] = {}
    for segment in segments:
        if segment.family != family:
            continue
        if segment.file not in starts or segment.start < starts[segment.file]:
            starts[segment.file] = segment.start
    return sorted(starts, key=lambda f: (starts[f], f))


def build_splits(segments: list[Segment], cfg: Config) -> Splits:
    """Assign segments to train / val / test without ever shuffling.

    ``global_chrono`` (headline): train and val-nominal come from the early nominal
    recording, all ``other/*`` files are validation, all ``valve*`` files are test. Every
    validation timestamp precedes every test timestamp. The cost is that the test set
    contains valve faults only.

    ``family_chrono`` (secondary): within each fault family the earliest files go to val
    and the latest to test, so both splits cover all three fault types. Chronology holds
    inside each family but not across families.
    """
    nominal = [s for s in segments if s.family == NOMINAL_FAMILY]
    if not nominal:
        raise ValueError("no nominal segments found; expected anomaly-free/anomaly-free.csv")

    train, val = _split_nominal(nominal, cfg.split.nominal_train_frac)
    test: list[Segment] = []

    labelled = [s for s in segments if s.family != NOMINAL_FAMILY]
    if cfg.split.mode == "global_chrono":
        for segment in labelled:
            if segment.family in ("other_0208", "other_0301"):
                val.append(segment)
            else:
                test.append(segment)
    elif cfg.split.mode == "family_chrono":
        for family in LABELLED_FAMILIES:
            files = _family_files_in_time_order(segments, family)
            val_files = set(files[: len(files) // 2])
            for segment in labelled:
                if segment.family != family:
                    continue
                (val if segment.file in val_files else test).append(segment)
    else:  # pragma: no cover - Literal keeps this unreachable
        raise ValueError(f"unknown split mode {cfg.split.mode!r}")

    for group in (train, val, test):
        group.sort(key=lambda s: (s.start, s.file, s.index))
    splits = Splits(train=train, val=val, test=test)
    verify_splits(splits, cfg)
    return splits


def verify_splits(splits: Splits, cfg: Config) -> None:
    """Fail loudly if a split violates the methodology this project claims to follow."""
    for name, group in splits.as_dict().items():
        if not group:
            raise ValueError(f"split '{name}' is empty")

    train_anomalies = sum(int(s.anomaly().sum()) for s in splits.train)
    if train_anomalies:
        raise AssertionError(
            f"train split contains {train_anomalies} anomalous points; it must be nominal-only"
        )

    files = {name: {s.file for s in group} for name, group in splits.as_dict().items()}
    # The nominal recording is time-cut, so train/val may legitimately share that file.
    for a, b in (("train", "test"), ("val", "test")):
        shared = files[a] & files[b]
        if shared:
            raise AssertionError(f"files appear in both {a} and {b}: {sorted(shared)}")

    # The strongest disjointness statement available: no (file, timestamp) pair may be
    # in two splits. This catches a mis-cut nominal segment, which a file-level or
    # segment-level check would miss.
    stamps = {
        name: {(s.file, ts) for s in group for ts in s.frame.index}
        for name, group in splits.as_dict().items()
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared_stamps = stamps[a] & stamps[b]
        if shared_stamps:
            example = sorted(shared_stamps)[:3]
            raise AssertionError(
                f"{len(shared_stamps)} (file, timestamp) pairs shared by {a} and {b}, "
                f"e.g. {example}"
            )

    train_end = max(s.end for s in splits.train)
    if cfg.split.mode == "global_chrono":
        val_start = min(s.start for s in splits.val)
        val_end = max(s.end for s in splits.val)
        test_start = min(s.start for s in splits.test)
        if not train_end < val_start:
            raise AssertionError(f"train ends {train_end} but val starts {val_start}")
        if not val_end < test_start:
            raise AssertionError(f"val ends {val_end} but test starts {test_start}")
    else:
        # Chronology is enforced per family: every val file starts before every test file.
        for family in LABELLED_FAMILIES:
            val_starts = [s.start for s in splits.val if s.family == family]
            test_starts = [s.start for s in splits.test if s.family == family]
            if not val_starts or not test_starts:
                continue
            if not max(val_starts) < min(test_starts):
                raise AssertionError(
                    f"{family}: val file starting {max(val_starts)} is not before "
                    f"test file starting {min(test_starts)}"
                )
        all_labelled_start = min(
            s.start for s in splits.val + splits.test if s.family != NOMINAL_FAMILY
        )
        if not train_end < all_labelled_start:
            raise AssertionError(
                f"train ends {train_end}, after first labelled file {all_labelled_start}"
            )


def describe_splits(splits: Splits) -> pd.DataFrame:
    """Human-readable split summary; written to ``results/`` and quoted in the README."""
    rows: list[dict[str, object]] = []
    for name, group in splits.as_dict().items():
        anomaly = np.concatenate([s.anomaly() for s in group])
        onsets = int(np.sum((anomaly[1:] == 1) & (anomaly[:-1] == 0))) + int(anomaly[0] == 1)
        rows.append(
            {
                "split": name,
                "files": len({s.file for s in group}),
                "segments": len(group),
                "rows": int(len(anomaly)),
                "interpolated_rows": sum(s.n_interpolated for s in group),
                "anomalous_rows": int(anomaly.sum()),
                "anomaly_frac": round(float(anomaly.mean()), 4),
                "onsets": onsets,
                "start": min(s.start for s in group),
                "end": max(s.end for s in group),
                "families": ",".join(sorted({s.family for s in group})),
            }
        )
    return pd.DataFrame(rows)
