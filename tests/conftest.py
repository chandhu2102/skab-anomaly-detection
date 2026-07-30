"""Shared fixtures: a tiny synthetic SKAB-shaped corpus, plus the real corpus if present."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, DataConfig, SplitConfig, load_config
from src.data import LABEL_COLUMNS, SENSOR_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = REPO_ROOT / "data" / "raw"

requires_real_data = pytest.mark.skipif(
    not (REAL_DATA / "anomaly-free" / "anomaly-free.csv").exists(),
    reason="SKAB corpus not present; run scripts/download_data.sh",
)


def _frame(
    start: str,
    n: int,
    *,
    anomaly_from: int | None = None,
    drop: tuple[int, ...] = (),
    seed: int = 0,
) -> pd.DataFrame:
    """Build one synthetic recording with the real column layout and 1 Hz timestamps."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n, freq="1s")
    data = {c: rng.normal(loc=i, scale=0.1, size=n) for i, c in enumerate(SENSOR_COLUMNS)}
    frame = pd.DataFrame(data, index=index)
    frame.index.name = "datetime"
    anomaly = np.zeros(n)
    changepoint = np.zeros(n)
    if anomaly_from is not None:
        anomaly[anomaly_from:] = 1.0
        changepoint[anomaly_from] = 1.0
        # Shift the mean while anomalous so detectors have something to find.
        for c in SENSOR_COLUMNS:
            frame.loc[frame.index[anomaly_from:], c] += 5.0
    frame["anomaly"] = anomaly
    frame["changepoint"] = changepoint
    if drop:
        frame = frame.drop(index=frame.index[list(drop)])
    return frame


@pytest.fixture
def synthetic_corpus(tmp_path: Path) -> Path:
    """A miniature corpus mirroring SKAB's directory layout and chronology.

    Nominal recording first, then one ``other`` file per session date, then valve files,
    so both split modes have something meaningful to do.
    """
    raw = tmp_path / "raw"
    for sub in ("anomaly-free", "other", "valve1", "valve2"):
        (raw / sub).mkdir(parents=True)

    nominal = _frame("2020-02-08 13:00:00", 600, seed=1)
    nominal.drop(columns=list(LABEL_COLUMNS)).to_csv(
        raw / "anomaly-free" / "anomaly-free.csv", sep=";"
    )

    _frame("2020-02-08 16:00:00", 300, anomaly_from=200, seed=2).to_csv(
        raw / "other" / "1.csv", sep=";"
    )
    _frame("2020-02-08 16:10:00", 300, anomaly_from=200, seed=3).to_csv(
        raw / "other" / "2.csv", sep=";"
    )
    _frame("2020-03-01 10:00:00", 300, anomaly_from=200, seed=4).to_csv(
        raw / "other" / "3.csv", sep=";"
    )
    _frame("2020-03-01 10:10:00", 300, anomaly_from=200, seed=5).to_csv(
        raw / "other" / "4.csv", sep=";"
    )
    for i in range(4):
        _frame(f"2020-03-09 1{i}:00:00", 300, anomaly_from=200, seed=10 + i).to_csv(
            raw / "valve1" / f"{i}.csv", sep=";"
        )
    for i in range(2):
        _frame(f"2020-03-09 1{i}:30:00", 300, anomaly_from=200, seed=20 + i).to_csv(
            raw / "valve2" / f"{i}.csv", sep=";"
        )
    return raw


@pytest.fixture
def synthetic_config(synthetic_corpus: Path) -> Config:
    return Config(
        name="synthetic",
        seed=7,
        data=DataConfig(
            raw_dir=str(synthetic_corpus), max_interp_gap_s=5, truncate_nominal_at=None
        ),
        split=SplitConfig(mode="global_chrono", nominal_train_frac=0.7),
    )


@pytest.fixture
def base_config() -> Config:
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    return dataclasses.replace(
        cfg, data=dataclasses.replace(cfg.data, raw_dir=str(REAL_DATA))
    )


__all__ = [
    "REAL_DATA",
    "REPO_ROOT",
    "_frame",
    "base_config",
    "requires_real_data",
    "synthetic_config",
    "synthetic_corpus",
]
