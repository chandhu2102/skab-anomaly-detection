"""Typed experiment configuration, loaded from YAML with single-level ``extends``.

One YAML per experiment variant lives in ``configs/``. Every field that can change a
number in ``results/`` is here, so a results row plus its config fully determines the run.
"""

from __future__ import annotations

import dataclasses
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import yaml

DenoiseKind = Literal["none", "rolling_median", "savgol"]
FeaturePath = Literal["raw", "engineered"]
SplitMode = Literal["global_chrono", "family_chrono", "session_chrono"]
ModelKind = Literal["dense_ae", "lstm_ae", "pca_recon", "iforest", "ocsvm"]


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = "data/raw"
    freq: str = "1s"
    #: Gaps up to this many seconds are linearly interpolated; longer gaps split the
    #: recording into separate segments and windows never span the break.
    max_interp_gap_s: int = 5
    #: ``anomaly-free.csv`` overlaps the first labelled file (``other/5.csv`` starts
    #: 16:06:48). Truncating here keeps the nominal train/val data strictly earlier in
    #: wall-clock time than every labelled file.
    truncate_nominal_at: str | None = "2020-02-08 16:06:47"


@dataclass(frozen=True)
class SplitConfig:
    mode: SplitMode = "global_chrono"
    #: Fraction of the (truncated) nominal recording used for training; the remainder
    #: becomes the nominal part of validation. Used by global_chrono / family_chrono.
    nominal_train_frac: float = 0.7
    #: ``session_chrono`` only: the recording session to work inside. The testbed ran at a
    #: different operating point on each date, so staying within one session removes the
    #: cross-session drift that swamps the anomaly signal in the other two modes.
    session_date: str = "2020-03-09"
    #: ``session_chrono`` only: share of that session's files (in time order) given to
    #: train and to val; the remainder is test.
    session_train_frac: float = 0.3
    session_val_frac: float = 0.3


@dataclass(frozen=True)
class PreprocessConfig:
    denoise: DenoiseKind = "none"
    denoise_window: int = 5
    savgol_polyorder: int = 2


@dataclass(frozen=True)
class WindowConfig:
    length: int = 60
    stride: int = 1


@dataclass(frozen=True)
class FeatureConfig:
    path: FeaturePath = "raw"
    #: PCA target explained variance (engineered path only). ``None`` disables PCA.
    pca_variance: float | None = 0.95
    #: Number of equal-width rFFT band-power features per channel.
    n_spectral_bands: int = 3


@dataclass(frozen=True)
class ModelConfig:
    kind: ModelKind = "pca_recon"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalConfig:
    #: Validation rule used to pick the headline operating point.
    threshold_rule: Literal["f1_max"] = "f1_max"
    #: Validation recall targets for the matched-recall comparison.
    recall_targets: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    bootstrap_draws: int = 2000
    bootstrap_alpha: float = 0.05


@dataclass(frozen=True)
class Config:
    name: str
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    windows: WindowConfig = field(default_factory=WindowConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    results_dir: str = "results"

    def as_flat_dict(self) -> dict[str, Any]:
        """Flatten to ``section.field`` keys for provenance columns in results rows."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                for sub in dataclasses.fields(value):
                    out[f"{f.name}.{sub.name}"] = getattr(value, sub.name)
            else:
                out[f.name] = value
        return out


_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "split": SplitConfig,
    "preprocess": PreprocessConfig,
    "windows": WindowConfig,
    "features": FeatureConfig,
    "model": ModelConfig,
    "eval": EvalConfig,
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(cast(dict[str, Any], merged[key]), value)
        else:
            merged[key] = value
    return merged


def _read_yaml_with_extends(path: Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"circular 'extends' chain at {resolved}")
    with resolved.open() as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"{resolved} must contain a YAML mapping")
    parent_name = raw.pop("extends", None)
    if parent_name is None:
        return cast(dict[str, Any], raw)
    parent = _read_yaml_with_extends(
        resolved.parent / str(parent_name), _seen | {resolved}
    )
    return _deep_merge(parent, cast(dict[str, Any], raw))


def load_config(path: str | Path) -> Config:
    """Load a config YAML, resolving ``extends:`` against the file's own directory."""
    raw = _read_yaml_with_extends(Path(path))

    if "name" not in raw:
        raw["name"] = Path(path).stem

    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _SECTIONS:
            if not isinstance(value, dict):
                raise TypeError(f"config section '{key}' must be a mapping")
            section_cls = _SECTIONS[key]
            known = {f.name for f in dataclasses.fields(section_cls)}
            unknown = set(value) - known
            if unknown:
                raise ValueError(f"unknown keys in '{key}': {sorted(unknown)}")
            if key == "eval" and "recall_targets" in value:
                value = {**value, "recall_targets": tuple(value["recall_targets"])}
            kwargs[key] = section_cls(**value)
        else:
            kwargs[key] = value

    known_top = {f.name for f in dataclasses.fields(Config)}
    unknown_top = set(kwargs) - known_top
    if unknown_top:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown_top)}")
    return Config(**kwargs)


def set_seeds(seed: int) -> None:
    """Seed every RNG the pipeline touches, and ask TensorFlow for determinism.

    Called once at the top of a run so that results reproduce from the recorded seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(seed)
    np.random.seed(seed)
    try:  # keras is optional for the non-neural configs and for most tests
        import keras
    except ImportError:  # pragma: no cover - exercised only without TF installed
        return
    keras.utils.set_random_seed(seed)
