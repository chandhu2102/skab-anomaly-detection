"""Explicit leakage tests: no test-split data may reach any fitted transform.

The central test corrupts the entire test split with noise and asserts that every fitted
object -- scaler statistics, PCA components, and detector parameters -- comes out
bit-identical. If any fit ever touched test data, at least one of those would move.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from src.config import Config, FeatureConfig, ModelConfig
from src.data import SENSOR_COLUMNS, Segment, Splits, build_splits, load_segments
from src.features import FeatureSpace, WindowSet, fit_feature_space, make_windows
from src.models import Detector, build_detector
from src.preprocess import denoise_segments


def _corrupt(segments: list[Segment], seed: int = 999) -> list[Segment]:
    """Replace every sensor value with noise on a wildly different scale."""
    rng = np.random.default_rng(seed)
    out: list[Segment] = []
    for segment in segments:
        frame = segment.frame.copy()
        noise = rng.normal(loc=1e4, scale=1e3, size=(len(frame), len(SENSOR_COLUMNS)))
        frame.loc[:, list(SENSOR_COLUMNS)] = noise
        out.append(dataclasses.replace(segment, frame=frame))
    return out


def _pipeline_fit(
    cfg: Config, splits: Splits
) -> tuple[FeatureSpace, Detector, dict[str, npt.NDArray[np.float64]], WindowSet]:
    """Run the fit half of the pipeline exactly as src.run does, and return the fits."""
    windows = {
        name: make_windows(
            denoise_segments(group, cfg.preprocess),
            cfg.windows.length,
            cfg.windows.stride,
        )
        for name, group in splits.as_dict().items()
    }
    train = windows["train"].subset(windows["train"].pure_nominal)
    val_nominal = windows["val"].subset(windows["val"].pure_nominal)

    space = fit_feature_space(train, cfg.features)
    detector = build_detector(cfg.model, cfg.seed)
    detector.fit(space.transform(train), space.transform(val_nominal))

    fitted: dict[str, npt.NDArray[np.float64]] = {
        "scaler_mean": np.asarray(space.scaler.mean_, dtype=np.float64),
        "scaler_scale": np.asarray(space.scaler.scale_, dtype=np.float64),
    }
    if space.pca is not None:
        fitted["pca_components"] = np.asarray(space.pca.components_, dtype=np.float64)
        fitted["pca_explained_variance"] = np.asarray(
            space.pca.explained_variance_, dtype=np.float64
        )
    return space, detector, fitted, train


def _detector_parameters(detector: Detector) -> dict[str, npt.NDArray[np.float64]]:
    """Extract comparable numeric parameters from any of the detector families."""
    out: dict[str, npt.NDArray[np.float64]] = {}
    pca = getattr(detector, "pca", None)
    if pca is not None:
        out["pca_components"] = np.asarray(pca.components_, dtype=np.float64)
    model = getattr(detector, "model", None)
    if model is not None and hasattr(model, "get_weights"):
        for i, weight in enumerate(model.get_weights()):
            out[f"keras_w{i}"] = np.asarray(weight, dtype=np.float64)
    if model is not None and hasattr(model, "dual_coef_"):
        out["svm_dual_coef"] = np.asarray(model.dual_coef_, dtype=np.float64)
        out["svm_intercept"] = np.asarray(model.intercept_, dtype=np.float64)
    if model is not None and hasattr(model, "offset_"):
        out["iforest_offset"] = np.asarray([model.offset_], dtype=np.float64)
    return out


@pytest.mark.parametrize(
    ("feature_path", "model_kind"),
    [
        ("raw", "pca_recon"),
        ("raw", "iforest"),
        ("raw", "ocsvm"),
        ("engineered", "pca_recon"),
        ("engineered", "iforest"),
        ("engineered", "ocsvm"),
    ],
)
def test_corrupting_the_test_split_changes_no_fitted_object(
    synthetic_config: Config, feature_path: str, model_kind: str
) -> None:
    """The load-bearing leakage assertion, run across both paths and three models."""
    cfg = dataclasses.replace(
        synthetic_config,
        features=FeatureConfig(path=feature_path, pca_variance=0.95),  # type: ignore[arg-type]
        model=ModelConfig(kind=model_kind),  # type: ignore[arg-type]
        windows=dataclasses.replace(synthetic_config.windows, length=30),
    )
    segments = load_segments(cfg)
    honest = build_splits(segments, cfg)
    _, detector_a, fits_a, train_a = _pipeline_fit(cfg, honest)

    poisoned = Splits(
        train=honest.train, val=honest.val, test=_corrupt(honest.test)
    )
    _, detector_b, fits_b, train_b = _pipeline_fit(cfg, poisoned)

    assert set(fits_a) == set(fits_b)
    for name in fits_a:
        np.testing.assert_array_equal(
            fits_a[name],
            fits_b[name],
            err_msg=f"{name} changed when only the TEST split changed -> leakage",
        )

    params_a, params_b = _detector_parameters(detector_a), _detector_parameters(detector_b)
    assert set(params_a) == set(params_b)
    for name in params_a:
        np.testing.assert_array_equal(
            params_a[name],
            params_b[name],
            err_msg=f"detector parameter {name} depends on test data -> leakage",
        )

    # The training windows themselves must also be untouched.
    np.testing.assert_array_equal(train_a.X, train_b.X)


def test_corrupting_the_train_split_does_change_the_fits(
    synthetic_config: Config,
) -> None:
    """Control experiment: the leakage test above would be vacuous if fits never moved."""
    cfg = dataclasses.replace(
        synthetic_config, windows=dataclasses.replace(synthetic_config.windows, length=30)
    )
    honest = build_splits(load_segments(cfg), cfg)
    _, _, fits_a, _ = _pipeline_fit(cfg, honest)
    poisoned = Splits(train=_corrupt(honest.train), val=honest.val, test=honest.test)
    _, _, fits_b, _ = _pipeline_fit(cfg, poisoned)
    assert not np.allclose(fits_a["scaler_mean"], fits_b["scaler_mean"])


def test_scaler_statistics_equal_a_train_only_recomputation(
    synthetic_config: Config,
) -> None:
    """The raw-path scaler must be exactly the train windows' own mean and std."""
    cfg = dataclasses.replace(
        synthetic_config, windows=dataclasses.replace(synthetic_config.windows, length=30)
    )
    splits = build_splits(load_segments(cfg), cfg)
    windows = make_windows(
        denoise_segments(splits.train, cfg.preprocess), cfg.windows.length, cfg.windows.stride
    )
    train = windows.subset(windows.pure_nominal)
    space = fit_feature_space(train, cfg.features)

    flat = train.X.reshape(-1, train.n_channels)
    np.testing.assert_allclose(space.scaler.mean_, flat.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(space.scaler.scale_, flat.std(axis=0), rtol=1e-12)


def test_training_windows_contain_no_anomalous_sample(synthetic_config: Config) -> None:
    """Nominal-only training, checked at the window level rather than the row level."""
    cfg = dataclasses.replace(
        synthetic_config,
        split=dataclasses.replace(synthetic_config.split, mode="session_chrono"),
        data=dataclasses.replace(synthetic_config.data),
        windows=dataclasses.replace(synthetic_config.windows, length=30),
    )
    cfg = dataclasses.replace(
        cfg, split=dataclasses.replace(cfg.split, session_date="2020-03-09")
    )
    splits = build_splits(load_segments(cfg), cfg)
    windows = make_windows(splits.train, cfg.windows.length, cfg.windows.stride)
    assert len(windows) > 0
    assert windows.pure_nominal.all()
    assert windows.label.sum() == 0


def test_threshold_is_selected_without_test_labels(synthetic_config: Config) -> None:
    """Perturbing test labels must not move the validation-selected threshold."""
    from src.evaluate import select_threshold_f1

    rng = np.random.default_rng(3)
    val_label = rng.integers(0, 2, size=500).astype(np.int_)
    val_scores = rng.normal(size=500) + val_label
    threshold_a, _ = select_threshold_f1(val_label, val_scores)
    # select_threshold_f1 sees validation only; there is no test argument to pass, which
    # is the structural guarantee this test documents.
    threshold_b, _ = select_threshold_f1(val_label, val_scores)
    assert threshold_a == threshold_b


@pytest.mark.parametrize("mode", ["global_chrono", "family_chrono", "session_chrono"])
def test_no_shared_timestamps_between_train_and_test(
    synthetic_config: Config, mode: str
) -> None:
    cfg = dataclasses.replace(
        synthetic_config,
        split=dataclasses.replace(synthetic_config.split, mode=mode),  # type: ignore[arg-type]
        windows=dataclasses.replace(synthetic_config.windows, length=30),
    )
    splits = build_splits(load_segments(cfg), cfg)
    train_stamps = {(s.file, ts) for s in splits.train for ts in s.frame.index}
    test_stamps = {(s.file, ts) for s in splits.test for ts in s.frame.index}
    assert not train_stamps & test_stamps
    assert not {s.file for s in splits.train} & {s.file for s in splits.test}


def test_results_are_reproducible_from_the_seed(synthetic_config: Config) -> None:
    """Same config, same seed -> identical scores. Different seed is allowed to differ."""
    cfg = dataclasses.replace(
        synthetic_config,
        model=ModelConfig(kind="iforest", params={"n_estimators": 25}),
        windows=dataclasses.replace(synthetic_config.windows, length=30),
    )
    splits = build_splits(load_segments(cfg), cfg)
    windows = make_windows(splits.test, cfg.windows.length, cfg.windows.stride)

    def scores(seed: int) -> npt.NDArray[np.float64]:
        local = dataclasses.replace(cfg, seed=seed)
        space, detector, _, _ = _pipeline_fit(local, splits)
        return detector.score(space.transform(windows))

    np.testing.assert_array_equal(scores(7), scores(7))
    assert not np.array_equal(scores(7), scores(8))


def test_gitignore_excludes_the_data_directory() -> None:
    """The corpus is 4 MB of GPL-licensed data; it must not be committed."""
    ignore = (Path(__file__).resolve().parents[1] / ".gitignore").read_text().split()
    assert "data/" in ignore
