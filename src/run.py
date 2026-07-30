"""CLI entry point: ``python -m src.run --config configs/<name>.yaml``.

The order of operations here *is* the methodology:

1. load and resample, split chronologically, verify the split;
2. denoise (stateless) and window each split independently;
3. keep only pure-nominal training windows;
4. fit the scaler/PCA on **train**, transform val and test with it;
5. fit the detector on train (early stopping on nominal validation only);
6. choose the threshold on **validation**, then apply it unchanged to test.

Nothing downstream of step 4 ever sees test data before it has been transformed by
train-fitted objects, which is what ``tests/test_leakage.py`` asserts.
"""

from __future__ import annotations

import argparse
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .config import Config, load_config, set_seeds
from .data import Splits, build_splits, describe_splits, load_segments
from .evaluate import (
    Evaluation,
    evaluate_split,
    pr_curve,
    select_threshold_f1,
)
from .features import FeatureSpace, WindowSet, fit_feature_space, make_windows
from .models import Detector, build_detector
from .plots import plot_pr_curves, plot_scores_over_time
from .preprocess import denoise_segments

FloatArray = npt.NDArray[np.float64]


@dataclass
class RunOutput:
    config: Config
    splits: Splits
    windows: dict[str, WindowSet]
    feature_space: FeatureSpace
    detector: Detector
    scores: dict[str, FloatArray]
    threshold: float
    evaluations: dict[str, Evaluation]
    #: Dimensionality the detector actually consumes per window (flattened).
    n_input_features: int
    input_shape: tuple[int, ...]

    def row(self) -> dict[str, Any]:
        """One flat results row: provenance, split shape, then val and test metrics."""
        cfg = self.config
        train = self.windows["train"]
        row: dict[str, Any] = {
            "run": cfg.name,
            "seed": cfg.seed,
            "split_mode": cfg.split.mode,
            "feature_path": cfg.features.path,
            "model": cfg.model.kind,
            "denoise": cfg.preprocess.denoise,
            "window_length": cfg.windows.length,
            "window_stride": cfg.windows.stride,
            "score_is_reconstruction_error": self.detector.score_is_reconstruction_error,
            "n_train_windows": len(train),
            "n_val_windows": len(self.windows["val"]),
            "n_test_windows": len(self.windows["test"]),
            "n_input_features": self.n_input_features,
            "input_shape": "x".join(str(d) for d in self.input_shape),
            "pca_components": self.feature_space.n_components,
            "pca_explained_variance": self.feature_space.explained_variance,
            "epochs_run": self.detector.report.epochs_run,
            "best_val_loss": self.detector.report.best_val_loss,
        }
        row.update({f"model_{k}": v for k, v in self.detector.report.extra.items()})
        row.update(self.evaluations["val"].as_row(prefix="val_"))
        row.update(self.evaluations["test"].as_row(prefix="test_"))
        row.update(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            }
        )
        return row


def _windows_by_split(cfg: Config, splits: Splits) -> dict[str, WindowSet]:
    return {
        name: make_windows(
            denoise_segments(group, cfg.preprocess), cfg.windows.length, cfg.windows.stride
        )
        for name, group in splits.as_dict().items()
    }


def run_experiment(cfg: Config, verbose: bool = True) -> RunOutput:
    set_seeds(cfg.seed)

    segments = load_segments(cfg)
    splits = build_splits(segments, cfg)
    windows = _windows_by_split(cfg, splits)

    train = windows["train"].subset(windows["train"].pure_nominal)
    if len(train) == 0:
        raise ValueError("no pure-nominal training windows; check window length vs split")
    val_nominal = windows["val"].subset(windows["val"].pure_nominal)

    if verbose:
        print(f"[{cfg.name}] train={len(train)} (pure nominal) "
              f"val={len(windows['val'])} test={len(windows['test'])} windows")

    feature_space = fit_feature_space(train, cfg.features)
    transformed = {name: feature_space.transform(w) for name, w in windows.items()}
    train_X = feature_space.transform(train)
    val_nominal_X = feature_space.transform(val_nominal)

    detector = build_detector(cfg.model, cfg.seed)
    if detector.requires_sequences and train_X.ndim != 3:
        raise ValueError(
            f"model '{cfg.model.kind}' needs sequence input, but the "
            f"'{cfg.features.path}' feature path produces a flat vector per window. "
            "The engineered path collapses the time axis, so LSTM models only apply to "
            "the raw path."
        )
    if verbose:
        shape = "x".join(str(d) for d in train_X.shape[1:])
        print(f"[{cfg.name}] feature path '{cfg.features.path}' -> input {shape}")

    detector.fit(train_X, val_nominal_X)
    scores = {name: detector.score(X) for name, X in transformed.items()}

    threshold, val_f1 = select_threshold_f1(windows["val"].label, scores["val"])
    if verbose:
        print(f"[{cfg.name}] validation-selected threshold={threshold:.6g} (val F1={val_f1:.3f})")

    evaluations = {
        name: evaluate_split(name, windows[name], scores[name], threshold)
        for name in ("val", "test")
    }
    return RunOutput(
        config=cfg,
        splits=splits,
        windows=windows,
        feature_space=feature_space,
        detector=detector,
        scores=scores,
        threshold=threshold,
        evaluations=evaluations,
        n_input_features=int(np.prod(train_X.shape[1:])),
        input_shape=tuple(int(d) for d in train_X.shape[1:]),
    )


def upsert_metrics_row(row: dict[str, Any], path: Path) -> pd.DataFrame:
    """Append or replace this run's row in the metrics CSV, keyed by run name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[existing["run"] != row["run"]]
        frame = pd.concat([existing, frame], ignore_index=True)
    frame = frame.sort_values("run").reset_index(drop=True)
    # Fixed precision keeps the CSV stable across read/rewrite cycles: without it, other
    # runs' rows churn in the last significant digit every time a new row is upserted.
    frame.to_csv(path, index=False, float_format="%.10g")
    return frame


def save_artifacts(output: RunOutput) -> Path:
    """Persist scores and labels so src/compare.py never has to refit a model."""
    results = Path(output.config.results_dir)
    runs_dir = results / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{output.config.name}.npz"
    payload: dict[str, Any] = {
        "run": output.config.name,
        "split_mode": output.config.split.mode,
        "feature_path": output.config.features.path,
        "model": output.config.model.kind,
        "threshold": output.threshold,
    }
    for split in ("val", "test"):
        windows = output.windows[split]
        payload[f"{split}_scores"] = output.scores[split]
        payload[f"{split}_label"] = windows.label
        payload[f"{split}_files"] = windows.files
        payload[f"{split}_seg_keys"] = windows.seg_keys
        payload[f"{split}_end_ts"] = windows.end_ts.astype("int64")
    np.savez_compressed(path, **payload)
    return path


def save_plots(output: RunOutput) -> list[Path]:
    cfg = output.config
    plots_dir = Path(cfg.results_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    curves = {
        f"{split} ": pr_curve(output.windows[split].label, output.scores[split])
        for split in ("val", "test")
    }
    baseline = float(output.windows["test"].label.mean())
    pr_path = plots_dir / f"pr_{cfg.name}.png"
    plot_pr_curves(
        {k.strip(): v for k, v in curves.items()},
        pr_path,
        title=f"{cfg.name}: precision-recall (point-wise)",
        baseline_rate=baseline,
    )
    written.append(pr_path)

    score_path = plots_dir / f"scores_{cfg.name}.png"
    plot_scores_over_time(
        output.windows["test"],
        output.scores["test"],
        output.threshold,
        score_path,
        title=f"{cfg.name}: test anomaly score over time",
    )
    written.append(score_path)
    return written


def _print_summary(output: RunOutput) -> None:
    test = output.evaluations["test"]
    val = output.evaluations["val"]
    print(f"\n=== {output.config.name} ===")
    print(f"  threshold (from validation): {output.threshold:.6g}")
    for name, ev in (("val", val), ("test", test)):
        print(
            f"  {name:4}  P={ev.raw.precision:.3f} R={ev.raw.recall:.3f} "
            f"F1={ev.raw.f1:.3f} PR-AUC={ev.pr_auc:.3f} FAR={ev.raw.false_alarm_rate:.4f}"
        )
    print(
        f"  test point-adjusted (inflated): P={test.pa.precision:.3f} "
        f"R={test.pa.recall:.3f} F1={test.pa.f1:.3f}"
    )
    latency = test.latency
    median = "n/a" if latency.median_s is None else f"{latency.median_s:.0f}s"
    print(
        f"  test detection latency: median={median} "
        f"detected {latency.n_detected}/{latency.n_events} events"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.run", description="Run one SKAB anomaly-detection experiment."
    )
    parser.add_argument("--config", required=True, type=Path, help="path to an experiment YAML")
    parser.add_argument("--no-plots", action="store_true", help="skip figure generation")
    parser.add_argument(
        "--quiet", action="store_true", help="suppress progress output (metrics still written)"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    output = run_experiment(cfg, verbose=not args.quiet)

    results = Path(cfg.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    upsert_metrics_row(output.row(), results / "metrics.csv")
    describe_splits(output.splits).to_csv(
        results / f"splits_{cfg.split.mode}.csv", index=False
    )
    save_artifacts(output)
    if not args.no_plots:
        save_plots(output)
    if not args.quiet:
        _print_summary(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
