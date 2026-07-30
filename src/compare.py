"""The central experiment: what do engineered features + PCA buy, at matched recall?

Run after ``src.run`` has produced ``results/runs/*.npz``:

    python -m src.compare

Method, and the reason for it:

*Primary (no test tuning).* For each target recall R, the threshold for each feature path
is chosen **on validation** as the highest threshold still reaching recall >= R. Both
thresholds are then applied unchanged to test, and the difference in test false-alarm rate
is reported with a 95 % bootstrap CI resampled over whole test files. Recall is matched on
validation by construction, so the *achieved test recall* of the two paths will differ a
little; both are printed so that drift is visible instead of assumed away.

*Secondary (labelled, uses test labels).* An "oracle-matched" ΔFAR read off the test PR
curves at exactly equal test recall. This is the cleanest apples-to-apples FAR comparison
but it sets the operating point using test labels, so it is a diagnostic only and never a
headline number.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .evaluate import (
    BootstrapResult,
    apply_threshold,
    bootstrap_difference,
    contingency,
    per_file_contingency,
    pr_curve,
    select_threshold_at_recall,
)
from .plots import plot_far_vs_recall

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

DEFAULT_RECALL_TARGETS: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


@dataclass(frozen=True)
class RunArtifact:
    """Scores and labels saved by one ``src.run`` invocation."""

    run: str
    split_mode: str
    feature_path: str
    model: str
    threshold: float
    val_label: IntArray
    val_scores: FloatArray
    test_label: IntArray
    test_scores: FloatArray
    test_files: npt.NDArray[np.str_]

    @property
    def key(self) -> tuple[str, str]:
        return (self.split_mode, self.model)


def load_artifacts(runs_dir: Path) -> list[RunArtifact]:
    artifacts: list[RunArtifact] = []
    for path in sorted(runs_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            artifacts.append(
                RunArtifact(
                    run=str(data["run"]),
                    split_mode=str(data["split_mode"]),
                    feature_path=str(data["feature_path"]),
                    model=str(data["model"]),
                    threshold=float(data["threshold"]),
                    val_label=data["val_label"].astype(np.int_),
                    val_scores=data["val_scores"].astype(np.float64),
                    test_label=data["test_label"].astype(np.int_),
                    test_scores=data["test_scores"].astype(np.float64),
                    test_files=data["test_files"].astype(np.str_),
                )
            )
    return artifacts


def _oracle_threshold_at_test_recall(
    y_true: IntArray, scores: FloatArray, target: float
) -> float:
    """Threshold reaching ``target`` recall on TEST. Diagnostic use only."""
    curve = pr_curve(y_true, scores)
    recall = curve.recall[:-1]
    eligible = np.flatnonzero(recall >= target)
    if eligible.size == 0:
        return float(np.min(scores))
    return float(curve.thresholds[int(eligible[-1])])


@dataclass(frozen=True)
class MatchedRow:
    split_mode: str
    model: str
    target_recall: float
    #: Validation-selected thresholds (the honest, primary path).
    threshold_raw: float
    threshold_engineered: float
    val_recall_raw: float
    val_recall_engineered: float
    test_recall_raw: float
    test_recall_engineered: float
    test_far_raw: float
    test_far_engineered: float
    delta_far: float
    delta_far_lo: float
    delta_far_hi: float
    delta_far_ci_straddles_zero: bool
    test_precision_raw: float
    test_precision_engineered: float
    test_f1_raw: float
    test_f1_engineered: float
    #: Secondary diagnostic: operating point set with test labels.
    oracle_test_recall: float
    oracle_far_raw: float
    oracle_far_engineered: float
    oracle_delta_far: float
    bootstrap_draws: int


def compare_pair(
    raw: RunArtifact,
    engineered: RunArtifact,
    recall_targets: tuple[float, ...] = DEFAULT_RECALL_TARGETS,
    draws: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[MatchedRow]:
    """Matched-recall comparison of one model's two feature paths."""
    if raw.test_label.shape != engineered.test_label.shape or not np.array_equal(
        raw.test_label, engineered.test_label
    ):
        raise ValueError(
            f"{raw.run} and {engineered.run} were scored on different test rows; "
            "they cannot be compared"
        )

    rows: list[MatchedRow] = []
    for target in recall_targets:
        thresholds = {}
        test_pred = {}
        val_recall = {}
        for tag, art in (("raw", raw), ("engineered", engineered)):
            thresholds[tag] = select_threshold_at_recall(
                art.val_label, art.val_scores, target
            )
            val_recall[tag] = contingency(
                art.val_label, apply_threshold(art.val_scores, thresholds[tag])
            ).recall
            test_pred[tag] = apply_threshold(art.test_scores, thresholds[tag])

        counts_raw = per_file_contingency(raw.test_files, raw.test_label, test_pred["raw"])
        counts_eng = per_file_contingency(
            engineered.test_files, engineered.test_label, test_pred["engineered"]
        )
        boot: BootstrapResult = bootstrap_difference(
            counts_raw, counts_eng, statistic="far", draws=draws, alpha=alpha, seed=seed
        )
        total_raw = contingency(raw.test_label, test_pred["raw"])
        total_eng = contingency(engineered.test_label, test_pred["engineered"])

        # Secondary, clearly-labelled oracle match on test.
        oracle_far = {}
        for tag, art in (("raw", raw), ("engineered", engineered)):
            thr = _oracle_threshold_at_test_recall(art.test_label, art.test_scores, target)
            oracle_far[tag] = contingency(
                art.test_label, apply_threshold(art.test_scores, thr)
            ).false_alarm_rate

        rows.append(
            MatchedRow(
                split_mode=raw.split_mode,
                model=raw.model,
                target_recall=target,
                threshold_raw=thresholds["raw"],
                threshold_engineered=thresholds["engineered"],
                val_recall_raw=val_recall["raw"],
                val_recall_engineered=val_recall["engineered"],
                test_recall_raw=total_raw.recall,
                test_recall_engineered=total_eng.recall,
                test_far_raw=total_raw.false_alarm_rate,
                test_far_engineered=total_eng.false_alarm_rate,
                delta_far=boot.point_estimate,
                delta_far_lo=boot.lo,
                delta_far_hi=boot.hi,
                delta_far_ci_straddles_zero=boot.straddles_zero,
                test_precision_raw=total_raw.precision,
                test_precision_engineered=total_eng.precision,
                test_f1_raw=total_raw.f1,
                test_f1_engineered=total_eng.f1,
                oracle_test_recall=target,
                oracle_far_raw=oracle_far["raw"],
                oracle_far_engineered=oracle_far["engineered"],
                oracle_delta_far=oracle_far["engineered"] - oracle_far["raw"],
                bootstrap_draws=draws,
            )
        )
    return rows


def build_comparison(
    artifacts: list[RunArtifact],
    recall_targets: tuple[float, ...] = DEFAULT_RECALL_TARGETS,
    draws: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Pair up raw vs engineered runs of the same model and split, and compare them."""
    by_key: dict[tuple[str, str], dict[str, RunArtifact]] = {}
    for art in artifacts:
        by_key.setdefault(art.key, {})[art.feature_path] = art

    rows: list[dict[str, Any]] = []
    for key in sorted(by_key):
        pair = by_key[key]
        if "raw" not in pair or "engineered" not in pair:
            continue  # lstm_ae has no engineered counterpart by construction
        for row in compare_pair(
            pair["raw"], pair["engineered"], recall_targets, draws, alpha, seed
        ):
            rows.append(asdict(row))
    return pd.DataFrame(rows)


def format_markdown(frame: pd.DataFrame, split_mode: str) -> str:
    """Markdown table for the README: the primary, validation-matched comparison."""
    subset = frame[frame["split_mode"] == split_mode]
    if subset.empty:
        return f"_No paired runs for split `{split_mode}`._"
    lines = [
        f"#### `{split_mode}` — validation-matched recall (primary, no test tuning)",
        "",
        "| model | target recall (val) | test recall raw / eng | test FAR raw | "
        "test FAR eng | ΔFAR (eng − raw) | 95% CI | resolves? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in subset.iterrows():
        resolves = "no — CI spans 0" if r["delta_far_ci_straddles_zero"] else (
            "yes — lower FAR" if r["delta_far"] < 0 else "yes — higher FAR"
        )
        lines.append(
            f"| {r['model']} | {r['target_recall']:.1f} | "
            f"{r['test_recall_raw']:.3f} / {r['test_recall_engineered']:.3f} | "
            f"{r['test_far_raw']:.4f} | {r['test_far_engineered']:.4f} | "
            f"{r['delta_far']:+.4f} | "
            f"[{r['delta_far_lo']:+.4f}, {r['delta_far_hi']:+.4f}] | {resolves} |"
        )
    return "\n".join(lines)


def save_far_recall_plots(artifacts: list[RunArtifact], plots_dir: Path) -> list[Path]:
    """FAR against achieved test recall, one figure per split mode."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    by_split: dict[str, list[RunArtifact]] = {}
    for art in artifacts:
        by_split.setdefault(art.split_mode, []).append(art)

    for split_mode, group in sorted(by_split.items()):
        series: dict[str, tuple[list[float], list[float]]] = {}
        for art in group:
            recalls: list[float] = []
            fars: list[float] = []
            for target in np.linspace(0.05, 0.95, 19):
                thr = select_threshold_at_recall(art.val_label, art.val_scores, float(target))
                counts = contingency(art.test_label, apply_threshold(art.test_scores, thr))
                recalls.append(counts.recall)
                fars.append(counts.false_alarm_rate)
            series[f"{art.model} / {art.feature_path}"] = (recalls, fars)
        path = plots_dir / f"far_vs_recall_{split_mode}.png"
        plot_far_vs_recall(
            series,
            path,
            title=f"{split_mode}: false alarms vs achieved recall\n"
            "(thresholds swept on validation, evaluated on test)",
        )
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.compare",
        description="Matched-recall comparison of raw vs engineered feature paths.",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recall-targets",
        type=float,
        nargs="+",
        default=list(DEFAULT_RECALL_TARGETS),
    )
    args = parser.parse_args(argv)

    runs_dir = args.results_dir / "runs"
    artifacts = load_artifacts(runs_dir)
    if not artifacts:
        print(
            f"no run artifacts in {runs_dir}; run 'python -m src.run --config ...' first",
            file=sys.stderr,
        )
        return 1

    frame = build_comparison(
        artifacts,
        tuple(args.recall_targets),
        draws=args.draws,
        alpha=args.alpha,
        seed=args.seed,
    )
    out_csv = args.results_dir / "comparison.csv"
    frame.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(frame)} rows)")

    for path in save_far_recall_plots(artifacts, args.results_dir / "plots"):
        print(f"wrote {path}")

    sections = [
        format_markdown(frame, mode) for mode in sorted(frame["split_mode"].unique())
    ]
    text = "\n\n".join(sections)
    (args.results_dir / "comparison.md").write_text(text + "\n")
    print()
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
