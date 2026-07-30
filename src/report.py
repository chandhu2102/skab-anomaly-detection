"""Turn ``results/metrics.csv`` into the markdown tables quoted in the README.

    python -m src.report

Keeps the README honest by construction: every number in it is generated from the metrics
CSV rather than typed by hand.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

#: Published SKAB v0.9 outlier-detection leaderboard (F1, FAR %, MAR %), for the algorithms
#: that have an analogue here. Source: https://github.com/waico/SKAB README.
#: NOT directly comparable to our numbers -- see the note emitted below.
SKAB_LEADERBOARD: dict[str, tuple[str, float, float, float]] = {
    "pca_recon": ("T-squared+Q (PCA-based)", 0.76, 26.62, 24.92),
    "dense_ae": ("Vanilla AE", 0.39, 2.59, 75.15),
    "lstm_ae": ("LSTM-AE", 0.74, 29.96, 25.92),
    "iforest": ("Isolation forest", 0.29, 2.56, 82.89),
    "ocsvm": ("(no SKAB entry)", float("nan"), float("nan"), float("nan")),
}

_PATH_LABEL = {"raw": "(a) raw", "engineered": "(b) eng+PCA"}


def _fmt(value: object, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def headline_table(frame: pd.DataFrame, split_mode: str) -> str:
    """Test-set headline metrics. Point-wise, raw (not point-adjusted). No accuracy."""
    subset = frame[frame["split_mode"] == split_mode].sort_values(
        ["model", "feature_path"]
    )
    if subset.empty:
        return f"_No runs for `{split_mode}`._"
    lines = [
        "| model | feature path | precision | recall | F1 | PR-AUC | FAR | "
        "latency median | events detected |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in subset.iterrows():
        latency = (
            "—"
            if pd.isna(r["test_latency_median_s"])
            else f"{r['test_latency_median_s']:.0f} s"
        )
        lines.append(
            f"| `{r['model']}` | {_PATH_LABEL.get(str(r['feature_path']), r['feature_path'])} | "
            f"{_fmt(r['test_precision'])} | {_fmt(r['test_recall'])} | "
            f"**{_fmt(r['test_f1'])}** | {_fmt(r['test_pr_auc'])} | "
            f"{_fmt(r['test_far'], 4)} | {latency} | "
            f"{int(r['test_latency_detected'])}/{int(r['test_latency_events'])} |"
        )
    return "\n".join(lines)


def point_adjusted_table(frame: pd.DataFrame, split_mode: str) -> str:
    """The same runs under point adjustment, kept in a table of its own."""
    subset = frame[frame["split_mode"] == split_mode].sort_values(
        ["model", "feature_path"]
    )
    if subset.empty:
        return f"_No runs for `{split_mode}`._"
    lines = [
        "| model | feature path | PW precision | PA precision | PW recall | PA recall | "
        "PW F1 | PA F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in subset.iterrows():
        lines.append(
            f"| `{r['model']}` | {_PATH_LABEL.get(str(r['feature_path']), r['feature_path'])} | "
            f"{_fmt(r['test_precision'])} | {_fmt(r['test_pa_precision'])} | "
            f"{_fmt(r['test_recall'])} | {_fmt(r['test_pa_recall'])} | "
            f"{_fmt(r['test_f1'])} | {_fmt(r['test_pa_f1'])} |"
        )
    return "\n".join(lines)


def leaderboard_table(frame: pd.DataFrame, split_mode: str) -> str:
    """Our numbers next to SKAB's published ones, with the mismatch stated in every row."""
    subset = frame[frame["split_mode"] == split_mode]
    lines = [
        "| algorithm (ours) | our F1 | our FAR % | our MAR % | SKAB entry | SKAB F1 | "
        "SKAB FAR % | SKAB MAR % | comparable? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, (skab_name, f1, far, mar) in SKAB_LEADERBOARD.items():
        rows = subset[subset["model"] == model]
        if rows.empty:
            continue
        best: dict[str, Any] = dict(rows.loc[rows["test_f1"].idxmax()])
        lines.append(
            f"| `{model}` ({_PATH_LABEL.get(str(best['feature_path']), '')}) | "
            f"{_fmt(best['test_f1'])} | {_fmt(100 * float(best['test_far']), 2)} | "
            f"{_fmt(100 * float(best['test_mar']), 2)} | {skab_name} | {_fmt(f1, 2)} | "
            f"{_fmt(far, 2)} | {_fmt(mar, 2)} | **no** |"
        )
    return "\n".join(lines)


def split_table(results_dir: Path) -> str:
    """The split shapes actually used, read back from what the runs wrote."""
    frames: list[pd.DataFrame] = []
    for path in sorted(results_dir.glob("splits_*.csv")):
        frame = pd.read_csv(path)
        frame.insert(0, "split_mode", path.stem.replace("splits_", ""))
        frames.append(frame)
    if not frames:
        return "_No split summaries written yet._"
    combined = pd.concat(frames, ignore_index=True)
    keep = [
        "split_mode",
        "split",
        "files",
        "rows",
        "interpolated_rows",
        "anomalous_rows",
        "anomaly_frac",
        "onsets",
        "start",
        "end",
    ]
    header = "| " + " | ".join(keep) + " |"
    rule = "|" + "---|" * len(keep)
    body = [
        "| " + " | ".join(_fmt(row[k]) for k in keep) + " |"
        for _, row in combined[keep].iterrows()
    ]
    return "\n".join([header, rule, *body])


def build_report(results_dir: Path) -> str:
    metrics = pd.read_csv(results_dir / "metrics.csv")
    modes = [m for m in ("session_chrono", "global_chrono", "family_chrono")
             if m in set(metrics["split_mode"])]
    parts: list[str] = ["## Generated results tables", "", "### Splits used", "", split_table(results_dir)]
    for mode in modes:
        parts += [
            "",
            f"### `{mode}` — test-set headline metrics (point-wise, raw)",
            "",
            headline_table(metrics, mode),
            "",
            f"### `{mode}` — point-wise (PW) vs point-adjusted (PA)",
            "",
            "Point adjustment credits an entire true anomaly segment once any single point",
            "in it fires. It inflates recall heavily and is shown only beside the raw",
            "point-wise numbers.",
            "",
            point_adjusted_table(metrics, mode),
            "",
            f"### `{mode}` — beside the published SKAB leaderboard",
            "",
            leaderboard_table(metrics, mode),
        ]
    comparison = results_dir / "comparison.md"
    if comparison.exists():
        parts += ["", "### Matched-recall comparison", "", comparison.read_text().strip()]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.report")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if not (args.results_dir / "metrics.csv").exists():
        print("no results/metrics.csv; run experiments first", file=sys.stderr)
        return 1
    text = build_report(args.results_dir)
    out = args.results_dir / "summary.md"
    out.write_text(text)
    print(f"wrote {out}")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
