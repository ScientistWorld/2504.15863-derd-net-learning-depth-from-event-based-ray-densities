#!/usr/bin/env python3
"""Evaluate prediction artifacts without importing from method/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.metrics import depth_metrics


def load_param_count(method_dir: Path) -> float:
    meta_path = method_dir / "metadata.json"
    if not meta_path.exists():
        return float("nan")
    return float(json.loads(meta_path.read_text()).get("param_count", float("nan")))


def load_depth_range(method_dir: Path) -> tuple[float, float] | None:
    meta_path = method_dir / "metadata.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    depth_range = meta.get("depth_range_m")
    if depth_range is None:
        return None
    return float(depth_range[0]), float(depth_range[1])


def unique_selected_points(data: np.lib.npyio.NpzFile) -> int | None:
    if "coords_3x3" in data and data["prediction"].ndim >= 2 and data["prediction"].shape[-1] == 9:
        coords = data["coords_3x3"].reshape(-1, 2)
    elif "coords" in data:
        coords = data["coords"].reshape(-1, 2)
    else:
        return None
    if coords.size == 0:
        return 0
    return int(np.unique(coords.astype(np.int64), axis=0).shape[0])


def evaluate_method(method_dir: Path) -> dict[str, float]:
    prediction_path = method_dir / "predictions.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {prediction_path}")
    data = np.load(prediction_path)
    metrics = depth_metrics(
        data["prediction"],
        data["target"],
        data["valid"] if "valid" in data else None,
        depth_range_m=load_depth_range(method_dir),
    )
    selected_points = unique_selected_points(data)
    if selected_points is not None:
        metrics["selected_points"] = float(selected_points)
        if "selected_points_million" in metrics:
            metrics["selected_points_million"] = float(selected_points / 1_000_000.0)
    metrics["param_count_k"] = load_param_count(method_dir) / 1000.0
    return metrics


def add_relative_improvement_metrics(results: dict[str, dict[str, float]]) -> None:
    """Add claim-level metrics derived from evaluated baseline and method outputs."""
    baseline = results.get("argmax_baseline")
    if not baseline:
        return
    baseline_mae = baseline.get("mean_abs_error_cm")
    if not isinstance(baseline_mae, (int, float)) or baseline_mae <= 0:
        return
    for method_name, metrics in results.items():
        if method_name == "argmax_baseline":
            continue
        mae = metrics.get("mean_abs_error_cm")
        if isinstance(mae, (int, float)):
            metrics["relative_mae_reduction_vs_argmax_pct"] = float((baseline_mae - mae) / baseline_mae * 100.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--derdnet-dir", type=Path, default=Path("checkpoints/mvsec_flying1_subdsi/derdnet"))
    parser.add_argument("--argmax-dir", type=Path, default=Path("checkpoints/mvsec_flying1_subdsi/argmax"))
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR][:MULTIPIXEL_DIR]",
        help="Evaluate one experiment. Can be repeated. All listed artifacts must exist.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    runs = args.run or [f"mvsec_flying1_subdsi:{args.derdnet_dir}:{args.argmax_dir}"]
    experiments = {}
    for run in runs:
        parts = run.split(":")
        if len(parts) not in {3, 4, 5}:
            raise SystemExit(
                "--run must have NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR][:MULTIPIXEL_DIR] "
                f"format, got: {run}"
            )
        name, derdnet_dir, argmax_dir = parts[:3]
        results = {}
        results["argmax_baseline"] = evaluate_method(Path(argmax_dir))
        results["derdnet_single_pixel"] = evaluate_method(Path(derdnet_dir))
        if len(parts) == 4:
            results["derdnet_ensemble"] = evaluate_method(Path(parts[3]))
        if len(parts) == 5:
            results["derdnet_ensemble"] = evaluate_method(Path(parts[3]))
            results["derdnet_multi_pixel"] = evaluate_method(Path(parts[4]))
        add_relative_improvement_metrics(results)
        experiments[name] = {"results": results}

    scores = {"experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
