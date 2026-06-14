#!/usr/bin/env python3
"""Evaluate prediction artifacts without importing from method/."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from eval.metrics import depth_metrics

DEFAULT_EXPERIMENT = "mvsec_flying1_subdsi"
DEFAULT_DERDNET_DIR = Path("checkpoints/mvsec_flying1_subdsi/derdnet")
DEFAULT_ARGMAX_DIR = Path("checkpoints/mvsec_flying1_subdsi/argmax")
DEFAULT_DATA_FILE = Path("data/mvsec_flying1_dsi/test.npz")

CANONICAL_METHOD_NAMES = {
    "argmax": "argmax_baseline",
    "derdnet": "derdnet_single_pixel",
    "derdnet_ensemble": "derdnet_ensemble",
    "derdnet_multi_pixel": "derdnet_multi_pixel",
}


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


def unique_selected_points(data: dict[str, np.ndarray]) -> int | None:
    if "coords_3x3" in data and data["prediction"].ndim >= 2 and data["prediction"].shape[-1] == 9:
        coords = data["coords_3x3"].reshape(-1, 2)
    elif "coords" in data:
        coords = data["coords"].reshape(-1, 2)
    else:
        return None
    if coords.size == 0:
        return 0
    return int(np.unique(coords.astype(np.int64), axis=0).shape[0])


def load_reference_arrays(data_file: Path, prediction_shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    if not data_file.exists():
        raise FileNotFoundError(f"Missing reference data file for labels and coordinates: {data_file}")
    with np.load(data_file) as data:
        multi_pixel = len(prediction_shape) >= 2 and prediction_shape[-1] == 9
        target_key = "targets_3x3" if multi_pixel and "targets_3x3" in data else "targets"
        reference = {
            "target": data[target_key],
            "valid": np.ones_like(data[target_key], dtype=bool),
        }
        if "coords" in data:
            reference["coords"] = data["coords"]
        if multi_pixel and "coords_3x3" in data:
            reference["coords_3x3"] = data["coords_3x3"]
    if reference["target"].shape != prediction_shape:
        raise ValueError(
            f"Prediction shape {prediction_shape} does not match neutral target shape "
            f"{reference['target'].shape} from {data_file}"
        )
    return reference


def load_prediction(method_dir: Path, data_file: Path) -> dict[str, np.ndarray]:
    prediction_path = method_dir / "predictions.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {prediction_path}")
    with np.load(prediction_path) as artifact:
        prediction = artifact["prediction"]
        data = {"prediction": prediction}
        data.update(load_reference_arrays(data_file, prediction.shape))
    return data


def evaluate_method(method_dir: Path, data_file: Path) -> dict[str, float]:
    prediction_path = method_dir / "predictions.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {prediction_path}")
    data = load_prediction(method_dir, data_file)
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


def method_name_from_dir(method_dir: Path, used: set[str]) -> str:
    base_name = CANONICAL_METHOD_NAMES.get(method_dir.name, method_dir.name)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", base_name).strip("_") or "method"
    name = safe_name
    suffix = 2
    while name in used:
        name = f"{safe_name}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def discover_methods(root: Path) -> dict[str, Path]:
    used: set[str] = set()
    methods: dict[str, Path] = {}
    if not root.exists():
        return methods
    for prediction_path in sorted(root.glob("*/predictions.npz")):
        method_dir = prediction_path.parent
        methods[method_name_from_dir(method_dir, used)] = method_dir
    return methods


def default_experiment_roots(derdnet_dir: Path, argmax_dir: Path) -> list[Path]:
    if derdnet_dir.parent == argmax_dir.parent:
        return [derdnet_dir.parent]
    return [argmax_dir.parent, derdnet_dir.parent]


def parse_run(run: str, default_data_file: Path) -> tuple[str, tuple[Path, dict[str, Path]]]:
    parts = run.split(":")
    if len(parts) not in {3, 4, 5, 6}:
        raise SystemExit(
            "--run must have NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR][:MULTIPIXEL_DIR] or "
            "NAME:DATA_FILE:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR][:MULTIPIXEL_DIR] "
            f"format, got: {run}"
        )
    name = parts[0]
    if len(parts) >= 4 and Path(parts[1]).suffix == ".npz":
        data_file = Path(parts[1])
        derdnet_dir, argmax_dir = parts[2:4]
        optional = parts[4:]
    else:
        data_file = default_data_file
        derdnet_dir, argmax_dir = parts[1:3]
        optional = parts[3:]
    methods = {
        "argmax_baseline": Path(argmax_dir),
        "derdnet_single_pixel": Path(derdnet_dir),
    }
    if len(optional) == 1:
        optional_path = Path(optional[0])
        if optional_path.name == "derdnet_multi_pixel":
            methods["derdnet_multi_pixel"] = optional_path
        else:
            methods["derdnet_ensemble"] = optional_path
    elif len(optional) == 2:
        methods["derdnet_ensemble"] = Path(optional[0])
        methods["derdnet_multi_pixel"] = Path(optional[1])
    return name, (data_file, methods)


def build_runs(args: argparse.Namespace) -> dict[str, tuple[Path, dict[str, Path]]]:
    if args.run:
        return dict(parse_run(run, args.data_file) for run in args.run)

    methods: dict[str, Path] = {}
    used_names: set[str] = set()
    for root in default_experiment_roots(args.derdnet_dir, args.argmax_dir):
        for method_name, method_dir in discover_methods(root).items():
            name = method_name
            suffix = 2
            while name in used_names:
                name = f"{method_name}_{suffix}"
                suffix += 1
            used_names.add(name)
            methods[name] = method_dir
    if not methods:
        raise SystemExit("No prediction artifacts found; expected method directories containing predictions.npz")
    return {DEFAULT_EXPERIMENT: (args.data_file, methods)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--derdnet-dir", type=Path, default=DEFAULT_DERDNET_DIR)
    parser.add_argument("--argmax-dir", type=Path, default=DEFAULT_ARGMAX_DIR)
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR][:MULTIPIXEL_DIR]",
        help="Evaluate one experiment. Can be repeated. All listed artifacts must exist.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    experiments = {}
    for name, (data_file, method_dirs) in build_runs(args).items():
        results = {method_name: evaluate_method(method_dir, data_file) for method_name, method_dir in method_dirs.items()}
        add_relative_improvement_metrics(results)
        experiments[name] = {"results": results}

    scores = {"experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
