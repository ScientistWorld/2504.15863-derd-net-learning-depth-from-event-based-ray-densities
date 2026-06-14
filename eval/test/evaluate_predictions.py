#!/usr/bin/env python3
"""Evaluate the held-out test slice from prediction artifacts.

The test slice mirrors eval/train but reads neutral dataset labels instead of
trusting method-owned prediction artifacts for targets or coordinates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


SLICE_NAME = "test"
SLICE_SEED = 250415863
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


def depth_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    depth_range_m: tuple[float, float] | None = None,
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if valid is None:
        valid = np.isfinite(prediction) & np.isfinite(target)
    else:
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(prediction) & np.isfinite(target)
    prediction = np.clip(prediction[valid], 1e-6, 1.0)
    target = np.clip(target[valid], 1e-6, 1.0)
    if prediction.size == 0:
        raise ValueError("No valid predictions to evaluate")

    abs_error = np.abs(prediction - target)
    ratio = np.maximum(prediction / target, target / prediction)
    log_diff = np.log(prediction) - np.log(target)
    metrics = {
        "mean_abs_error_norm": float(np.mean(abs_error)),
        "median_abs_error_norm": float(np.median(abs_error)),
        "bad_pix_0.05_pct": float(np.mean(abs_error > 0.05) * 100.0),
        "abs_relative_error_pct": float(np.mean(abs_error / target) * 100.0),
        "log_rmse_x100": float(np.sqrt(np.mean(log_diff**2)) * 100.0),
        "silog_x100": float(np.sqrt(max(np.mean(log_diff**2) - np.mean(log_diff) ** 2, 0.0)) * 100.0),
        "delta_1.25_pct": float(np.mean(ratio < 1.25) * 100.0),
        "delta_1.25^2_pct": float(np.mean(ratio < 1.25**2) * 100.0),
        "delta_1.25^3_pct": float(np.mean(ratio < 1.25**3) * 100.0),
        "selected_points": float(prediction.size),
    }
    if depth_range_m is not None:
        min_depth, max_depth = depth_range_m
        pred_m = min_depth + prediction * (max_depth - min_depth)
        target_m = min_depth + target * (max_depth - min_depth)
        abs_error_m = np.abs(pred_m - target_m)
        physical_ratio = np.maximum(pred_m / target_m, target_m / pred_m)
        physical_log_diff = np.log(pred_m) - np.log(target_m)
        metrics.update(
            {
                "mean_abs_error_cm": float(np.mean(abs_error_m) * 100.0),
                "median_abs_error_cm": float(np.median(abs_error_m) * 100.0),
                "bad_pix_pct": float(np.mean(abs_error_m > 1.0) * 100.0),
                "abs_relative_error_pct": float(np.mean(abs_error_m / target_m) * 100.0),
                "log_rmse_x100": float(np.sqrt(np.mean(physical_log_diff**2)) * 100.0),
                "silog_x100": float(
                    np.sqrt(max(np.mean(physical_log_diff**2) - np.mean(physical_log_diff) ** 2, 0.0))
                    * 100.0
                ),
                "delta_1.25_pct": float(np.mean(physical_ratio < 1.25) * 100.0),
                "delta_1.25^2_pct": float(np.mean(physical_ratio < 1.25**2) * 100.0),
                "delta_1.25^3_pct": float(np.mean(physical_ratio < 1.25**3) * 100.0),
                "selected_points_million": float(prediction.size / 1_000_000.0),
            }
        )
    return metrics


def unique_selected_points(data: dict[str, np.ndarray]) -> int | None:
    prediction = data["prediction"]
    if "coords_3x3" in data and prediction.ndim >= 2 and prediction.shape[-1] == 9:
        coords = data["coords_3x3"].reshape(-1, 2)
    elif "coords" in data:
        coords = data["coords"].reshape(-1, 2)
    else:
        return None
    if coords.size == 0:
        return 0
    return int(np.unique(coords.astype(np.int64), axis=0).shape[0])


def _hash_row(parts: list[np.ndarray]) -> int:
    digest = hashlib.blake2b(digest_size=8, person=b"derd-split")
    digest.update(str(SLICE_SEED).encode("ascii"))
    for part in parts:
        digest.update(np.ascontiguousarray(part).view(np.uint8))
    return int.from_bytes(digest.digest(), "little", signed=False)


def split_indices(prediction: np.ndarray, reference: dict[str, np.ndarray]) -> np.ndarray:
    length = int(prediction.shape[0])
    if length < 2:
        raise ValueError(f"Need at least two prediction rows to create train/test slices, got {length}")

    signature_arrays = [np.arange(length, dtype=np.int64).reshape(length, 1)]
    for key in ("coords", "coords_3x3", "target", "valid"):
        if key in reference and reference[key].shape[:1] == prediction.shape[:1]:
            signature_arrays.append(reference[key].reshape(length, -1))

    codes = np.fromiter(
        (_hash_row([signature[i] for signature in signature_arrays]) for i in range(length)),
        dtype=np.uint64,
        count=length,
    )
    permutation = np.argsort(codes, kind="mergesort")
    cutoff = length // 2
    selected = permutation[cutoff:]
    if selected.size == 0:
        raise ValueError("Test slice is empty")
    return np.sort(selected)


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


def load_sliced_prediction(method_dir: Path, data_file: Path) -> dict[str, np.ndarray]:
    prediction_path = method_dir / "predictions.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {prediction_path}")
    with np.load(prediction_path) as data:
        prediction = data["prediction"]
        reference = load_reference_arrays(data_file, prediction.shape)
        indices = split_indices(prediction, reference)
        sliced = {"prediction": prediction[indices]}
        for key, value in reference.items():
            if value.shape[:1] != prediction.shape[:1]:
                raise ValueError(
                    f"Reference array '{key}' length {value.shape[:1]} does not match prediction length "
                    f"{prediction.shape[:1]}"
                )
            sliced[key] = value[indices]
        for key in data.files:
            if key in {"prediction", "target", "valid", "coords", "coords_3x3"}:
                continue
            value = data[key]
            if value.shape[:1] == prediction.shape[:1]:
                sliced[key] = value[indices]
            else:
                sliced[key] = value
    return sliced


def evaluate_method(method_dir: Path, data_file: Path) -> dict[str, float]:
    data = load_sliced_prediction(method_dir, data_file)
    metrics = depth_metrics(
        data["prediction"],
        data["target"],
        data["valid"] if "valid" in data else None,
        depth_range_m=load_depth_range(method_dir),
    )
    selected_points = unique_selected_points(data)
    if selected_points is not None:
        metrics["selected_points"] = float(selected_points)
        metrics["selected_points_million"] = float(selected_points / 1_000_000.0)
    metrics["param_count_k"] = load_param_count(method_dir) / 1000.0
    return metrics


def add_relative_improvement_metrics(results: dict[str, dict[str, float]]) -> None:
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


def parse_run(run: str) -> tuple[str, dict[str, Path]]:
    parts = run.split(":")
    if len(parts) not in {3, 4, 5}:
        raise SystemExit(
            "--run must have NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR][:MULTIPIXEL_DIR] "
            f"format, got: {run}"
        )
    name, derdnet_dir, argmax_dir = parts[:3]
    methods = {
        "argmax_baseline": Path(argmax_dir),
        "derdnet_single_pixel": Path(derdnet_dir),
    }
    if len(parts) >= 4:
        methods["derdnet_ensemble"] = Path(parts[3])
    if len(parts) == 5:
        methods["derdnet_multi_pixel"] = Path(parts[4])
    return name, methods


def build_runs(args: argparse.Namespace) -> dict[str, dict[str, Path]]:
    if args.run:
        return dict(parse_run(run) for run in args.run)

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
    return {DEFAULT_EXPERIMENT: methods}


def load_train_method_keys(train_scores_path: Path) -> dict[str, list[str]]:
    if not train_scores_path.exists():
        return {}
    scores = json.loads(train_scores_path.read_text())
    experiments = scores.get("experiments", scores)
    keys = {}
    for experiment_name, experiment in experiments.items():
        if experiment_name.startswith("_"):
            continue
        results = experiment.get("results", experiment)
        if isinstance(results, dict):
            keys[experiment_name] = [name for name in results if not name.startswith("_")]
    return keys


def align_to_train_keys(
    runs: dict[str, dict[str, Path]],
    train_keys: dict[str, list[str]],
) -> dict[str, dict[str, Path]]:
    if not train_keys:
        return runs

    aligned: dict[str, dict[str, Path]] = {}
    for experiment_name, method_names in train_keys.items():
        if experiment_name not in runs:
            raise SystemExit(
                f"Train scores contain experiment '{experiment_name}', but no matching test artifact run was found"
            )
        available = runs[experiment_name]
        missing = [method_name for method_name in method_names if method_name not in available]
        if missing:
            missing_text = ", ".join(missing)
            raise SystemExit(
                f"Train scores for '{experiment_name}' contain methods not found on disk for test scoring: "
                f"{missing_text}"
            )
        aligned[experiment_name] = {method_name: available[method_name] for method_name in method_names}
    return aligned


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
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    train_keys = load_train_method_keys(args.train_scores)
    runs = align_to_train_keys(build_runs(args), train_keys)

    experiments = {}
    for experiment_name, method_dirs in runs.items():
        results = {method_name: evaluate_method(method_dir, args.data_file) for method_name, method_dir in method_dirs.items()}
        add_relative_improvement_metrics(results)
        experiments[experiment_name] = {"results": results}

    scores = {"_meta": {"slice": SLICE_NAME, "data_file": str(args.data_file)}, "experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
