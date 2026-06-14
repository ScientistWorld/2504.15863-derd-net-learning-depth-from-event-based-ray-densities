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


def evaluate_method(method_dir: Path) -> dict[str, float]:
    prediction_path = method_dir / "predictions.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {prediction_path}")
    data = np.load(prediction_path)
    metrics = depth_metrics(data["prediction"], data["target"], data["valid"] if "valid" in data else None)
    metrics["param_count_k"] = load_param_count(method_dir) / 1000.0
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--derdnet-dir", type=Path, default=Path("checkpoints/derdnet"))
    parser.add_argument("--argmax-dir", type=Path, default=Path("checkpoints/argmax"))
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR]",
        help="Evaluate one experiment. Can be repeated. All listed artifacts must exist.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    runs = args.run or [f"synthetic_subdsi_depth:{args.derdnet_dir}:{args.argmax_dir}"]
    experiments = {}
    for run in runs:
        parts = run.split(":")
        if len(parts) not in {3, 4}:
            raise SystemExit(f"--run must have NAME:DERDNET_DIR:ARGMAX_DIR[:ENSEMBLE_DIR] format, got: {run}")
        name, derdnet_dir, argmax_dir = parts[:3]
        results = {}
        results["argmax_baseline"] = evaluate_method(Path(argmax_dir))
        results["derdnet_single_pixel"] = evaluate_method(Path(derdnet_dir))
        if len(parts) == 4:
            results["derdnet_ensemble"] = evaluate_method(Path(parts[3]))
        experiments[name] = {"results": results}

    scores = {"experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
