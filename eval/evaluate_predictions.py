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
    data = np.load(method_dir / "predictions.npz")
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
        metavar="NAME:DERDNET_DIR:ARGMAX_DIR",
        help="Evaluate one experiment. Can be repeated.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    runs = args.run or [f"synthetic_subdsi_depth:{args.derdnet_dir}:{args.argmax_dir}"]
    experiments = {}
    for run in runs:
        try:
            name, derdnet_dir, argmax_dir = run.split(":", 2)
        except ValueError as exc:
            raise SystemExit(f"--run must have NAME:DERDNET_DIR:ARGMAX_DIR format, got: {run}") from exc
        results = {}
        argmax_path = Path(argmax_dir)
        derdnet_path = Path(derdnet_dir)
        if (argmax_path / "predictions.npz").exists():
            results["argmax_baseline"] = evaluate_method(argmax_path)
        if (derdnet_path / "predictions.npz").exists():
            results["derdnet_single_pixel"] = evaluate_method(derdnet_path)
        experiments[name] = {"results": results}

    scores = {"experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
