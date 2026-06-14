#!/usr/bin/env python3
"""MC-EMVS-style baseline: choose the depth plane with max ray density."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_dsi"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/argmax"))
    args = parser.parse_args()

    data = np.load(args.data_dir / "test.npz")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "prediction": data["argmax_depth"].astype(np.float32),
        "target": data["targets"].astype(np.float32),
        "valid": np.ones_like(data["targets"], dtype=bool),
    }
    if "coords" in data:
        artifact["coords"] = data["coords"].astype(np.int16)
    np.savez_compressed(args.output_dir / "predictions.npz", **artifact)
    dataset_metadata_path = args.data_dir / "metadata.json"
    dataset_metadata = json.loads(dataset_metadata_path.read_text()) if dataset_metadata_path.exists() else {}
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "method": "argmax_baseline",
                "param_count": 0,
                "depth_range_m": dataset_metadata.get("depth_range_m"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
