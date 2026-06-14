#!/usr/bin/env python3
"""Procedural DSI benchmark for DERD-Net.

The original MVSEC/DSEC DSI files are large and not bundled with the paper
release. This generator creates small ray-density volumes with the same
evaluation object: a local DSI column has a true inverse-depth peak embedded in
spatially coherent neighboring rays, plus distractor ray-count peaks that can
fool argmax depth selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _depth_axis(depth_planes: int) -> np.ndarray:
    return np.arange(depth_planes, dtype=np.float32)


def make_split(
    *,
    num_samples: int,
    depth_planes: int = 100,
    patch_size: int = 7,
    seed: int,
    hard: bool = True,
    distractor_scale: float = 1.0,
    ridge_scale: float = 1.0,
    noise_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = _depth_axis(depth_planes)[:, None, None]
    yy, xx = np.mgrid[:patch_size, :patch_size].astype(np.float32)
    center = (patch_size - 1) / 2.0
    spatial = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * 1.35**2))
    spatial = 0.35 + 0.65 * spatial

    sub_dsis = np.empty((num_samples, depth_planes, patch_size, patch_size), dtype=np.float32)
    targets = np.empty((num_samples,), dtype=np.float32)
    targets_3x3 = np.empty((num_samples, 9), dtype=np.float32)
    argmax_depth = np.empty((num_samples,), dtype=np.float32)

    min_plane, max_plane = 8, depth_planes - 9
    for i in range(num_samples):
        true_plane = int(rng.integers(min_plane, max_plane + 1))
        targets[i] = true_plane / (depth_planes - 1)

        slope_x = rng.normal(0.0, 0.32)
        slope_y = rng.normal(0.0, 0.32)
        local_plane = true_plane + slope_x * (xx - center) + slope_y * (yy - center)
        local_plane = np.clip(local_plane, min_plane, max_plane)
        neighborhood = local_plane[
            int(center) - 1 : int(center) + 2,
            int(center) - 1 : int(center) + 2,
        ]
        targets_3x3[i] = (neighborhood.reshape(-1) / (depth_planes - 1)).astype(np.float32)
        sigma = rng.uniform(1.15, 2.0)
        true_ridge = np.exp(-((z - local_plane[None, :, :]) ** 2) / (2 * sigma**2)) * spatial

        # Background events and small random rays.
        volume = rng.gamma(shape=1.15, scale=0.055 * noise_scale, size=true_ridge.shape).astype(np.float32)
        volume += ridge_scale * rng.uniform(2.1, 3.2) * true_ridge.astype(np.float32)

        # Add distractor peaks. They are sharper and often taller at the center,
        # but lack the local spatial/depth coherence DERD-Net is designed to use.
        n_distractors = int(rng.integers(1, 4 if hard else 3))
        for _ in range(n_distractors):
            distractor = int(rng.integers(min_plane, max_plane + 1))
            if abs(distractor - true_plane) < 7:
                distractor = min_plane + ((distractor + 17) % (max_plane - min_plane))
            amp = distractor_scale * rng.uniform(2.2, 4.2 if hard else 3.0)
            cy = int(np.clip(round(center + rng.normal(0, 1.2)), 0, patch_size - 1))
            cx = int(np.clip(round(center + rng.normal(0, 1.2)), 0, patch_size - 1))
            mask = np.zeros((patch_size, patch_size), dtype=np.float32)
            mask[cy, cx] = 1.0
            if rng.random() < 0.45:
                mask[int(center), int(center)] = max(mask[int(center), int(center)], rng.uniform(0.7, 1.0))
            volume += amp * np.exp(-((z - distractor) ** 2) / (2 * rng.uniform(0.25, 0.75) ** 2)) * mask

        # Low-amplitude neighboring ray clutter.
        for _ in range(int(rng.integers(1, 4))):
            clutter_plane = int(rng.integers(min_plane, max_plane + 1))
            volume[:, int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size))] += (
                rng.uniform(0.25, 0.65) * np.exp(-((np.arange(depth_planes) - clutter_plane) ** 2) / 7.5)
            )

        max_value = float(volume.max())
        if max_value > 0:
            volume /= max_value
        sub_dsis[i] = volume
        argmax_depth[i] = int(np.argmax(volume[:, patch_size // 2, patch_size // 2])) / (depth_planes - 1)

    return {
        "sub_dsis": sub_dsis,
        "targets": targets,
        "targets_3x3": targets_3x3,
        "argmax_depth": argmax_depth,
    }


def write_dataset(
    output_dir: Path,
    train: int,
    val: int,
    test: int,
    seed: int,
    *,
    hard: bool,
    distractor_scale: float,
    ridge_scale: float,
    noise_scale: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"depth_planes": 100, "patch_size": 7, "z_min": 1.0, "z_max": 6.5}
    for name, count, offset in [("train", train, 0), ("val", val, 1), ("test", test, 2)]:
        split = make_split(
            num_samples=count,
            seed=seed + offset,
            hard=hard,
            distractor_scale=distractor_scale,
            ridge_scale=ridge_scale,
            noise_scale=noise_scale,
            **{k: settings[k] for k in ["depth_planes", "patch_size"]},
        )
        np.savez_compressed(output_dir / f"{name}.npz", **split)
    (output_dir / "metadata.json").write_text(
        json.dumps(
            settings
            | {
                "seed": seed,
                "hard": hard,
                "distractor_scale": distractor_scale,
                "ridge_scale": ridge_scale,
                "noise_scale": noise_scale,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic_dsi"))
    parser.add_argument("--train", type=int, default=12000)
    parser.add_argument("--val", type=int, default=2000)
    parser.add_argument("--test", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20250415)
    parser.add_argument("--easy", action="store_true", help="Use weaker distractors for quick debugging.")
    parser.add_argument("--distractor-scale", type=float, default=1.0)
    parser.add_argument("--ridge-scale", type=float, default=1.0)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    args = parser.parse_args()
    write_dataset(
        args.output_dir,
        args.train,
        args.val,
        args.test,
        args.seed,
        hard=not args.easy,
        distractor_scale=args.distractor_scale,
        ridge_scale=args.ridge_scale,
        noise_scale=args.noise_scale,
    )


if __name__ == "__main__":
    main()
