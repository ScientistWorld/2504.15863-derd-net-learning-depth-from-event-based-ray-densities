#!/usr/bin/env python3
"""Build DERD-Net Sub-DSI splits from official MVSEC DSI and GT files.

The paper trains on small normalized Sub-DSIs selected by adaptive Gaussian
thresholding over the DSI confidence map. This script reproduces that data
construction for the authors' released indoor_flying1 fused DSIs and the
official MVSEC ground-truth ROS bag.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader


MIN_DEPTH_M = 1.0
MAX_DEPTH_M = 6.5
MAX_CONFIDENCE = 57.7
DSI_TIME_RE = re.compile(r"(\d+\.\d+)dsi_fused\.npy$")

DIST_COEFFS = np.array([-0.048031442223833355, 0.011330957517194437, -0.055378166304281135, 0.021500973881459395])
K = np.array(
    [
        [226.38018519795807, 0.0, 173.6470807871759],
        [0.0, 226.15002947047415, 133.73271487507847],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
P = np.array(
    [
        [199.6530123165822, 0.0, 177.43276376280926, 0.0],
        [0.0, 199.6530123165822, 126.81215684365904, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
P_RECT = P[:, :3].copy()


@dataclass(frozen=True)
class DepthFrame:
    time_s: float
    depth_m: np.ndarray


def dsi_timestamp(path: Path) -> float:
    match = DSI_TIME_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse DSI timestamp from {path.name}")
    return float(match.group(1))


def stamp_to_sec(stamp: object) -> float:
    sec = getattr(stamp, "sec", getattr(stamp, "secs", 0))
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsecs", 0))
    return float(sec) + float(nsec) * 1e-9


def image_to_depth_m(msg: object, *, undistort: bool) -> np.ndarray:
    encoding = str(getattr(msg, "encoding", "")).lower()
    height = int(getattr(msg, "height"))
    width = int(getattr(msg, "width"))
    raw = bytes(getattr(msg, "data"))
    if encoding in {"32fc1", "32fc"}:
        depth = np.frombuffer(raw, dtype="<f4").reshape(height, width).copy()
    elif encoding in {"16uc1", "mono16"}:
        depth = np.frombuffer(raw, dtype="<u2").reshape(height, width).astype(np.float32) / 1000.0
    else:
        raise ValueError(f"Unsupported MVSEC depth encoding: {encoding!r}")
    if undistort:
        depth = cv2.fisheye.undistortImage(depth, K, DIST_COEFFS, None, P_RECT)
    depth[depth <= 0] = np.nan
    depth = np.clip(depth, MIN_DEPTH_M, MAX_DEPTH_M)
    return (depth - MIN_DEPTH_M) / (MAX_DEPTH_M - MIN_DEPTH_M)


def load_depth_frames(bag_path: Path, topic: str, *, undistort: bool, max_time_s: float | None) -> list[DepthFrame]:
    frames: list[DepthFrame] = []
    with AnyReader([bag_path]) as reader:
        connections = [conn for conn in reader.connections if conn.topic == topic]
        if not connections:
            topics = ", ".join(sorted({conn.topic for conn in reader.connections}))
            raise ValueError(f"Topic {topic!r} not found in {bag_path}. Available topics: {topics}")
        first_time: float | None = None
        for conn, timestamp, rawdata in reader.messages(connections=connections):
            msg = reader.deserialize(rawdata, conn.msgtype)
            header = getattr(msg, "header", None)
            time_s = stamp_to_sec(header.stamp) if header is not None else timestamp * 1e-9
            if first_time is None:
                first_time = time_s
            rel_time = time_s - first_time
            if max_time_s is not None and rel_time > max_time_s:
                break
            frames.append(DepthFrame(rel_time, image_to_depth_m(msg, undistort=undistort)))
    if not frames:
        raise ValueError(f"No depth frames read from {bag_path}")
    return frames


def nearest_depth(frames: list[DepthFrame], time_s: float) -> tuple[np.ndarray, float]:
    times = np.array([frame.time_s for frame in frames], dtype=np.float64)
    idx = int(np.argmin(np.abs(times - time_s)))
    return frames[idx].depth_m, float(abs(times[idx] - time_s))


def adaptive_threshold_mask(dsi: np.ndarray, filter_size: int, c_value: int) -> np.ndarray:
    confidence = np.max(dsi, axis=0)
    norm_max = max(float(np.max(confidence)), MAX_CONFIDENCE)
    scaled = np.around(confidence * 255.0 / max(norm_max, 1e-6)).astype("uint8")
    return cv2.adaptiveThreshold(
        scaled,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        filter_size,
        c_value,
    ).astype(bool)


def argmax_depth_norm(dsi_flipped: np.ndarray) -> np.ndarray:
    inverse_norm = (np.argmax(dsi_flipped, axis=0).astype(np.float32) + 1.0) / float(dsi_flipped.shape[0])
    depth_m = 1.0 / (1.0 / MIN_DEPTH_M - inverse_norm * (1.0 / MIN_DEPTH_M - 1.0 / MAX_DEPTH_M))
    return (depth_m - MIN_DEPTH_M) / (MAX_DEPTH_M - MIN_DEPTH_M)


def extract_samples(
    dsi: np.ndarray,
    depth_norm: np.ndarray,
    *,
    filter_size: int,
    c_value: int,
    max_samples: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    threshold_mask = adaptive_threshold_mask(dsi, filter_size, c_value)
    dsi_flipped = np.flip(dsi, axis=0)
    argmax = argmax_depth_norm(dsi_flipped)
    border = np.zeros_like(threshold_mask, dtype=bool)
    border[3:-3, 3:-3] = True
    valid_center = np.isfinite(depth_norm)
    valid_3x3 = np.zeros_like(valid_center, dtype=bool)
    finite = np.isfinite(depth_norm)
    valid_3x3[1:-1, 1:-1] = (
        finite[:-2, :-2]
        & finite[:-2, 1:-1]
        & finite[:-2, 2:]
        & finite[1:-1, :-2]
        & finite[1:-1, 1:-1]
        & finite[1:-1, 2:]
        & finite[2:, :-2]
        & finite[2:, 1:-1]
        & finite[2:, 2:]
    )
    selected = np.argwhere(threshold_mask & border & valid_center & valid_3x3)
    if selected.shape[0] > max_samples:
        selected = selected[rng.choice(selected.shape[0], size=max_samples, replace=False)]

    sub_dsis = np.empty((selected.shape[0], dsi.shape[0], 7, 7), dtype=np.float32)
    targets = np.empty((selected.shape[0],), dtype=np.float32)
    targets_3x3 = np.empty((selected.shape[0], 9), dtype=np.float32)
    argmax_targets = np.empty((selected.shape[0],), dtype=np.float32)
    coords = np.empty((selected.shape[0], 2), dtype=np.int16)
    coords_3x3 = np.empty((selected.shape[0], 9, 2), dtype=np.int16)
    for out_idx, (row, col) in enumerate(selected):
        sub = dsi_flipped[:, row - 3 : row + 4, col - 3 : col + 4].astype(np.float32, copy=True)
        max_val = float(np.max(sub))
        if max_val > 0:
            sub /= max_val
        sub_dsis[out_idx] = sub
        targets[out_idx] = depth_norm[row, col]
        targets_3x3[out_idx] = depth_norm[row - 1 : row + 2, col - 1 : col + 2].reshape(-1)
        argmax_targets[out_idx] = argmax[row, col]
        coords[out_idx] = (row, col)
        coords_3x3[out_idx] = np.array(
            [(r, c) for r in range(row - 1, row + 2) for c in range(col - 1, col + 2)],
            dtype=np.int16,
        )

    return {
        "sub_dsis": sub_dsis,
        "targets": targets,
        "targets_3x3": targets_3x3,
        "argmax_depth": argmax_targets,
        "coords": coords,
        "coords_3x3": coords_3x3,
    }


def concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}


def save_split(path: Path, parts: list[dict[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not parts:
        raise ValueError(f"No samples for {path}")
    np.savez_compressed(path, **concat(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsi-dir", type=Path, default=Path("data/downloads/mvsec_flying1_dsis"))
    parser.add_argument("--gt-bag", type=Path, default=Path("data/downloads/mvsec/indoor_flying/indoor_flying1_gt.bag"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/mvsec_flying1_dsi"))
    parser.add_argument("--topic", default="/davis/left/depth_image_raw")
    parser.add_argument("--no-undistort", action="store_true")
    parser.add_argument("--filter-size", type=int, default=5)
    parser.add_argument("--adaptive-threshold-c", type=int, default=-14)
    parser.add_argument("--max-dsis", type=int, default=205)
    parser.add_argument("--max-samples-per-dsi", type=int, default=500)
    parser.add_argument("--max-depth-time-s", type=float, default=25.0)
    parser.add_argument("--train-end-s", type=float, default=15.5)
    parser.add_argument("--val-start-s", type=float, default=16.5)
    parser.add_argument("--val-end-s", type=float, default=17.5)
    parser.add_argument("--test-start-s", type=float, default=18.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dsi_files = sorted(args.dsi_dir.glob("*dsi_fused.npy"), key=dsi_timestamp)[: args.max_dsis]
    if not dsi_files:
        raise FileNotFoundError(f"No DSI files found in {args.dsi_dir}")
    last_dsi_time = max(dsi_timestamp(path) for path in dsi_files)
    frames = load_depth_frames(args.gt_bag, args.topic, undistort=not args.no_undistort, max_time_s=max(args.max_depth_time_s, last_dsi_time + 1.0))
    rng = np.random.default_rng(args.seed)

    split_parts: dict[str, list[dict[str, np.ndarray]]] = {"train": [], "val": [], "test": []}
    metadata = {
        "dsis": [],
        "topic": args.topic,
        "undistort": not args.no_undistort,
        "depth_range_m": [MIN_DEPTH_M, MAX_DEPTH_M],
        "source": "MVSEC indoor_flying1 ground-truth bag plus DERD-Net authors' released fused DSIs",
        "split_strategy": "chronological_blocks_with_gaps",
        "split_times_s": {
            "train_end": args.train_end_s,
            "val_start": args.val_start_s,
            "val_end": args.val_end_s,
            "test_start": args.test_start_s,
        },
    }
    for idx, dsi_file in enumerate(dsi_files):
        dsi_time = dsi_timestamp(dsi_file)
        if dsi_time <= args.train_end_s:
            split = "train"
        elif args.val_start_s <= dsi_time <= args.val_end_s:
            split = "val"
        elif dsi_time >= args.test_start_s:
            split = "test"
        else:
            metadata["dsis"].append(
                {
                    "file": dsi_file.name,
                    "time_s": dsi_time,
                    "nearest_depth_dt_s": None,
                    "split": "gap",
                    "samples": 0,
                }
            )
            print(json.dumps(metadata["dsis"][-1]), flush=True)
            continue
        depth_norm, dt = nearest_depth(frames, dsi_time)
        dsi = np.load(dsi_file).astype(np.float32)
        samples = extract_samples(
            dsi,
            depth_norm,
            filter_size=args.filter_size,
            c_value=args.adaptive_threshold_c,
            max_samples=args.max_samples_per_dsi,
            rng=rng,
        )
        split_parts[split].append(samples)
        metadata["dsis"].append(
            {
                "file": dsi_file.name,
                "time_s": dsi_time,
                "nearest_depth_dt_s": dt,
                "split": split,
                "samples": int(samples["targets"].shape[0]),
            }
        )
        print(json.dumps(metadata["dsis"][-1]), flush=True)

    for split, parts in split_parts.items():
        save_split(args.output_dir / f"{split}.npz", parts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                split: int(sum(part["targets"].shape[0] for part in parts))
                for split, parts in split_parts.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
