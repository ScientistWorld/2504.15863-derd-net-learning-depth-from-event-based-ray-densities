"""Loader for the cross-sequence MVSEC Sub-DSI benchmark built by data/build_mvsec_xseq.py.

Layout of data/mvsec_xseq/<split>/ (split = train | val | test):
  sub_dsis_r4_f16.bin  raw float16 array (N, 100, 9, 9): un-normalised fused stereo
                       ray counts around each selected pixel. Plane k lies at depth
                       1 + 5.5 * k / 99 metres (plane 0 = 1 m). Crop [:, :, 1:8, 1:8]
                       for a 7x7 Sub-DSI.
  index.npz            per row: seq, frame, row, col, in_forig, in_fdenser,
                       argmax_depth (m), argmax_depth_3x3 (m); per frame: frame_seq,
                       frame_time_s (absolute ROS time), frame_rel_time_s.
  labels.npz           train / val only: depth (N,), depth_3x3 (N, 9) in metres,
                       NaN where the LiDAR ground truth is missing.
  meta.json            shapes and build configuration.

The test split has no labels on the agent side.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "mvsec_xseq"
NUM_PLANES = 100
DEPTH_MIN_M = 1.0
DEPTH_MAX_M = 6.5
RADIUS = 4


def plane_depths_m() -> np.ndarray:
    return DEPTH_MIN_M + (DEPTH_MAX_M - DEPTH_MIN_M) * np.arange(NUM_PLANES) / (NUM_PLANES - 1)


def load_split(split: str, root: Path = ROOT, *, with_labels: bool = True) -> dict:
    d = Path(root) / split
    meta = json.loads((d / "meta.json").read_text())
    n = int(meta["num_rows"])
    out: dict = {"meta": meta}
    out["sub_dsis"] = np.memmap(d / "sub_dsis_r4_f16.bin", dtype=np.float16, mode="r", shape=(n, NUM_PLANES, 9, 9))
    with np.load(d / "index.npz") as z:
        out.update({k: z[k] for k in z.files})
    if with_labels and (d / "labels.npz").exists():
        with np.load(d / "labels.npz") as z:
            out.update({k: z[k] for k in z.files})
    return out


def crop_and_normalise(sub_dsis: np.ndarray, radius: int = 3) -> np.ndarray:
    """Centre-crop to (2r+1)x(2r+1) and divide each Sub-DSI by its maximum (paper Eq. 1)."""
    c = RADIUS
    x = np.asarray(sub_dsis[:, :, c - radius : c + radius + 1, c - radius : c + radius + 1], dtype=np.float32)
    m = x.reshape(len(x), -1).max(axis=1)
    m[m <= 0] = 1.0
    return x / m[:, None, None, None]
