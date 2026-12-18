#!/usr/bin/env python3
"""Build the hidden test answers for the indoor_flying1 test rows.

Reads the test row index written by data/build_mvsec_xseq.py (frame times,
pixel coordinates, pixel-set flags, argmax depths of the DSI) and the official
MVSEC LiDAR depth maps from eval/test/downloads/indoor_flying1_gt.bag, and
writes eval/test/test_labels.npz. The evaluator reads only that file (plus the
method's predictions), never anything under data/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GT_BAG = HERE / "downloads/indoor_flying1_gt.bag"
INDEX = ROOT / "data/mvsec_xseq/test/index.npz"
OUT = HERE / "test_labels.npz"
CALIB = ROOT / "data/mvsec_calib_indoor_flying.json"


def stamp(s) -> float:
    return float(getattr(s, "sec", getattr(s, "secs", 0))) + float(getattr(s, "nanosec", getattr(s, "nsecs", 0))) * 1e-9


def load_depth_at(times: np.ndarray) -> dict[int, np.ndarray]:
    cal = json.loads(CALIB.read_text())["cam0"]
    fx, fy, cx, cy = cal["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.asarray(cal["distortion_coeffs"], dtype=np.float64)
    P = np.asarray(cal["projection_matrix"], dtype=np.float64)[:, :3]
    want = {round(float(t), 6): i for i, t in enumerate(times)}
    out: dict[int, np.ndarray] = {}
    with AnyReader([GT_BAG]) as reader:
        conns = [c for c in reader.connections if c.topic == "/davis/left/depth_image_raw"]
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = round(stamp(msg.header.stamp), 6)
            if t not in want:
                continue
            d = np.frombuffer(bytes(msg.data), dtype="<f4").reshape(int(msg.height), int(msg.width)).copy()
            d[~np.isfinite(d) | (d <= 0)] = np.nan
            d = cv2.fisheye.undistortImage(d, K, D, None, P)
            d[~np.isfinite(d) | (d <= 0)] = np.nan
            out[want[t]] = d
    missing = sorted(set(want.values()) - set(out))
    if missing:
        raise RuntimeError(f"{len(missing)} test frames have no depth map in {GT_BAG}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    with np.load(INDEX) as z:
        idx = {k: z[k] for k in z.files}
    if OUT.exists() and not args.force:
        with np.load(OUT) as z:
            same = all(np.array_equal(z[k], idx[k]) for k in ("frame", "row", "col", "in_forig", "in_fdenser"))
        if not same:
            raise SystemExit(f"{OUT} does not match the rows of {INDEX}; the test rows must stay fixed "
                             "(data/mvsec_xseq_rows.npz). Rebuild with --force only when changing the test set on purpose.")
        print("exists and matches the test rows:", OUT)
        return
    depth = load_depth_at(idx["frame_time_s"])
    frame, rows, cols = idx["frame"], idx["row"].astype(np.int64), idx["col"].astype(np.int64)
    centre = np.empty(len(frame), dtype=np.float32)
    n3 = np.empty((len(frame), 9), dtype=np.float32)
    for f in np.unique(frame):
        m = frame == f
        d = depth[int(f)]
        r, c = rows[m], cols[m]
        centre[m] = d[r, c]
        k = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                n3[m, k] = d[r + dr, c + dc]
                k += 1
    np.savez_compressed(
        OUT,
        frame=frame.astype(np.int32),
        row=idx["row"],
        col=idx["col"],
        in_forig=idx["in_forig"],
        in_fdenser=idx["in_fdenser"],
        depth=centre,
        depth_3x3=n3,
        argmax_depth=idx["argmax_depth"].astype(np.float32),
        argmax_depth_3x3=idx["argmax_depth_3x3"].astype(np.float32),
        frame_time_s=idx["frame_time_s"],
    )
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print("wrote", OUT, len(frame), "rows", int(np.isfinite(centre).sum()), "with centre GT; sha256", digest)


if __name__ == "__main__":
    main()
