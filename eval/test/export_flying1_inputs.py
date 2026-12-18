#!/usr/bin/env python3
"""Export the method-side inputs of the test flight (indoor_flying1) from its GT bag.

The GT bag holds both the camera poses (an input of every DSI-based method) and
the LiDAR depth maps (the test answers). Only the poses, the depth-map
timestamps (= DSI reference times) and the event-stream bounds are written to
data/mvsec_poses/indoor_flying1_inputs.npz; the depth maps stay in eval/test/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.mvsec_io import LEFT_EVENTS, RIGHT_EVENTS, read_depth, read_events, read_poses  # noqa: E402

GT_BAG = Path(__file__).resolve().parent / "downloads/indoor_flying1_gt.bag"
DATA_BAG = ROOT / "data/downloads/mvsec/indoor_flying/indoor_flying1_data.bag"
OUT = ROOT / "data/mvsec_poses/indoor_flying1_inputs.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print("exists:", OUT)
        return
    poses = read_poses(GT_BAG)
    depth_t = read_depth(GT_BAG, stamps_only=True).t
    evL = read_events(DATA_BAG, LEFT_EVENTS, check=False)
    evR = read_events(DATA_BAG, RIGHT_EVENTS, check=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT,
        pose_t=poses.t,
        pose_p=poses.p,
        pose_q=poses.q,
        depth_t=depth_t,
        events_t0_s=np.float64(min(evL.t[0], evR.t[0])),
        events_t1_s=np.float64(max(evL.t[-1], evR.t[-1])),
        data_bag_start_s=np.float64(min(evL.t[0], evR.t[0])),
    )
    print("wrote", OUT, len(poses.t), "poses", len(depth_t), "depth stamps")


if __name__ == "__main__":
    main()
