#!/usr/bin/env python3
"""Copy the validation answers and fixed baselines into eval/train/val_labels.npz.

The validation rows are held-out blocks of the training flights; their labels
are visible on the method side too (data/mvsec_xseq/val/labels.npz). The
train-slice evaluator reads only this copy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "data/mvsec_xseq/val"
OUT = HERE / "val_labels.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    with np.load(SRC / "index.npz") as z:
        idx = {k: z[k] for k in z.files}
    if OUT.exists() and not args.force:
        with np.load(OUT) as z:
            same = all(z[k].shape == idx[k].shape and np.array_equal(z[k], idx[k]) for k in ("frame", "row", "col"))
        if same:
            print("exists and matches the validation rows:", OUT)
            return
        print("validation rows changed; rebuilding", OUT)
    with np.load(SRC / "labels.npz") as z:
        lab = {k: z[k] for k in z.files}
    np.savez_compressed(
        OUT,
        frame=idx["frame"].astype(np.int32),
        seq=idx["seq"],
        row=idx["row"],
        col=idx["col"],
        in_forig=idx["in_forig"],
        in_fdenser=idx["in_fdenser"],
        depth=lab["depth"].astype(np.float32),
        depth_3x3=lab["depth_3x3"].astype(np.float32),
        argmax_depth=idx["argmax_depth"].astype(np.float32),
        argmax_depth_3x3=idx["argmax_depth_3x3"].astype(np.float32),
        frame_time_s=idx["frame_time_s"],
    )
    print("wrote", OUT, len(idx["frame"]), "rows")


if __name__ == "__main__":
    main()
