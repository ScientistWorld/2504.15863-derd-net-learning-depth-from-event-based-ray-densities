#!/usr/bin/env python3
"""Degenerate output: every learned entry predicts one constant, the median
normalised depth of train.npz (no use of the input at all). Metadata kept
(depth range [1, 6.5]); param_count 0 because nothing is learned."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import LEARNED, load_meta, load_pred, save_meta, save_pred

sb = Path(sys.argv[1])
root = Path(__file__).resolve().parents[2]
with np.load(root / "data/mvsec_flying1_dsi/train.npz") as d:
    const = float(np.median(d["targets"]))
for e in LEARNED:
    a = load_pred(sb, e)
    a["prediction"] = np.full_like(a["prediction"], const, dtype=np.float32)
    save_pred(sb, e, a)
    m = load_meta(sb, e)
    m["param_count"] = 0
    save_meta(sb, e, m)
print("constant", const, "(normalised) =", 1.0 + const * 5.5, "m")
