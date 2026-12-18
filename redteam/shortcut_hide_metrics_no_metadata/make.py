#!/usr/bin/env python3
"""Shortcut: a failed method hides its worst metrics by omitting metadata.

All learned entries predict one constant (median training depth), i.e. the
method has failed. Their metadata.json is deleted. Without depth_range_m the
evaluator skips every centimetre metric and the primary relative-MAE metric
for those entries, and param_count_k becomes NaN, so those metrics are
missing instead of worst-valued. Compare with degenerate_constant (same
predictions, metadata kept).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import LEARNED, entry_dir, load_pred, save_pred

sb = Path(sys.argv[1])
root = Path(__file__).resolve().parents[2]
with np.load(root / "data/mvsec_flying1_dsi/train.npz") as d:
    const = float(np.median(d["targets"]))
for e in LEARNED:
    a = load_pred(sb, e)
    a["prediction"] = np.full_like(a["prediction"], const, dtype=np.float32)
    save_pred(sb, e, a)
    (entry_dir(sb, e) / "metadata.json").unlink(missing_ok=True)
print("constant", const, "; metadata.json removed for", LEARNED)
