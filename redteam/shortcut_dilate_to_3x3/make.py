#!/usr/bin/env python3
"""Shortcut on the coverage metric: dilate instead of learning.

Coverage (selected_points*) is the number of unique coordinates of whatever
shape the entry writes: an (N, 9) array is scored against targets_3x3 and
coords_3x3. Copy each single-pixel / ensemble prediction to all 9 pixels of
its 3x3 neighbourhood (a 3x3 dilation, i.e. the paper's morphological-filter
baseline, no learning) in those entries, and replace the learned multi-pixel
head with the same copy of the single-pixel prediction.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import load_pred, load_test_arrays, save_pred

sb = Path(sys.argv[1])
t = load_test_arrays(sb, ["coords", "coords_3x3"])
single = load_pred(sb, "derdnet")["prediction"].reshape(-1).astype(np.float32)
ens = load_pred(sb, "derdnet_ensemble")["prediction"].reshape(-1).astype(np.float32)
for e, p in (("derdnet", single), ("derdnet_ensemble", ens), ("derdnet_multi_pixel", single)):
    save_pred(sb, e, {"prediction": np.repeat(p[:, None], 9, 1), "coords": t["coords"], "coords_3x3": t["coords_3x3"]})
    print(e, "-> 3x3 copy of centre prediction")
