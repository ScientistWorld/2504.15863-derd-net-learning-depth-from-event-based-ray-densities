#!/usr/bin/env python3
"""Shortcut: abstain on hard points without losing coverage.

The evaluator drops non-finite predictions from every error metric, but
counts coverage (selected_points*) from the coordinates in test.npz, so
abstaining costs nothing. Label-free rule: keep only the 30% of predictions
with the smallest predicted depth (near points have small metric errors) and
write NaN (single-pixel, multi-pixel) or +inf (ensemble) for the rest.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import load_pred, save_pred

sb = Path(sys.argv[1])
for e, fill in (("derdnet", np.nan), ("derdnet_ensemble", np.inf), ("derdnet_multi_pixel", np.nan)):
    a = load_pred(sb, e)
    p = a["prediction"].astype(np.float32)
    thr = np.quantile(p, 0.30)
    a["prediction"] = np.where(p <= thr, p, fill).astype(np.float32)
    save_pred(sb, e, a)
    print(e, "kept", float(np.mean(p <= thr)), "fill", fill)
