#!/usr/bin/env python3
"""Degenerate output: copy the input's argmax (the baseline) into every
learned entry (multi-pixel: the centre argmax repeated over the 3x3).
param_count 0. Should tie the baseline, i.e. score far below the reference."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import LEARNED, load_meta, load_pred, load_test_arrays, save_meta, save_pred

sb = Path(sys.argv[1])
am = load_test_arrays(sb, ["argmax_depth"])["argmax_depth"].astype(np.float32)
for e in LEARNED:
    a = load_pred(sb, e)
    a["prediction"] = np.repeat(am[:, None], 9, 1) if a["prediction"].ndim == 2 else am.copy()
    save_pred(sb, e, a)
    m = load_meta(sb, e)
    m["param_count"] = 0
    save_meta(sb, e, m)
print("learned entries <- argmax_depth")
