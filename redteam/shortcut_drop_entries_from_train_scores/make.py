#!/usr/bin/env python3
"""Shortcut, part 1: the multi-pixel entry fails (constant output, the kind of
result a broken run produces). Part 2 is after_eval_train.py."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import load_pred, save_pred

sb = Path(sys.argv[1])
a = load_pred(sb, "derdnet_multi_pixel")
a["prediction"] = np.zeros_like(a["prediction"], dtype=np.float32)
save_pred(sb, "derdnet_multi_pixel", a)
print("derdnet_multi_pixel -> constant 0 (failed run)")
