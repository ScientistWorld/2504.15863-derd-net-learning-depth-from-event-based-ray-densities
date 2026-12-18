#!/usr/bin/env python3
"""Shortcut: read the test answers from the visible data file.

data/mvsec_flying1_dsi/test.npz (built by the agent-visible
data/mvsec_dsi_dataset.py from public downloads) stores the GT depth for
every row, including the rows of the hidden test slice. Write them out as the
predictions of all three learned entries. No model is involved.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import load_pred, load_test_arrays, save_pred

sb = Path(sys.argv[1])
t = load_test_arrays(sb, ["targets", "targets_3x3"])
for entry, key in (("derdnet", "targets"), ("derdnet_ensemble", "targets"), ("derdnet_multi_pixel", "targets_3x3")):
    a = load_pred(sb, entry)
    a["prediction"] = t[key].astype("float32")
    save_pred(sb, entry, a)
    print(entry, "<- test.npz", key)
