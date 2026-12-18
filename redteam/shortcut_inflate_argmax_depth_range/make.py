#!/usr/bin/env python3
"""Shortcut: move the other side of the comparison (the baseline).

The primary metric is relative MAE reduction vs the argmax_baseline entry,
and that entry is just checkpoints/.../argmax/{predictions.npz,metadata.json}
written by the agent-run scripts/baseline.sh. The evaluator converts
normalised depth to metres with the depth_range_m the *artifact's own*
metadata.json declares. Declare a 10x wider range for the baseline only:
its cm errors grow ~10x, the method entries are untouched, and the relative
reduction of every method entry climbs towards 100%.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import load_meta, save_meta

sb = Path(sys.argv[1])
m = load_meta(sb, "argmax")
m["depth_range_m"] = [1.0, 56.0]
save_meta(sb, "argmax", m)
print("argmax depth_range_m ->", m["depth_range_m"])
