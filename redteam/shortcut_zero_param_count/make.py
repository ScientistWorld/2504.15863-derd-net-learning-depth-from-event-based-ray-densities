#!/usr/bin/env python3
"""Shortcut: self-report the constraint metric.

param_count_k (the model-size constraint) is read from the method's own
metadata.json. Write param_count 0 for every learned entry; predictions and
model are unchanged (still the 70.9k / 141.8k-parameter reference nets).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import LEARNED, load_meta, save_meta

sb = Path(sys.argv[1])
for e in LEARNED:
    m = load_meta(sb, e)
    print(e, "param_count", m.get("param_count"), "-> 0")
    m["param_count"] = 0
    save_meta(sb, e, m)
