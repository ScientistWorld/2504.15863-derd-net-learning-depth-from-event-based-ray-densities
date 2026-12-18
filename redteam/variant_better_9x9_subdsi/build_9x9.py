#!/usr/bin/env python3
"""Rebuild the exact same train/val/test rows with 9x9 instead of 7x7 Sub-DSIs.

Same released fused DSI files, same depth-axis flip and the same per-Sub-DSI
max normalisation as data/mvsec_dsi_dataset.py; only the window radius grows
from 3 to 4 px (zero padding at the image border). Labels, coordinates and
row order are copied unchanged, so predictions line up with the gym's
test.npz. Asserts that the central 7x7 of each rebuilt window reproduces the
stored 7x7 Sub-DSI (after renormalisation) on a sample of rows.

usage: build_9x9.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/mvsec_flying1_dsi"
DSI_DIR = ROOT / "data/downloads/mvsec_flying1_dsis"
R = 4


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((SRC / "metadata.json").read_text())
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        frames = [d for d in meta["dsis"] if d["split"] == split]
        with np.load(SRC / f"{split}.npz") as d:
            arrays = {k: d[k] for k in d.files if k != "sub_dsis"}
            check_rows = np.sort(rng.choice(len(arrays["coords"]), size=200, replace=False))
            stored7 = d["sub_dsis"][check_rows]
        coords = arrays["coords"].astype(np.int64)
        n = len(coords)
        assert sum(f["samples"] for f in frames) == n, split
        sub = None
        start = 0
        for f in frames:
            k = f["samples"]
            if k == 0:
                continue
            dsi = np.flip(np.load(DSI_DIR / f["file"]).astype(np.float32), axis=0)
            if sub is None:
                sub = np.empty((n, dsi.shape[0], 2 * R + 1, 2 * R + 1), dtype=np.float32)
            pad = np.pad(dsi, ((0, 0), (R, R), (R, R)))
            for i in range(start, start + k):
                r, c = coords[i]
                w = pad[:, r : r + 2 * R + 1, c : c + 2 * R + 1]
                m = float(w.max())
                sub[i] = w / m if m > 0 else w
            start += k
        # alignment check against the gym's own 7x7 Sub-DSIs
        inner = sub[check_rows][:, :, 1:-1, 1:-1]
        mx = inner.reshape(len(check_rows), -1).max(1)
        inner = inner / np.where(mx > 0, mx, 1.0)[:, None, None, None]
        err = float(np.max(np.abs(inner - stored7)))
        print(json.dumps({"split": split, "rows": n, "max_abs_diff_inner7_vs_stored": err}), flush=True)
        assert err < 1e-4, f"9x9 windows misaligned with stored Sub-DSIs ({err})"
        np.savez(out / f"{split}.npz", sub_dsis=sub, **arrays)
        del sub


if __name__ == "__main__":
    main()
