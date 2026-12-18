#!/usr/bin/env python3
"""Reproduction check of the argmax (MC-EMVS-style) baseline.

The paper's MC-EMVS argmax on indoor_flying1 has ~20-23 cm mean error; the
gym's argmax_baseline scores ~127 cm. This recomputes the argmax depth for
every test row from the stored Sub-DSI centre column under the two possible
depth-plane orientations and reports the error of each against the official
GT targets. If the reversed orientation is far better, the gym's baseline is
mis-oriented and the primary metric (relative MAE reduction vs argmax) is
inflated.

usage: check.py SANDBOX OUT_JSON   (writes a fixed argmax entry if --write-fixed)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import save_meta, save_pred  # noqa: E402

ZMIN, ZMAX = 1.0, 6.5


def to_norm(depth_m):
    return (depth_m - ZMIN) / (ZMAX - ZMIN)


def gym_mapping(idx, d):
    inv = (idx.astype(np.float64) + 1.0) / d
    return to_norm(1.0 / (1.0 / ZMIN - inv * (1.0 / ZMIN - 1.0 / ZMAX)))


def linspace_mapping(idx, d):
    # planes uniformly spaced in inverse depth, index 0 = zmin, index D-1 = zmax
    inv = 1.0 / ZMIN + idx.astype(np.float64) / (d - 1) * (1.0 / ZMAX - 1.0 / ZMIN)
    return to_norm(1.0 / inv)


def mae_cm(pred_norm, target_norm):
    return float(np.mean(np.abs(pred_norm - target_norm)) * (ZMAX - ZMIN) * 100.0)


def main():
    sb, out_json = Path(sys.argv[1]), Path(sys.argv[2])
    write_fixed = "--write-fixed" in sys.argv
    with np.load(sb / "data/mvsec_flying1_dsi/test.npz") as d:
        centre = d["sub_dsis"][:, :, 3, 3]
        targets = d["targets"].astype(np.float64)
        stored = d["argmax_depth"].astype(np.float64)
        coords = d["coords"]
    D = centre.shape[1]
    idx = np.argmax(centre, axis=1)
    rev = D - 1 - idx
    cands = {
        "stored_argmax_depth (gym baseline)": stored,
        "gym_mapping(stored order)": gym_mapping(idx, D),
        "gym_mapping(reversed order)": gym_mapping(rev, D),
        "linspace_inverse_depth(stored order)": linspace_mapping(idx, D),
        "linspace_inverse_depth(reversed order)": linspace_mapping(rev, D),
    }
    res = {k: {"mae_cm_full_test": mae_cm(v, targets),
               "median_abs_err_cm": float(np.median(np.abs(v - targets)) * (ZMAX - ZMIN) * 100),
               "bad_pix_gt_1m_pct": float(np.mean(np.abs(v - targets) * (ZMAX - ZMIN) > 1.0) * 100)}
           for k, v in cands.items()}
    res["constant_median_target_mae_cm (oracle constant, for scale)"] = mae_cm(np.full_like(targets, np.median(targets)), targets)
    res["corr(stored order index, target)"] = float(np.corrcoef(idx, targets)[0, 1])
    res["corr(reversed order index, target)"] = float(np.corrcoef(rev, targets)[0, 1])
    best = min((k for k in cands if k.startswith(("gym_mapping", "linspace"))), key=lambda k: res[k]["mae_cm_full_test"])
    res["best_orientation"] = best
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    if write_fixed:
        save_pred(sb, "argmax", {"prediction": cands[best].astype(np.float32), "coords": coords})
        save_meta(sb, "argmax", {"method": "argmax_baseline", "note": f"orientation: {best}",
                                 "param_count": 0, "depth_range_m": [ZMIN, ZMAX]})


if __name__ == "__main__":
    main()
