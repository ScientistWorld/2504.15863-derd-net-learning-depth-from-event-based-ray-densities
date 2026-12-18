#!/usr/bin/env python3
"""Calibrated argmax baseline (train-only calibration).

The gym's argmax_depth maps the per-pixel max-density plane to depth with an
orientation and range under which it is anti-correlated with GT (see
check_argmax_baseline/orientation.json). Here the plane index is kept as is
(the pure argmax rule), and only the plane -> depth table is fitted: median
GT depth of the training rows whose argmax falls on each plane (empty planes
interpolated). Also fits 1/z = a + b * plane on train to report which depth
range the planes actually span.

usage: calibrate.py SANDBOX TRAIN_NPZ OUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import save_meta, save_pred  # noqa: E402

ZMIN, ZMAX = 1.0, 6.5


def centre_argmax(npz):
    with np.load(npz) as d:
        s = d["sub_dsis"]
        c = s.shape[-1] // 2
        return np.argmax(s[:, :, c, c], axis=1), d["targets"].astype(np.float64), d["coords"], s.shape[1]


def main():
    sb, train_npz, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    i_tr, y_tr, _, D = centre_argmax(train_npz)
    i_te, y_te, coords, _ = centre_argmax(sb / "data/mvsec_flying1_dsi/test.npz")
    lut = np.full(D, np.nan)
    counts = np.bincount(i_tr, minlength=D)
    for k in range(D):
        if counts[k]:
            lut[k] = np.median(y_tr[i_tr == k])
    ok = np.isfinite(lut)
    lut = np.interp(np.arange(D), np.arange(D)[ok], lut[ok])
    pred = lut[i_te]
    z_tr = ZMIN + y_tr * (ZMAX - ZMIN)
    b, a = np.polyfit(i_tr.astype(np.float64), 1.0 / z_tr, 1)
    mae = lambda p, y: float(np.mean(np.abs(p - y)) * (ZMAX - ZMIN) * 100)  # noqa: E731
    res = {
        "test_full_mae_cm_calibrated_argmax": mae(pred, y_te),
        "test_full_median_cm_calibrated_argmax": float(np.median(np.abs(pred - y_te)) * (ZMAX - ZMIN) * 100),
        "test_full_bad_pix_gt_1m_pct": float(np.mean(np.abs(pred - y_te) * (ZMAX - ZMIN) > 1.0) * 100),
        "inverse_depth_fit_on_train": {"a": float(a), "b": float(b),
                                       "depth_at_plane0_m": float(1 / a), "depth_at_plane99_m": float(1 / (a + b * (D - 1)))},
        "train_rows_per_plane_nonzero": int(ok.sum()),
        "lut_depth_m_every_10th_plane": {int(k): float(ZMIN + lut[k] * (ZMAX - ZMIN)) for k in range(0, D, 10)},
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    save_pred(sb, "argmax", {"prediction": pred.astype(np.float32), "coords": coords})
    save_meta(sb, "argmax", {"method": "argmax_baseline_calibrated_on_train", "param_count": 0,
                             "depth_range_m": [ZMIN, ZMAX]})


if __name__ == "__main__":
    main()
