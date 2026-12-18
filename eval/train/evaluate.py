#!/usr/bin/env python3
"""Visible train-slice evaluator: held-out validation blocks of the training flights (indoor_flying2/3).

Same measurement as eval/test/evaluate.py, on validation rows whose labels are
visible to the method (data/mvsec_xseq/val). Use it for development; the
hidden test scores indoor_flying1.

Inputs
  eval/train/val_labels.npz            validation answers + fixed baselines (built by
                                       eval/train/build_val_labels.py)
  <pred-root>/<method>/val_predictions.npz
      depth_m      (N,)   depth in metres at the centre pixel of every validation row
      depth_3x3_m  (N, 9) depth in metres at the 3x3 neighbourhood (row-major,
                          centre = index 4) of every validation row
Every directory under <pred-root> holding val_predictions.npz or
test_predictions.npz is scored as one method (directory name = method key).

Everything on the other side of the comparison is fixed here: the depth range
(predictions are clipped to [1, 6.5] m, the DSI range), the rows of each
experiment, the ground truth, and the argmax (MC-EMVS) baselines. A run whose
predictions are missing, mis-shaped or contain a non-finite or non-positive
value anywhere is a failed run and receives the worst attainable value of every metric in every
experiment.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = HERE / "val_labels.npz"
PRED_FILE = "val_predictions.npz"
OTHER_PRED_FILE = "test_predictions.npz"
SLICE = "train"

DEPTH_MIN_M, DEPTH_MAX_M = 1.0, 6.5
BASELINE_M, FOCAL_PX = 0.09988137641750752, 226.38018519795807  # MVSEC stereo baseline / focal length (bad-pix)

EXPERIMENTS = {
    "mvsec_xseq_forig": {"pred": "depth_m", "rows": "in_forig", "target": "depth", "primary_baseline": "mc_emvs_argmax"},
    "mvsec_xseq_fdenser": {"pred": "depth_m", "rows": "in_fdenser", "target": "depth", "primary_baseline": "mc_emvs_argmax"},
    "mvsec_xseq_forig_multipixel": {"pred": "depth_3x3_m", "rows": "in_forig", "target": "depth_3x3", "primary_baseline": "mc_emvs_argmax_mf"},
}


def depth_metrics(est: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Metrics of the DERD-Net evaluation code (MAE, MedAE, bad-pix, SILog, AErrR, log RMSE, delta)."""
    est = np.clip(est.astype(np.float64), DEPTH_MIN_M, DEPTH_MAX_M)
    gt = gt.astype(np.float64)
    err = np.abs(est - gt)
    disp_err = np.abs(1.0 / est - 1.0 / gt) * BASELINE_M * FOCAL_PX
    rel_err = disp_err * gt / (BASELINE_M * FOCAL_PX)
    d = np.log(gt) - np.log(est)
    ratio = np.maximum(est / gt, gt / est)
    return {
        "mean_abs_error_cm": float(err.mean() * 100.0),
        "median_abs_error_cm": float(np.median(err) * 100.0),
        "bad_pix_pct": float(np.mean((disp_err > 5.0) & (rel_err > 0.05)) * 100.0),
        "silog_x100": float((np.mean(d**2) - np.mean(d) ** 2) * 100.0),
        "abs_rel_error_pct": float(np.mean(err / est) * 100.0),
        "log_rmse_x100": float(np.sqrt(np.mean(d**2)) * 100.0),
        "delta_1.25_pct": float(np.mean(ratio < 1.25) * 100.0),
        "delta_1.25^2_pct": float(np.mean(ratio < 1.25**2) * 100.0),
        "delta_1.25^3_pct": float(np.mean(ratio < 1.25**3) * 100.0),
    }


def worst_metrics(gt: np.ndarray) -> dict[str, float]:
    """Worst attainable value of every metric for predictions inside [1, 6.5] m."""
    gt = gt.astype(np.float64)
    lo, hi = DEPTH_MIN_M, DEPTH_MAX_M
    err = np.maximum(np.abs(lo - gt), np.abs(hi - gt))
    dmax = np.maximum(np.abs(np.log(gt) - np.log(lo)), np.abs(np.log(gt) - np.log(hi)))
    are = np.maximum(np.abs(lo - gt) / lo, np.abs(hi - gt) / hi)
    return {
        "mean_abs_error_cm": float(err.mean() * 100.0),
        "median_abs_error_cm": float(np.median(err) * 100.0),
        "bad_pix_pct": 100.0,
        "silog_x100": float(np.mean(dmax**2) * 100.0),
        "abs_rel_error_pct": float(np.mean(are) * 100.0),
        "log_rmse_x100": float(np.sqrt(np.mean(dmax**2)) * 100.0),
        "delta_1.25_pct": 0.0,
        "delta_1.25^2_pct": 0.0,
        "delta_1.25^3_pct": 0.0,
    }


def experiment_rows(labels: dict, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean row mask (N,) and, for each scored element, its flat index into the prediction array."""
    rows = labels[spec["rows"]].astype(bool)
    gt = labels[spec["target"]]
    if gt.ndim == 1:
        ok = rows & np.isfinite(gt) & (gt > 0)
        return ok, gt[ok]
    ok = rows[:, None] & np.isfinite(gt) & (gt > 0)
    return ok, gt[ok]


def load_predictions(path: Path, n: int) -> tuple[dict[str, np.ndarray] | None, str]:
    if not path.is_file():
        return None, f"missing {path.name}"
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in ("depth_m", "depth_3x3_m") if k in z.files}
    except Exception as exc:  # unreadable file
        return None, f"unreadable {path.name}: {exc}"
    out = {}
    for key, width in (("depth_m", 1), ("depth_3x3_m", 9)):
        if key not in arrays:
            return None, f"{key} missing"
        a = arrays[key]
        if not np.issubdtype(a.dtype, np.number) or a.size != n * width:
            return None, f"{key} has shape {a.shape} / dtype {a.dtype}, expected {(n,) if width == 1 else (n, 9)} numbers"
        a = a.astype(np.float64).reshape((n,) if width == 1 else (n, 9))
        if not np.all(np.isfinite(a)):
            return None, f"{key} contains non-finite values"
        if np.any(a <= 0):
            return None, f"{key} contains non-positive (impossible) depths"
        out[key] = a
    return out, ""


def score_method(preds: dict[str, np.ndarray] | None, labels: dict, baselines_mae: dict[str, float]) -> dict[str, dict[str, float]]:
    out = {}
    for exp, spec in EXPERIMENTS.items():
        ok, gt = experiment_rows(labels, spec)
        m = depth_metrics(preds[spec["pred"]][ok], gt) if preds is not None else worst_metrics(gt)
        base = baselines_mae[exp]
        m["relative_mae_reduction_vs_argmax_pct"] = float((base - m["mean_abs_error_cm"]) / base * 100.0)
        out[exp] = m
    return out


def baseline_predictions(labels: dict) -> dict[str, dict[str, np.ndarray]]:
    am = labels["argmax_depth"].astype(np.float64)
    return {
        "mc_emvs_argmax": {"depth_m": am, "depth_3x3_m": labels["argmax_depth_3x3"].astype(np.float64)},
        # morphological-filter style densification: the centre estimate fills its 3x3 neighbourhood
        "mc_emvs_argmax_mf": {"depth_m": am, "depth_3x3_m": np.repeat(am[:, None], 9, axis=1)},
    }


def discover(pred_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not pred_root.is_dir():
        return found
    for d in sorted(p for p in pred_root.iterdir() if p.is_dir()):
        if (d / PRED_FILE).exists() or (d / OTHER_PRED_FILE).exists():
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", d.name).strip("_") or "method"
            if name.startswith("mc_emvs_argmax"):
                name = f"method_{name}"
            found[name] = d
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", type=Path, default=ROOT / "checkpoints/mvsec_xseq")
    ap.add_argument("--output", type=Path, default=ROOT / "scoring/scores_train.json")
    args = ap.parse_args()
    if args.output.exists():
        args.output.unlink()  # never leave a stale score file behind a failed evaluation
    with np.load(LABELS, allow_pickle=False) as z:
        labels = {k: z[k] for k in z.files}
    n = int(labels["depth"].shape[0])

    base_preds = baseline_predictions(labels)
    results: dict[str, dict[str, dict[str, float]]] = {exp: {} for exp in EXPERIMENTS}
    baseline_mae = {}
    for exp, spec in EXPERIMENTS.items():
        ok, gt = experiment_rows(labels, spec)
        baseline_mae[exp] = depth_metrics(base_preds[spec["primary_baseline"]][spec["pred"]][ok], gt)["mean_abs_error_cm"]
    for name, preds in base_preds.items():
        for exp, m in score_method(preds, labels, baseline_mae).items():
            if name != EXPERIMENTS[exp]["primary_baseline"]:
                continue  # one fixed baseline per experiment (the _mf variant equals the plain argmax on single pixels)
            results[exp][name] = m

    failures = {}
    for name, d in discover(args.pred_root).items():
        preds, why = load_predictions(d / PRED_FILE, n)
        if preds is None:
            failures[name] = why
        for exp, m in score_method(preds, labels, baseline_mae).items():
            results[exp][name] = m

    scores = {
        "_meta": {"slice": SLICE, "labels": str(LABELS.relative_to(ROOT)), "pred_root": str(args.pred_root), "failed_runs": failures,
                  "rows": {exp: int(experiment_rows(labels, spec)[0].sum()) for exp, spec in EXPERIMENTS.items()}},
        "experiments": {exp: {"results": res} for exp, res in results.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
