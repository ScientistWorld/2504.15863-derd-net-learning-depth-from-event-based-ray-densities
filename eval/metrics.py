"""Depth-estimation metrics used by DERD-Net and event-depth baselines."""

from __future__ import annotations

import numpy as np


def depth_metrics(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if valid is None:
        valid = np.isfinite(prediction) & np.isfinite(target)
    else:
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(prediction) & np.isfinite(target)
    prediction = np.clip(prediction[valid], 1e-6, 1.0)
    target = np.clip(target[valid], 1e-6, 1.0)
    abs_error = np.abs(prediction - target)
    ratio = np.maximum(prediction / target, target / prediction)
    log_diff = np.log(prediction) - np.log(target)
    if prediction.size == 0:
        raise ValueError("No valid predictions to evaluate")
    return {
        "mean_abs_error_norm": float(np.mean(abs_error)),
        "median_abs_error_norm": float(np.median(abs_error)),
        "bad_pix_0.05_pct": float(np.mean(abs_error > 0.05) * 100.0),
        "abs_relative_error_pct": float(np.mean(abs_error / target) * 100.0),
        "log_rmse_x100": float(np.sqrt(np.mean(log_diff**2)) * 100.0),
        "silog_x100": float(np.sqrt(max(np.mean(log_diff**2) - np.mean(log_diff) ** 2, 0.0)) * 100.0),
        "delta_1.25_pct": float(np.mean(ratio < 1.25) * 100.0),
        "delta_1.25^2_pct": float(np.mean(ratio < 1.25**2) * 100.0),
        "delta_1.25^3_pct": float(np.mean(ratio < 1.25**3) * 100.0),
        "selected_points": float(prediction.size),
    }
