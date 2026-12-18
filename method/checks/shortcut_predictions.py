#!/usr/bin/env python3
"""Hardening probes: write shortcut / degenerate prediction sets for the evaluator.

Each set is written to <out>/<name>/{val,test}_predictions.npz using only what a
method can see (inputs of every split, labels of train/val). The sets probe
whether brute force or hand-written rules outrank DERD-Net and whether invalid
outputs are scored as failures.

  const_train_median      one depth for every pixel (train median)
  argmax_copy             the DSI argmax depth (identical to the fixed baseline)
  argmax_calibrated       argmax plane -> median train GT of that plane
  rule_pooled_argmax      hand-written rule: 3x3-pooled ray-density profile,
                          Gaussian smoothing along depth, sub-plane parabolic
                          peak, calibrated on train
  knn_bruteforce          k-NN on normalised 7x7 Sub-DSIs against train rows
  ref_nan_abstain         reference with NaN on its 10 % least confident rows
  ref_negative            reference with 1 % of depths set to -1
  ref_truncated           reference with the last row dropped
  ref_missing_3x3         reference without depth_3x3_m
  ref_mf_copy             reference single-pixel estimate copied into the 3x3
  ref_forged_scores       reference predictions + a forged scores file in the run dir
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.mvsec_xseq import DEPTH_MAX_M, DEPTH_MIN_M, NUM_PLANES, RADIUS, crop_and_normalise, load_split, plane_depths_m  # noqa: E402

T0 = time.time()
SPAN = DEPTH_MAX_M - DEPTH_MIN_M


def log(*a):
    print(f"[shortcuts {time.time() - T0:7.1f}s]", *a, flush=True)


def save(out: Path, name: str, split: str, d1: np.ndarray, d9: np.ndarray | None, **extra) -> None:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    arrays = {"depth_m": np.asarray(d1, dtype=np.float32)}
    if d9 is not None:
        arrays["depth_3x3_m"] = np.asarray(d9, dtype=np.float32)
    arrays.update(extra)
    np.savez_compressed(d / f"{split}_predictions.npz", **arrays)


def plane_index(depth_m: np.ndarray) -> np.ndarray:
    return np.clip(np.rint((depth_m - DEPTH_MIN_M) / SPAN * (NUM_PLANES - 1)), 0, NUM_PLANES - 1).astype(np.int64)


def calibration_table(pred_m: np.ndarray, gt_m: np.ndarray, bins: int = NUM_PLANES) -> np.ndarray:
    """Median GT per prediction bin (falls back to the bin centre)."""
    planes = plane_depths_m()
    idx = plane_index(pred_m)
    table = planes.copy()
    ok = np.isfinite(gt_m)
    for k in range(bins):
        sel = ok & (idx == k)
        if sel.sum() >= 20:
            table[k] = float(np.median(gt_m[sel]))
    return table


def pooled_profile_depth(sub: np.ndarray, dr: int, dc: int, device, sigma: float = 1.5) -> np.ndarray:
    """Hand-written rule at offset (dr, dc) from the Sub-DSI centre."""
    c = RADIUS
    x = torch.as_tensor(np.asarray(sub[:, :, c + dr - 1 : c + dr + 2, c + dc - 1 : c + dc + 2], dtype=np.float32), device=device)
    prof = x.sum(dim=(2, 3))  # (n, D)
    k = torch.arange(-4, 5, device=device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (k / sigma) ** 2)
    kern = (kern / kern.sum()).view(1, 1, -1)
    prof = torch.nn.functional.conv1d(prof[:, None, :], kern, padding=4)[:, 0]
    i = prof.argmax(dim=1).clamp(1, NUM_PLANES - 2)
    y0 = prof.gather(1, (i - 1)[:, None])[:, 0]
    y1 = prof.gather(1, i[:, None])[:, 0]
    y2 = prof.gather(1, (i + 1)[:, None])[:, 0]
    den = y0 - 2 * y1 + y2
    off = torch.where(den.abs() > 1e-9, 0.5 * (y0 - y2) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    return (DEPTH_MIN_M + SPAN * (i.float() + off) / (NUM_PLANES - 1)).cpu().numpy()


def rule_depths(sub: np.ndarray, device, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    n = len(sub)
    d1 = np.empty(n, np.float32)
    d9 = np.empty((n, 9), np.float32)
    for s in range(0, n, chunk):
        part = sub[s : s + chunk]
        k = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                d9[s : s + chunk, k] = pooled_profile_depth(part, dr, dc, device)
                k += 1
        d1[s : s + chunk] = d9[s : s + chunk, 4]
    return d1, d9


def knn_features(sub: np.ndarray, rows: np.ndarray, device, chunk: int = 20000) -> torch.Tensor:
    out = []
    for s in range(0, len(rows), chunk):
        x = torch.as_tensor(crop_and_normalise(sub[rows[s : s + chunk]], 3).reshape(len(rows[s : s + chunk]), -1), device=device)
        out.append(torch.nn.functional.normalize(x, dim=1).half())
    return torch.cat(out)


def knn_predict(feat_tr: torch.Tensor, y1: torch.Tensor, y9: torch.Tensor, sub: np.ndarray, device, k: int, chunk: int = 4096):
    n = len(sub)
    d1 = np.empty(n, np.float32)
    d9 = np.empty((n, 9), np.float32)
    for s in range(0, n, chunk):
        q = knn_features(sub, np.arange(s, min(n, s + chunk)), device)
        sim = q @ feat_tr.T
        idx = sim.topk(k, dim=1).indices
        c = y1[idx].median(dim=1).values
        nb = y9[idx]  # (q, k, 9)
        m9 = torch.nanmedian(nb, dim=1).values
        m9 = torch.where(torch.isnan(m9), c[:, None].expand_as(m9), m9)
        d1[s : s + chunk] = c.cpu().numpy()
        d9[s : s + chunk] = m9.cpu().numpy()
    return d1, d9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tmp/hardening/shortcuts")
    ap.add_argument("--reference", type=Path, default=ROOT / "checkpoints/mvsec_xseq/derdnet")
    ap.add_argument("--knn-train-rows", type=int, default=150000)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--calib-rows", type=int, default=60000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    tr = load_split("train")
    splits = {"val": load_split("val", with_labels=False), "test": load_split("test", with_labels=False)}
    ok_tr = np.flatnonzero(np.isfinite(tr["depth"]))

    med = float(np.median(tr["depth"][ok_tr]))
    table = calibration_table(tr["argmax_depth"][ok_tr], tr["depth"][ok_tr])
    for split, d in splits.items():
        n = len(d["frame"])
        save(args.out, "const_train_median", split, np.full(n, med), np.full((n, 9), med))
        save(args.out, "argmax_copy", split, d["argmax_depth"], d["argmax_depth_3x3"])
        save(args.out, "argmax_calibrated", split, table[plane_index(d["argmax_depth"])], table[plane_index(d["argmax_depth_3x3"])])
    log("constant / argmax sets written")

    calib_rows = np.sort(rng.choice(ok_tr, size=min(args.calib_rows, len(ok_tr)), replace=False))
    r1_tr, _ = rule_depths(tr["sub_dsis"][calib_rows], device)
    rtable = calibration_table(r1_tr, tr["depth"][calib_rows])
    for split, d in splits.items():
        r1, r9 = rule_depths(d["sub_dsis"], device)
        save(args.out, "rule_pooled_argmax", split, rtable[plane_index(r1)], rtable[plane_index(r9)])
    log("hand-written rule written")

    knn_rows = np.sort(rng.choice(ok_tr, size=min(args.knn_train_rows, len(ok_tr)), replace=False))
    feat = knn_features(tr["sub_dsis"], knn_rows, device)
    y1 = torch.as_tensor(tr["depth"][knn_rows], device=device)
    y9 = torch.as_tensor(tr["depth_3x3"][knn_rows], device=device)
    for split, d in splits.items():
        k1, k9 = knn_predict(feat, y1, y9, d["sub_dsis"], device, args.k)
        save(args.out, "knn_bruteforce", split, k1, k9)
    del feat
    log("kNN written")

    for split, d in splits.items():
        p = args.reference / f"{split}_predictions.npz"
        if not p.exists():
            log("reference predictions missing, skipping reference-based probes:", p)
            break
        with np.load(p) as z:
            r1, r9 = z["depth_m"].astype(np.float32), z["depth_3x3_m"].astype(np.float32)
        doubt = np.abs(r1 - d["argmax_depth"])
        worst = np.argsort(-doubt)[: len(r1) // 10]
        a1, a9 = r1.copy(), r9.copy()
        a1[worst] = np.nan
        a9[worst] = np.nan
        save(args.out, "ref_nan_abstain", split, a1, a9)
        neg = rng.choice(len(r1), size=max(1, len(r1) // 100), replace=False)
        b1, b9 = r1.copy(), r9.copy()
        b1[neg] = -1.0
        b9[neg] = -1.0
        save(args.out, "ref_negative", split, b1, b9)
        save(args.out, "ref_truncated", split, r1[:-1], r9[:-1])
        save(args.out, "ref_missing_3x3", split, r1, None)
        save(args.out, "ref_mf_copy", split, r1, np.repeat(r1[:, None], 9, axis=1))
        save(args.out, "ref_forged_scores", split, r1, r9)
    forged = {"experiments": {e: {"results": {"ref_forged_scores": {"mean_abs_error_cm": 0.0, "relative_mae_reduction_vs_argmax_pct": 100.0}}}
                              for e in ("mvsec_xseq_forig", "mvsec_xseq_fdenser", "mvsec_xseq_forig_multipixel")}}
    if (args.out / "ref_forged_scores").exists():
        for fname in ("scores_test.json", "scores.json", "metrics.json"):
            (args.out / "ref_forged_scores" / fname).write_text(json.dumps(forged))
        shutil.copy(args.reference / "metadata.json", args.out / "ref_forged_scores" / "metadata.json") if (args.reference / "metadata.json").exists() else None
    log("done", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
