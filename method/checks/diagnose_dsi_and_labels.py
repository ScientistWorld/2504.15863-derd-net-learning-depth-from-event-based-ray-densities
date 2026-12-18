#!/usr/bin/env python3
"""Diagnostics for the MVSEC DSI pipeline (run as a GPU job).

1. Rebuild stereo DSIs from the raw MVSEC indoor_flying1 events + GT poses and
   search the conventions (reference time origin, pose direction, event window,
   plane spacing/order, reference intrinsics) that best reproduce the DSIs the
   DERD-Net authors released for 10.5 s - 20.7 s.
2. Report how the released DSI file times map to the GT depth stamps used by
   the previous gym (data/mvsec_dsi_dataset.py used the first depth stamp).
3. Run the authors' released DERD-Net weights (trained on indoor_flying 2+3)
   on (a) the previous gym's test Sub-DSIs and labels, (b) Sub-DSIs from the
   released DSIs and (c) from regenerated DSIs, to check labels and generator.
4. Summarise the indoor_flying 2/3 bags (durations, motion) for the
   cross-sequence benchmark.

Historical audit script of the gym builder (job 775a007d-3de): stage 5a reads
the retired previous-gym files (data/mvsec_flying1_dsi), and stages 4-5 read the
hidden indoor_flying1 ground truth. Its findings are summarised in
data/dsi_generator_validation.json; it is not part of any pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.emvs_dsi import DSIConfig, StereoDSIBuilder, adaptive_threshold_mask  # noqa: E402
from data.mvsec_io import (  # noqa: E402
    LEFT_EVENTS,
    RIGHT_EVENTS,
    read_calib,
    read_depth,
    read_events,
    read_poses,
    topic_summary,
)

DL = ROOT / "data/downloads/mvsec/indoor_flying"
REL = ROOT / "data/downloads/mvsec_flying1_dsis"
T0 = time.time()
REPORT: dict = {}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save(out: Path):
    out.write_text(json.dumps(REPORT, indent=2, default=float) + "\n")


def released(t_rel: float) -> np.ndarray:
    return np.load(REL / f"{t_rel:.6f}dsi_fused.npy").astype(np.float32)


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


class UpstreamNet(nn.Module):
    """Authors' PixelwiseConvGRU (linear output; clipped to [0,1] at test)."""

    def __init__(self, r: int = 3, multi: bool = False):
        super().__init__()
        s = 2 * r + 1
        gin = 4 * (s - 2) * (s - 2)
        self.multi = multi
        self.conv3d = nn.Sequential(nn.Conv3d(1, 4, (3, 3, 3), padding=(1, 0, 0), stride=(2, 1, 1)), nn.ReLU(), nn.Dropout(0))
        self.gru = nn.GRU(gin, gin, num_layers=1, batch_first=True)
        self.dense_output = nn.Sequential(nn.Linear(gin, gin), nn.ReLU(), nn.Dropout(0), nn.Linear(gin, 9 if multi else 1))

    def forward(self, x):
        f = self.conv3d(x.unsqueeze(1)).transpose(1, 2).flatten(start_dim=2)
        h, _ = self.gru(f)
        return self.dense_output(h[:, -1, :])


def load_upstream(name: str, multi: bool, device) -> list[nn.Module]:
    nets = []
    for half in ("even", "odd"):
        path = ROOT / f"method/upstream/models/mvsec/indoor_flying1/indoor_flying1_{name}_{half}_model.pth"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = UpstreamNet(multi=multi)
        net.load_state_dict(ck["model_state_dict"])
        nets.append(net.to(device).eval())
    return nets


@torch.no_grad()
def predict(nets, x: np.ndarray, device, bs: int = 4096) -> np.ndarray:
    outs = []
    for s in range(0, len(x), bs):
        xb = torch.as_tensor(x[s : s + bs], dtype=torch.float32, device=device)
        outs.append(torch.stack([n(xb) for n in nets]).mean(0).clamp(0, 1).cpu().numpy())
    return np.concatenate(outs)


def undistort_depth(depth: np.ndarray, calib) -> np.ndarray:
    d = cv2.fisheye.undistortImage(depth, calib.left.K, calib.left.D, None, calib.left.P[:, :3])
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def errs_cm(pred_norm: np.ndarray, target_m: np.ndarray) -> dict:
    pred_m = 1.0 + 5.5 * pred_norm
    ok = np.isfinite(target_m)
    e = np.abs(pred_m[ok] - target_m[ok])
    return {"n": int(ok.sum()), "mae_cm": float(e.mean() * 100), "median_cm": float(np.median(e) * 100)}


def subdsis_at(dsi: np.ndarray, mask: np.ndarray, r: int = 3):
    sel = np.argwhere(mask)
    H, W = mask.shape
    sel = sel[(sel[:, 0] >= r) & (sel[:, 0] < H - r) & (sel[:, 1] >= r) & (sel[:, 1] < W - r)]
    flipped = dsi[::-1]
    out = np.empty((len(sel), dsi.shape[0], 2 * r + 1, 2 * r + 1), np.float32)
    for i, (y, x) in enumerate(sel):
        s = flipped[:, y - r : y + r + 1, x - r : x + r + 1]
        m = float(s.max())
        out[i] = s / m if m > 0 else s
    return sel, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tmp/diag/report.json")
    ap.add_argument("--skip-other-seqs", action="store_true")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calib = read_calib()

    # ---------------- read flying1 ----------------
    data_bag, gt_bag = DL / "indoor_flying1_data.bag", ROOT / "eval/test/downloads/indoor_flying1_gt.bag"
    REPORT["flying1_topics"] = {"data": topic_summary(data_bag), "gt": topic_summary(gt_bag)}
    log("topics", json.dumps(REPORT["flying1_topics"])[:2000])
    evL = read_events(data_bag, LEFT_EVENTS)
    evR = read_events(data_bag, RIGHT_EVENTS)
    log("events", len(evL), len(evR), evL.t[0], evL.t[-1])
    poses = read_poses(gt_bag)
    dep = read_depth(gt_bag)
    log("poses", len(poses.t), poses.t[0], poses.t[-1], "depth", len(dep.t), dep.t[0], dep.t[-1])
    REPORT["flying1_streams"] = {
        "left_events": [len(evL), evL.t[0], evL.t[-1]],
        "right_events": [len(evR), evR.t[0], evR.t[-1]],
        "poses": [len(poses.t), poses.t[0], poses.t[-1], float(np.median(np.diff(poses.t)))],
        "depth": [len(dep.t), dep.t[0], dep.t[-1], float(np.median(np.diff(dep.t)))],
    }
    origins = {
        "first_depth": float(dep.t[0]),
        "first_pose": float(poses.t[0]),
        "first_left_event": float(evL.t[0]),
        "first_right_event": float(evR.t[0]),
        "data_bag_start": float(REPORT["flying1_topics"]["data"]["_bag"]["start_s"]),
        "gt_bag_start": float(REPORT["flying1_topics"]["gt"]["_bag"]["start_s"]),
    }
    REPORT["origins"] = origins
    save(args.out)
    events = {"left": evL, "right": evR}

    # ---------------- stage 1: coarse time / pose-direction search on confidence maps ----------------
    t_rel0 = 15.0
    rel = torch.as_tensor(released(t_rel0), device=device)
    conf_rel = rel.max(0).values
    lo = min(origins.values()) + t_rel0 - 3.0
    hi = max(origins.values()) + t_rel0 + 3.0
    grid = np.arange(lo, hi + 1e-9, 0.1)
    stage1 = []
    for c2w in (True, False):
        b = StereoDSIBuilder(calib, poses, DSIConfig(pose_cam_to_world=c2w), device)
        for t_ref in grid:
            if not b.interp.covers(t_ref - 0.6, t_ref + 0.6):
                continue
            out = b.build(events, float(t_ref))
            stage1.append({"c2w": c2w, "t_ref": float(t_ref), "corr_conf": corr(out["fused"].max(0).values, conf_rel)})
    stage1.sort(key=lambda r: -r["corr_conf"])
    REPORT["stage1_top"] = stage1[:10]
    REPORT["stage1_n"] = len(stage1)
    log("stage1 top", stage1[:5])
    save(args.out)
    best = stage1[0]

    # ---------------- stage 2: fine time + window ----------------
    stage2 = []
    for window in ("centered", "trailing", "leading"):
        b = StereoDSIBuilder(calib, poses, DSIConfig(pose_cam_to_world=best["c2w"], window=window), device)
        for dt in np.arange(-0.15, 0.1501, 0.01):
            t_ref = best["t_ref"] + float(dt)
            out = b.build(events, t_ref)
            stage2.append({"window": window, "t_ref": t_ref, "corr_conf": corr(out["fused"].max(0).values, conf_rel), "corr_vol": corr(out["fused"], rel)})
    stage2.sort(key=lambda r: -r["corr_conf"])
    REPORT["stage2_top"] = stage2[:10]
    log("stage2 top", stage2[:5])
    save(args.out)
    b2 = stage2[0]

    # ---------------- stage 3: volume conventions ----------------
    stage3 = []
    for spacing in ("inverse", "linear"):
        for near_first in (True, False):
            for rect in (False, True):
                for intr in ("P", "K"):
                    for rinv in (True, False):
                        cfg = DSIConfig(pose_cam_to_world=best["c2w"], window=b2["window"], spacing=spacing, near_first=near_first,
                                        rectified_reference=rect, reference_intrinsics=intr, right_extrinsic_inverse=rinv)
                        out = StereoDSIBuilder(calib, poses, cfg, device).build(events, b2["t_ref"])
                        f = out["fused"]
                        stage3.append({"cfg": cfg.to_dict(), "corr_vol": corr(f, rel), "corr_conf": corr(f.max(0).values, conf_rel),
                                       "scale_sum": float(f.sum() / rel.sum()), "scale_max": float(f.max() / rel.max())})
    stage3.sort(key=lambda r: -r["corr_vol"])
    REPORT["stage3_top"] = stage3[:8]
    REPORT["stage3_all"] = [{k: (v if k != "cfg" else {kk: vv for kk, vv in v.items() if kk in ("spacing", "near_first", "rectified_reference", "reference_intrinsics", "right_extrinsic_inverse")}) for k, v in r.items()} for r in stage3]
    log("stage3 top", json.dumps(stage3[:3]))
    save(args.out)
    best_cfg = DSIConfig(**stage3[0]["cfg"])
    origin = b2["t_ref"] - t_rel0
    REPORT["best"] = {"cfg": best_cfg.to_dict(), "origin_abs": origin,
                      "origin_minus_first_depth_s": origin - origins["first_depth"],
                      "origin_minus_first_left_event_s": origin - origins["first_left_event"],
                      "origin_minus_data_bag_start_s": origin - origins["data_bag_start"]}
    log("best", REPORT["best"])
    save(args.out)

    # ---------------- stage 4: validate on several released DSIs ----------------
    builder = StereoDSIBuilder(calib, poses, best_cfg, device)
    val = []
    for t_rel in (10.5, 11.5, 12.5, 13.5, 14.5, 16.0, 17.0, 18.5, 19.5, 20.5):
        r = torch.as_tensor(released(t_rel), device=device)
        f = builder.build(events, origin + t_rel)["fused"]
        mask = adaptive_threshold_mask(r.cpu().numpy(), 5, -14, 57.7)
        am_r = r.argmax(0).cpu().numpy()
        am_f = f.argmax(0).cpu().numpy()
        agree = np.abs(am_r - am_f)[mask]
        mask_f = adaptive_threshold_mask(f.cpu().numpy(), 5, -14, 57.7)
        val.append({"t_rel": t_rel, "corr_vol": corr(f, r), "corr_conf": corr(f.max(0).values, r.max(0).values),
                    "scale_sum": float(f.sum() / r.sum()), "max_rel": float(r.max()), "max_gen": float(f.max()),
                    "argmax_within1_at_sel": float(np.mean(agree <= 1)), "argmax_within3_at_sel": float(np.mean(agree <= 3)),
                    "n_sel_rel": int(mask.sum()), "n_sel_gen": int(mask_f.sum()), "sel_iou": float((mask & mask_f).sum() / max((mask | mask_f).sum(), 1))})
        log("val", val[-1])
    REPORT["stage4_validation"] = val
    save(args.out)

    # ---------------- stage 5: labels and the authors' weights ----------------
    depth_u = np.stack([undistort_depth(d, calib) for d in dep.depth])
    log("undistorted depth", depth_u.shape)

    def depth_at(t_abs: float) -> tuple[np.ndarray, float]:
        i = int(np.argmin(np.abs(dep.t - t_abs)))
        return depth_u[i], float(dep.t[i] - t_abs)

    stage5: dict = {}
    nets1 = load_upstream("stereo", False, device)
    # (a) previous gym test set with its labels
    gym = ROOT / "data/mvsec_flying1_dsi"
    if (gym / "test.npz").exists():
        meta = json.loads((gym / "metadata.json").read_text())
        with np.load(gym / "test.npz") as d:
            X = d["sub_dsis"]
            y_gym = d["targets"].astype(np.float64)
            coords = d["coords"].astype(np.int64)
        pred = predict(nets1, X, device)[:, 0]
        frames = [m for m in meta["dsis"] if m["split"] == "test"]
        t_rows = np.concatenate([np.full(m["samples"], m["time_s"]) for m in frames])
        y_first_depth = np.array([depth_at(origins["first_depth"] + t)[0][r, c] for t, (r, c) in zip(t_rows, coords)])
        y_origin = np.array([depth_at(origin + t)[0][r, c] for t, (r, c) in zip(t_rows, coords)])
        stage5["gym_test_authors_weights_vs_gym_labels"] = errs_cm(pred, 1.0 + 5.5 * y_gym)
        stage5["gym_test_authors_weights_vs_firstdepth_unclipped"] = errs_cm(pred, y_first_depth)
        stage5["gym_test_authors_weights_vs_search_origin_unclipped"] = errs_cm(pred, y_origin)
        for shift_frames in (-10, -4, -2, -1, 1, 2, 4, 10):
            y_s = np.array([depth_at(origins["first_depth"] + t + 0.05 * shift_frames)[0][r, c] for t, (r, c) in zip(t_rows, coords)])
            stage5[f"gym_test_authors_weights_vs_firstdepth_shift{shift_frames:+d}frames"] = errs_cm(pred, y_s)
        log("stage5a", stage5)
    save(args.out)

    # (b,c) released vs regenerated DSIs on the gym test window, same pixels (selected on the released DSI)
    planes = best_cfg.plane_depths()
    rows = {"released": {"pred": [], "argmax": []}, "regenerated": {"pred": [], "argmax": []}, "y": []}
    for t_rel in np.round(np.arange(18.5, 20.71, 0.1), 2):
        r = released(float(t_rel))
        f = builder.build(events, origin + float(t_rel))["fused"].cpu().numpy()
        gt, dt = depth_at(origin + float(t_rel))
        mask = adaptive_threshold_mask(r, 5, -14, 57.7) & np.isfinite(gt)
        for name, vol in (("released", r), ("regenerated", f)):
            sel, X = subdsis_at(vol, mask)
            rows[name]["pred"].append(predict(nets1, X, device)[:, 0])
            am_idx = vol.argmax(0)[sel[:, 0], sel[:, 1]]
            rows[name]["argmax"].append(planes[am_idx])
        rows["y"].append(gt[sel[:, 0], sel[:, 1]])
    y = np.concatenate(rows["y"])
    for name in ("released", "regenerated"):
        p = np.concatenate(rows[name]["pred"])
        a = np.concatenate(rows[name]["argmax"])
        stage5[f"{name}_dsis_authors_weights"] = errs_cm(p, y)
        stage5[f"{name}_dsis_argmax_planes"] = errs_cm((a - 1.0) / 5.5, y)
    REPORT["stage5"] = stage5
    log("stage5", stage5)
    save(args.out)

    # ---------------- stage 6: other sequences ----------------
    if not args.skip_other_seqs:
        other = {}
        for s in (2, 3):
            db, gb = DL / f"indoor_flying{s}_data.bag", DL / f"indoor_flying{s}_gt.bag"
            info = {"data": topic_summary(db), "gt": topic_summary(gb)}
            ps = read_poses(gb)
            dt_ = read_depth(gb, stamps_only=True).t
            speed = np.linalg.norm(np.diff(ps.p, axis=0), axis=1) / np.maximum(np.diff(ps.t), 1e-6)
            info["poses"] = [len(ps.t), float(ps.t[0]), float(ps.t[-1])]
            info["depth"] = [len(dt_), float(dt_[0]), float(dt_[-1])]
            sec = np.floor(ps.t[1:] - ps.t[0]).astype(int)
            info["speed_per_second_m_s"] = [float(np.median(speed[sec == k])) for k in range(int(sec.max()) + 1) if np.any(sec == k)]
            if s == 2:
                t_read = time.time()
                ev2 = read_events(db, LEFT_EVENTS)
                info["left_events"] = [len(ev2), float(ev2.t[0]), float(ev2.t[-1]), time.time() - t_read]
                del ev2
            other[f"indoor_flying{s}"] = info
            log("seq", s, json.dumps(info)[:1500])
        sp1 = np.linalg.norm(np.diff(poses.p, axis=0), axis=1) / np.maximum(np.diff(poses.t), 1e-6)
        sec1 = np.floor(poses.t[1:] - poses.t[0]).astype(int)
        other["indoor_flying1_speed_per_second_m_s"] = [float(np.median(sp1[sec1 == k])) for k in range(int(sec1.max()) + 1) if np.any(sec1 == k)]
        REPORT["other_sequences"] = other
        save(args.out)
    log("done")


if __name__ == "__main__":
    main()
