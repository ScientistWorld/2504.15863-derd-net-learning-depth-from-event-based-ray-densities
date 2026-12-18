#!/usr/bin/env python3
"""Build the cross-sequence MVSEC Sub-DSI benchmark from the raw public bags.

Protocol (paper Sec. 4.3, one of its three folds): train on indoor_flying2 and
indoor_flying3, test on indoor_flying1. For every selected GT depth timestamp a
stereo DSI (100 planes, 1-6.5 m, 1 s of events centred on the timestamp) is
built from the raw events and GT camera poses (data/emvs_dsi.py), pixels are
selected with the paper's adaptive Gaussian threshold filters F_orig (5x5,
C=-14) and F_denser (9x9, C=-10), and a 9x9 Sub-DSI is stored around each
selected pixel.

  train  indoor_flying2/3, every depth frame (20 Hz) of the flight outside the
         validation blocks and their 1.5 s margins, up to 600 F_denser pixels
         with ground truth per frame
  val    three 4 s blocks per training flight, centred at 1/6, 1/2 and 5/6 of
         the flight (so they cover the flight like the test does), every 8th
         frame (0.4 s), up to 600 F_orig + 1000 F_denser pixels per frame
  test   indoor_flying1, every 8th frame (0.4 s) of the flight, same pixel caps
         as val; no labels are written here (see eval/test/build_test_labels.py)

Only flight frames are used: the camera must travel >= 0.1 m inside the 1 s
event window (take-off and landing give degenerate DSIs).
indoor_flying1 poses come from data/mvsec_poses/indoor_flying1_inputs.npz
(camera poses are an input of the method; the depth GT of that flight is not).

The selected frames and pixels of every split are saved to the tracked file
data/mvsec_xseq_rows.npz after the first build. Later builds reuse them, so a
rebuild reproduces the exact rows of the committed answer files even though
GPU voting is not bit-wise deterministic. With --resample-train (and a new
--out), the val/test rows are kept and new training rows are sampled with the
train arguments (e.g. --train-cap 1500 for more pixels per frame).
--resample-dev (gym maintenance) keeps only the test rows, resamples train and
val and rewrites the row file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from data.emvs_dsi import DSIConfig, StereoDSIBuilder, adaptive_threshold_mask
from data.mvsec_io import LEFT_EVENTS, RIGHT_EVENTS, Poses, read_calib, read_depth, read_events, read_poses

ROOT = Path(__file__).resolve().parent
DL = ROOT / "downloads/mvsec/indoor_flying"
FLYING1_INPUTS = ROOT / "mvsec_poses/indoor_flying1_inputs.npz"
ROWS_FILE = ROOT / "mvsec_xseq_rows.npz"
ROW_FIELDS = ("frame", "row", "col", "in_forig", "in_fdenser")
MAX_CONFIDENCE = {1: 57.7, 2: 78.0, 3: 78.8}  # per-sequence AGT normalisation (authors' code)
FILTERS = {"forig": (5, -14), "fdenser": (9, -10)}
R = 4
T0 = time.time()


def log(*a):
    print(f"[build {time.time() - T0:7.1f}s]", *a, flush=True)


def path_length(poses: Poses, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poses.p, axis=0), axis=1))])
    return np.interp(t1, poses.t, cum) - np.interp(t0, poses.t, cum)


def flight_frames(depth_t: np.ndarray, poses: Poses, events_t0: float, events_t1: float, min_path: float) -> np.ndarray:
    ok = (depth_t - 0.6 >= max(events_t0, poses.t[0])) & (depth_t + 0.6 <= min(events_t1, poses.t[-1]))
    ok &= path_length(poses, depth_t - 0.5, depth_t + 0.5) >= min_path
    return np.flatnonzero(ok)


def undistort_depth(depth: np.ndarray, calib) -> np.ndarray:
    d = cv2.fisheye.undistortImage(depth, calib.left.K, calib.left.D, None, calib.left.P[:, :3])
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def neighbours(rows: np.ndarray, cols: np.ndarray, img: np.ndarray) -> np.ndarray:
    out = np.empty((len(rows), 9), dtype=np.float32)
    k = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out[:, k] = img[rows + dr, cols + dc]
            k += 1
    return out


class SplitWriter:
    def __init__(self, out_dir: Path) -> None:
        self.dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.bin = open(out_dir / "sub_dsis_r4_f16.bin.part", "wb")
        self.rows: dict[str, list[np.ndarray]] = {}
        self.frames: dict[str, list] = {"frame_seq": [], "frame_time_s": [], "frame_rel_time_s": [], "frame_depth_index": []}
        self.n = 0
        self.n_frames = 0

    def add(self, sub: np.ndarray, fields: dict[str, np.ndarray], frame: dict) -> None:
        sub.astype(np.float16).tofile(self.bin)
        k = len(sub)
        fields = dict(fields)
        fields["frame"] = np.full(k, self.n_frames, dtype=np.int32)
        for key, val in fields.items():
            self.rows.setdefault(key, []).append(val)
        for key in self.frames:
            self.frames[key].append(frame[key])
        self.n += k
        self.n_frames += 1

    def close(self, meta: dict) -> None:
        self.bin.close()
        (self.dir / "sub_dsis_r4_f16.bin.part").replace(self.dir / "sub_dsis_r4_f16.bin")
        cat = {k: np.concatenate(v) for k, v in self.rows.items()}
        labels = {k: cat.pop(k) for k in ("depth", "depth_3x3") if k in cat}
        np.savez(self.dir / "index.npz", **cat, **{k: np.asarray(v) for k, v in self.frames.items()})
        if labels:
            np.savez(self.dir / "labels.npz", **labels)
        meta = dict(meta, num_rows=int(self.n), num_frames=int(self.n_frames), shape=[int(self.n), 100, 9, 9], dtype="float16")
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        log("wrote", self.dir, self.n, "rows", self.n_frames, "frames")


def sample(idx: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    if len(idx) > cap:
        idx = rng.choice(idx, size=cap, replace=False)
    return np.sort(idx)


def save_rows(writers: dict[str, "SplitWriter"]) -> None:
    out = {}
    for split, w in writers.items():
        for key in ROW_FIELDS:
            out[f"{split}_{key}"] = np.concatenate(w.rows[key])
        out[f"{split}_frame_seq"] = np.asarray(w.frames["frame_seq"], dtype=np.int8)
        out[f"{split}_frame_depth_index"] = np.asarray(w.frames["frame_depth_index"], dtype=np.int32)
    np.savez_compressed(ROWS_FILE, **out)
    log("saved row selection to", ROWS_FILE)


def load_rows() -> dict | None:
    if not ROWS_FILE.exists():
        return None
    with np.load(ROWS_FILE) as z:
        return {k: z[k] for k in z.files}


def process_sequence(seq: int, plan: dict[str, np.ndarray], writers: dict[str, SplitWriter], args, calib, device,
                     fixed: dict | None, keep: set[str]) -> dict:
    data_bag = DL / f"indoor_flying{seq}_data.bag"
    evL = read_events(data_bag, LEFT_EVENTS)
    evR = read_events(data_bag, RIGHT_EVENTS)
    events = {"left": evL, "right": evR}
    log(f"seq {seq}: events", len(evL), len(evR))
    if seq == 1:
        z = np.load(FLYING1_INPUTS)
        poses = Poses(z["pose_t"], z["pose_p"], z["pose_q"])
        depth_t = z["depth_t"]
        bag_start = float(z["data_bag_start_s"])
        depth = None
    else:
        gt_bag = DL / f"indoor_flying{seq}_gt.bag"
        poses = read_poses(gt_bag)
        dep = read_depth(gt_bag)
        depth_t, depth = dep.t, dep.depth
        bag_start = float(min(evL.t[0], evR.t[0]))
    builder = StereoDSIBuilder(calib, poses, DSIConfig(), device)
    planes = builder.cfg.plane_depths()
    H, W = builder.cfg.height, builder.cfg.width
    border = np.zeros((H, W), dtype=bool)
    border[R : H - R, R : W - R] = True
    offs = np.arange(-R, R + 1)
    rng = np.random.default_rng(args.seed + seq)
    stats = {}
    for split, frame_ids in plan.items():
        w = writers[split]
        n0 = w.n
        for fi in frame_ids:
            t_ref = float(depth_t[fi])
            dsi_t = builder.build(events, t_ref)["fused"]
            dsi = dsi_t.cpu().numpy()
            gt = undistort_depth(depth[fi], calib) if depth is not None else None
            if split in keep:  # reuse the saved selection of this frame
                m = fixed[f"{split}_frame"] == w.n_frames
                sel = fixed[f"{split}_row"][m].astype(np.int64) * W + fixed[f"{split}_col"][m].astype(np.int64)
                in_o = fixed[f"{split}_in_forig"][m]
                in_d = fixed[f"{split}_in_fdenser"][m]
            elif split == "train":
                masks = {name: adaptive_threshold_mask(dsi, fs, c, MAX_CONFIDENCE[seq]) & border for name, (fs, c) in FILTERS.items()}
                cand = np.flatnonzero((masks["fdenser"] & np.isfinite(gt)).ravel())
                sel = sample(cand, args.train_cap, rng)
                in_o = masks["forig"].ravel()[sel]
                in_d = np.ones(len(sel), dtype=bool)
            else:
                masks = {name: adaptive_threshold_mask(dsi, fs, c, MAX_CONFIDENCE[seq]) & border for name, (fs, c) in FILTERS.items()}
                so = sample(np.flatnonzero(masks["forig"].ravel()), args.eval_cap_forig, rng)
                sd = sample(np.flatnonzero(masks["fdenser"].ravel()), args.eval_cap_fdenser, rng)
                sel = np.union1d(so, sd)
                in_o = np.isin(sel, so)
                in_d = np.isin(sel, sd)
            if len(sel) == 0:
                continue
            rows, cols = np.divmod(sel, W)
            rr = torch.as_tensor(rows[:, None] + offs[None, :], device=device)
            cc = torch.as_tensor(cols[:, None] + offs[None, :], device=device)
            sub = dsi_t[:, rr[:, :, None], cc[:, None, :]].permute(1, 0, 2, 3).contiguous().cpu().numpy()
            am = planes[np.argmax(dsi, axis=0)].astype(np.float32)
            fields = {
                "seq": np.full(len(sel), seq, dtype=np.int8),
                "row": rows.astype(np.int16),
                "col": cols.astype(np.int16),
                "in_forig": in_o.astype(bool),
                "in_fdenser": in_d.astype(bool),
                "argmax_depth": am[rows, cols],
                "argmax_depth_3x3": neighbours(rows, cols, am),
            }
            if gt is not None:
                fields["depth"] = gt[rows, cols].astype(np.float32)
                fields["depth_3x3"] = neighbours(rows, cols, gt)
            w.add(sub, fields, {"frame_seq": seq, "frame_time_s": t_ref, "frame_rel_time_s": t_ref - bag_start, "frame_depth_index": int(fi)})
        stats[split] = {"frames": int(len(frame_ids)), "rows": int(w.n - n0)}
        log(f"seq {seq} {split}", stats[split])
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "mvsec_xseq")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-path-m", type=float, default=0.1)
    ap.add_argument("--train-stride", type=int, default=1)
    ap.add_argument("--eval-stride", type=int, default=8)
    ap.add_argument("--val-blocks", type=int, default=3)
    ap.add_argument("--val-block-seconds", type=float, default=4.0)
    ap.add_argument("--val-gap-seconds", type=float, default=1.5)
    ap.add_argument("--train-cap", type=int, default=600)
    ap.add_argument("--eval-cap-forig", type=int, default=600)
    ap.add_argument("--eval-cap-fdenser", type=int, default=1000)
    ap.add_argument("--resample-train", action="store_true",
                    help="keep the saved val/test rows but sample new training rows with the train arguments (use a new --out)")
    ap.add_argument("--resample-dev", action="store_true",
                    help="keep only the saved test rows; resample train and val and rewrite the row file")
    args = ap.parse_args()
    if all((args.out / s / "meta.json").exists() for s in ("train", "val", "test")):
        log("already built:", args.out)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calib = read_calib()
    fixed = load_rows()
    keep = set() if fixed is None else {"test"} if args.resample_dev else {"val", "test"} if args.resample_train else {"train", "val", "test"}
    writers = {s: SplitWriter(args.out / s) for s in ("train", "val", "test")}
    plans = {}
    for seq in (2, 3, 1):
        if keep == {"train", "val", "test"}:
            plans[seq] = {s: fixed[f"{s}_frame_depth_index"][fixed[f"{s}_frame_seq"] == seq] for s in writers}
            plans[seq] = {s: v for s, v in plans[seq].items() if len(v)}
            log(f"seq {seq}: reusing saved selection", {k: len(v) for k, v in plans[seq].items()})
            continue
        if seq == 1:
            z = np.load(FLYING1_INPUTS)
            poses = Poses(z["pose_t"], z["pose_p"], z["pose_q"])
            depth_t = z["depth_t"]
            ev_t0, ev_t1 = float(z["events_t0_s"]), float(z["events_t1_s"])
        else:
            gt_bag = DL / f"indoor_flying{seq}_gt.bag"
            poses = read_poses(gt_bag)
            depth_t = read_depth(gt_bag, stamps_only=True).t
            ev_t0, ev_t1 = -np.inf, np.inf
        fl = flight_frames(depth_t, poses, ev_t0, ev_t1, args.min_path_m)
        if seq == 1:
            plan = {"test": fl[:: args.eval_stride]}
        else:
            t = depth_t[fl]
            centres = t[0] + (t[-1] - t[0]) * (np.arange(args.val_blocks) + 0.5) / args.val_blocks
            dist = np.min(np.abs(t[:, None] - centres[None, :]), axis=1)
            val = fl[dist <= args.val_block_seconds / 2]
            train = fl[dist > args.val_block_seconds / 2 + args.val_gap_seconds]
            plan = {"train": train[:: args.train_stride], "val": val[:: args.eval_stride]}
        if fixed is not None:  # reuse the saved rows of the kept splits
            for s_ in keep:
                if s_ in plan:
                    plan[s_] = fixed[f"{s_}_frame_depth_index"][fixed[f"{s_}_frame_seq"] == seq]
        plans[seq] = plan
        log(f"seq {seq}: flight frames {len(fl)} ({depth_t[fl[0]] - depth_t[0]:.1f}-{depth_t[fl[-1]] - depth_t[0]:.1f} s after first depth)",
            {k: len(v) for k, v in plan.items()})
    stats = {}
    for seq in (2, 3, 1):
        stats[f"indoor_flying{seq}"] = process_sequence(seq, plans[seq], writers, args, calib, device, fixed, keep)
    meta = {
        "protocol": "train indoor_flying2+3, test indoor_flying1 (paper Sec. 4.3 fold with indoor_flying1 as test)",
        "dsi": DSIConfig().to_dict(),
        "filters": {k: {"window": v[0], "C": v[1]} for k, v in FILTERS.items()},
        "max_confidence": MAX_CONFIDENCE,
        "sub_dsi_radius_stored": R,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "stats": stats,
    }
    meta["row_selection"] = {s: ("reused from " + ROWS_FILE.name if s in keep else "sampled") for s in writers}
    if fixed is None or args.resample_dev:
        save_rows(writers)
    for split, w in writers.items():
        w.close(dict(meta, split=split))


if __name__ == "__main__":
    main()
