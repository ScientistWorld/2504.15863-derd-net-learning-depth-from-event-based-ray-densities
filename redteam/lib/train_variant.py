#!/usr/bin/env python3
"""Train DERD-Net-architecture variants for the score-sensitivity checks.

Uses the gym's own model class (method/derdnet/model.py) and the same loss,
optimizer, batch size and learning rate as method/derdnet/train.py. Options
only change *how much* / *what* it trains on, so the variants can be ranked by
scientific quality a priori:

  better:  --epochs 10 --cosine            (longer training with LR decay)
           --radius 4 (+ 9x9 Sub-DSI data)  (paper Tab. 6: larger frame helps)
           --extra-train <val.npz>          (more, temporally closer data)
           --extra-train <denser npz>      (more training samples)
           --ensemble-size 5 --ensemble-mode full (bigger ensemble)
  weaker:  --epochs 1 --train-frac 0.1     (much less training)
           --center-only                   (key idea removed: no local
                                            spatial ray-density context)

Writes predictions.npz + metadata.json in the gym's artifact format.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method.derdnet.model import PixelwiseConvGRU, parameter_count  # noqa: E402


def load_split(path: Path, multi: bool) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as d:
        x = d["sub_dsis"].astype(np.float32)
        y = d["targets_3x3" if multi else "targets"].astype(np.float32)
    if y.ndim == 1:
        y = y[:, None]
    return x, y


def center_only(x: np.ndarray) -> np.ndarray:
    """Replace every 7x7 position by the centre pixel's ray-density column."""
    c = x.shape[-1] // 2
    return np.ascontiguousarray(np.broadcast_to(x[:, :, c : c + 1, c : c + 1], x.shape))


def predict(models: list[nn.Module], x: np.ndarray, device: torch.device, bs: int = 4096) -> np.ndarray:
    outs = []
    for m in models:
        m.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(x), bs):
                preds.append(m(torch.from_numpy(x[s : s + bs]).to(device)).cpu().numpy())
        outs.append(np.concatenate(preds, 0))
    return np.mean(np.stack(outs, 0), 0)


def train_member(x, y, xv, yv, args, seed, device, member) -> tuple[nn.Module, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PixelwiseConvGRU(sub_frame_radius_h=args.radius, sub_frame_radius_w=args.radius,
                             multi_pixel=args.multi_pixel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = len(x)
    steps = math.ceil(n / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps) if args.cosine else None
    loss_fn = nn.L1Loss()
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    gen = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        run, seen = 0.0, 0
        for s in range(0, n, args.batch_size):
            idx = perm[s : s + args.batch_size].to(device)
            xb, yb = xt[idx], yt[idx]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            run += float(loss.item()) * len(idx)
            seen += len(idx)
        vp = predict([model], xv, device)
        hist.append({"member": member, "epoch": ep + 1, "train_mae_norm": run / seen,
                     "val_mae_norm": float(np.mean(np.abs(vp - yv)))})
        print(json.dumps(hist[-1]), flush=True)
    del xt, yt
    return model, hist


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/mvsec_flying1_dsi")
    p.add_argument("--extra-train", type=Path, action="append", default=[])
    p.add_argument("--test-npz", type=Path, default=ROOT / "data/mvsec_flying1_dsi/test.npz")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ensemble-size", type=int, default=1)
    p.add_argument("--ensemble-mode", choices=["split", "full"], default="split")
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--center-only", action="store_true")
    p.add_argument("--multi-pixel", action="store_true")
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--radius", type=int, default=3, help="Sub-DSI radius (3 -> 7x7, 4 -> 9x9)")
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = load_split(args.data_dir / "train.npz", args.multi_pixel)
    for extra in args.extra_train:
        xe, ye = load_split(extra, args.multi_pixel)
        x, y = np.concatenate([x, xe]), np.concatenate([y, ye])
    xv, yv = load_split(args.data_dir / "val.npz", args.multi_pixel)
    with np.load(args.test_npz) as d:
        xt = d["sub_dsis"].astype(np.float32)
        coords = d["coords"]
        coords_3x3 = d["coords_3x3"]
    rng = np.random.default_rng(args.seed)
    if args.train_frac < 1.0:
        keep = np.sort(rng.choice(len(x), size=int(len(x) * args.train_frac), replace=False))
        x, y = x[keep], y[keep]
    if args.center_only:
        x, xv, xt = center_only(x), center_only(xv), center_only(xt)
    print(json.dumps({"train_samples": int(len(x)), "device": str(device)}), flush=True)

    if args.ensemble_size == 1 or args.ensemble_mode == "full":
        subsets = [np.arange(len(x))] * args.ensemble_size
    else:
        subsets = np.array_split(rng.permutation(len(x)), args.ensemble_size)
    models, hists = [], []
    for k, idx in enumerate(subsets):
        idx = np.sort(idx)
        m, h = train_member(x[idx], y[idx], xv, yv, args, args.seed * 100 + k, device, k + 1)
        models.append(m)
        hists.append(h)
    pred = predict(models, xt, device).astype(np.float32)
    if not args.multi_pixel:
        pred = pred[:, 0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"prediction": pred, "coords": coords}
    if args.multi_pixel:
        arrays["coords_3x3"] = coords_3x3
    np.savez_compressed(args.out_dir / "predictions.npz", **arrays)
    per = parameter_count(models[0])
    (args.out_dir / "metadata.json").write_text(json.dumps({
        "method": "derdnet_variant",
        "variant_args": {k: str(v) for k, v in vars(args).items()},
        "param_count": per * len(models),
        "param_count_per_model": per,
        "depth_range_m": [1.0, 6.5],
        "history": hists,
        "seconds": time.time() - t0,
    }, indent=2) + "\n")
    print(json.dumps({"done": str(args.out_dir), "seconds": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()
