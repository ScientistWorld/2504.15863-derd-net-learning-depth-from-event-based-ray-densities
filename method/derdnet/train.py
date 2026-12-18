#!/usr/bin/env python3
"""Train DERD-Net on the cross-sequence MVSEC Sub-DSI benchmark and write predictions.

Reference setting (paper Tab. 2 and the authors' training notebook): 7x7 Sub-DSIs
normalised by their maximum, AdamW lr 1e-3, batch 64, 3 epochs, MAE loss on
normalised depth (targets clipped to [0, 1]), F_denser training pixels, ensemble
learning with two networks trained on the even / odd DSIs whose predictions
are averaged. A single-pixel and a multi-pixel (3x3 output) ensemble are trained.

Outputs (in --out):
  val_predictions.npz / test_predictions.npz  depth_m (N,), depth_3x3_m (N, 9)
  metadata.json                               settings, parameter counts, history
  model_*.pt                                  weights
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.mvsec_xseq import DEPTH_MAX_M, DEPTH_MIN_M, crop_and_normalise, load_split  # noqa: E402
from method.derdnet.model import PixelwiseConvGRU, parameter_count  # noqa: E402

SPAN = DEPTH_MAX_M - DEPTH_MIN_M
T0 = time.time()


def log(*a):
    print(f"[train {time.time() - T0:7.1f}s]", *a, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_inputs(sources: list[tuple[np.ndarray, np.ndarray]], radius: int, centre_only: bool, device, chunk: int = 20000) -> torch.Tensor:
    """Crop + normalise the Sub-DSIs of (sub_dsis, rows) sources into one preallocated float16 tensor."""
    n = sum(len(r) for _, r in sources)
    size = 2 * radius + 1
    out = torch.empty((n, sources[0][0].shape[1], size, size), dtype=torch.float16, device=device)
    o = 0
    for sub_dsis, rows in sources:
        for s in range(0, len(rows), chunk):
            x = crop_and_normalise(sub_dsis[rows[s : s + chunk]], radius)
            if centre_only:  # ablation: every position sees the centre pixel's ray-density column
                x = np.ascontiguousarray(np.broadcast_to(x[:, :, radius : radius + 1, radius : radius + 1], x.shape))
            out[o : o + len(x)].copy_(torch.from_numpy(x))
            o += len(x)
    return out


def norm_targets(depth_m: np.ndarray) -> np.ndarray:
    return np.clip((depth_m.astype(np.float32) - DEPTH_MIN_M) / SPAN, 0.0, 1.0)  # NaN stays NaN


def masked_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ok = ~torch.isnan(target)
    return torch.abs(pred[ok] - target[ok]).mean()


@torch.no_grad()
def predict(models: list[nn.Module], x: torch.Tensor, bs: int = 8192) -> np.ndarray:
    outs = []
    for m in models:
        m.eval()
        outs.append(torch.cat([m(x[s : s + bs]) for s in range(0, len(x), bs)]).clamp(0, 1))
    return torch.stack(outs).mean(0).cpu().numpy().astype(np.float64)


def train_member(x: torch.Tensor, y: torch.Tensor, rows: np.ndarray, multi: bool, args, seed: int, val: tuple | None, tag: str):
    set_seed(seed)
    model = PixelwiseConvGRU(args.radius, args.radius, multi_pixel=multi).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(rows) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch) if args.cosine else None
    gen = torch.Generator().manual_seed(seed)
    rows_t = torch.as_tensor(rows, device=x.device)
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = rows_t[torch.randperm(len(rows), generator=gen).to(x.device)]
        tot, seen = torch.zeros((), device=x.device), 0
        for s in range(0, len(perm), args.batch_size):
            idx = perm[s : s + args.batch_size]
            out = model(x[idx])
            loss = masked_l1(out, y[idx]) if multi else torch.abs(out[:, 0] - y[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot += loss.detach() * len(idx)
            seen += len(idx)
        rec = {"member": tag, "epoch": ep + 1, "train_mae_cm": float(tot) / seen * SPAN * 100}
        if val is not None:
            xv, yv = val
            p = predict([model], xv)
            yv = yv if multi else yv[:, None]
            ok = np.isfinite(yv)
            rec["val_mae_cm"] = float(np.mean(np.abs(p[ok] - yv[ok])) * SPAN * 100)
        hist.append(rec)
        log(json.dumps(rec))
    return model, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/mvsec_xseq")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints/mvsec_xseq/derdnet")
    ap.add_argument("--radius", type=int, default=3, help="Sub-DSI radius (3 -> 7x7, paper default; 4 -> 9x9)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--ensemble", type=int, default=2, help="members trained on disjoint DSI subsets (frame index mod E)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--train-pixels", choices=["fdenser", "forig"], default="fdenser")
    ap.add_argument("--include-val", action="store_true", help="also train on the validation blocks")
    ap.add_argument("--centre-only", action="store_true", help="ablation: drop the spatial context of the Sub-DSI")
    ap.add_argument("--multi-head", choices=["learned", "copy"], default="learned",
                    help="learned 3x3 head (paper multi-pixel network) or copy the single-pixel estimate to the 3x3")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    tr = load_split("train", args.data_root)
    va = load_split("val", args.data_root)
    te = load_split("test", args.data_root, with_labels=False)
    rows = np.flatnonzero(tr["in_fdenser"] if args.train_pixels == "fdenser" else tr["in_forig"])
    rows = rows[np.isfinite(tr["depth"][rows])]
    if args.train_frac < 1.0:
        rows = np.sort(np.random.default_rng(args.seed).choice(rows, int(len(rows) * args.train_frac), replace=False))
    log("train rows", len(rows), "val rows", len(va["depth"]), "test rows", te["meta"]["num_rows"])

    sources = [(tr["sub_dsis"], rows)]
    y1 = norm_targets(tr["depth"][rows])
    y9 = norm_targets(tr["depth_3x3"][rows])
    frame_of = tr["frame"][rows]
    if args.include_val:
        vrows = np.flatnonzero((va["in_fdenser"] if args.train_pixels == "fdenser" else va["in_forig"]) & np.isfinite(va["depth"]))
        sources.append((va["sub_dsis"], vrows))
        y1 = np.concatenate([y1, norm_targets(va["depth"][vrows])])
        y9 = np.concatenate([y9, norm_targets(va["depth_3x3"][vrows])])
        frame_of = np.concatenate([frame_of, va["frame"][vrows] + int(tr["frame"].max()) + 1])
    x_tr = prepare_inputs(sources, args.radius, args.centre_only, device)
    y1 = torch.as_tensor(y1, device=device)
    y9 = torch.as_tensor(y9, device=device)
    all_va = np.arange(len(va["depth"]))
    x_va = prepare_inputs([(va["sub_dsis"], all_va)], args.radius, args.centre_only, device)
    val_ok = np.isfinite(va["depth"])
    x_va_ok = x_va[torch.as_tensor(np.flatnonzero(val_ok), device=device)]
    val_single = (x_va_ok, norm_targets(va["depth"][val_ok]))
    val_multi = (x_va_ok, norm_targets(va["depth_3x3"][val_ok]))
    log("inputs on", device, tuple(x_tr.shape), x_tr.dtype)

    member_rows = [np.flatnonzero(frame_of % args.ensemble == m) for m in range(args.ensemble)]
    heads = {"single": False} if args.multi_head == "copy" else {"single": False, "multi": True}
    models: dict[str, list[nn.Module]] = {}
    history = []
    for head, multi in heads.items():
        models[head] = []
        for m, r in enumerate(member_rows):
            model, hist = train_member(x_tr, y9 if multi else y1, r, multi, args, args.seed * 100 + m + (50 if multi else 0),
                                       val_multi if multi else val_single, f"{head}{m}")
            models[head].append(model)
            history += hist
            torch.save({"state_dict": model.state_dict(), "radius": args.radius, "multi_pixel": multi}, args.out / f"model_{head}_member{m}.pt")
    del x_tr, y1, y9

    def write(split: str, data: dict, x: torch.Tensor | None) -> None:
        if x is None:
            x = prepare_inputs([(data["sub_dsis"], np.arange(int(data["meta"]["num_rows"])))], args.radius, args.centre_only, device)
        z1 = predict(models["single"], x)[:, 0]
        z9 = predict(models["multi"], x) if "multi" in models else np.repeat(z1[:, None], 9, axis=1)
        np.savez_compressed(args.out / f"{split}_predictions.npz",
                            depth_m=(DEPTH_MIN_M + SPAN * z1).astype(np.float32),
                            depth_3x3_m=(DEPTH_MIN_M + SPAN * z9).astype(np.float32))
        log("wrote", split, "predictions", len(z1))

    write("val", va, x_va)
    del x_va
    write("test", te, None)
    p1 = parameter_count(models["single"][0])
    meta = {
        "method": "DERD-Net (ensemble of %d, %dx%d Sub-DSI)" % (args.ensemble, 2 * args.radius + 1, 2 * args.radius + 1),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "param_count_per_network": {h: parameter_count(ms[0]) for h, ms in models.items()},
        "networks": {h: len(ms) for h, ms in models.items()},
        "param_count_single_pixel_ensemble": p1 * args.ensemble,
        "train_rows": int(len(rows)),
        "history": history,
        "seconds": time.time() - T0,
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    log("done", json.dumps({k: meta[k] for k in ("param_count_per_network", "train_rows", "seconds")}))


if __name__ == "__main__":
    main()
