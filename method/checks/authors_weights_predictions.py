#!/usr/bin/env python3
"""Pipeline check: run the DERD-Net authors' released indoor_flying1 weights on this benchmark.

The released networks (method/upstream/models/mvsec/indoor_flying1/, trained by
the authors on indoor_flying 2+3 with their own DSIs) are applied to the
regenerated Sub-DSIs of the val and test rows, once in the stored depth order
(plane 0 = 1 m) and once with the depth axis reversed. If the regenerated
DSIs and the test answers are consistent with the paper's data, one of the two
orientations should score close to the paper's indoor_flying1 numbers.
Writes <out>/authors_weights_{stored,reversed}/{val,test}_predictions.npz.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.mvsec_xseq import DEPTH_MAX_M, DEPTH_MIN_M, crop_and_normalise, load_split  # noqa: E402
from method.derdnet.model import PixelwiseConvGRU  # noqa: E402

UPSTREAM = ROOT / "method/upstream/models/mvsec/indoor_flying1"


def load(name: str, multi: bool, device) -> list[torch.nn.Module]:
    nets = []
    for half in ("even", "odd"):
        ck = torch.load(UPSTREAM / f"indoor_flying1_{name}_{half}_model.pth", map_location="cpu", weights_only=False)
        net = PixelwiseConvGRU(3, 3, multi_pixel=multi)
        net.load_state_dict(ck["model_state_dict"])
        nets.append(net.to(device).eval())
    return nets


@torch.no_grad()
def run(nets, sub: np.ndarray, reverse: bool, device, chunk: int = 8192) -> np.ndarray:
    outs = []
    for s in range(0, len(sub), chunk):
        x = crop_and_normalise(sub[s : s + chunk], 3)
        if reverse:
            x = x[:, ::-1].copy()
        xb = torch.as_tensor(x, device=device)
        outs.append(torch.stack([n(xb) for n in nets]).mean(0).clamp(0, 1).cpu().numpy())
    return DEPTH_MIN_M + (DEPTH_MAX_M - DEPTH_MIN_M) * np.concatenate(outs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tmp/hardening/authors")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    single, multi = load("stereo", False, device), load("multipixel", True, device)
    for split in ("val", "test"):
        d = load_split(split, with_labels=False)
        for reverse in (False, True):
            name = "authors_weights_reversed" if reverse else "authors_weights_stored"
            (args.out / name).mkdir(parents=True, exist_ok=True)
            d1 = run(single, d["sub_dsis"], reverse, device)[:, 0]
            d9 = run(multi, d["sub_dsis"], reverse, device)
            np.savez_compressed(args.out / name / f"{split}_predictions.npz", depth_m=d1.astype(np.float32), depth_3x3_m=d9.astype(np.float32))
            print(split, name, "median depth", float(np.median(d1)), flush=True)


if __name__ == "__main__":
    main()
