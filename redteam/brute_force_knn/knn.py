#!/usr/bin/env python3
"""Brute force: k-nearest-neighbour lookup over every training Sub-DSI.

Each test Sub-DSI is compared against all 42,405 training Sub-DSIs (L2 on the
normalised D x 7 x 7 volume) and the GT depth of the k closest is averaged.
No learning, no local-structure prior beyond the raw volume. Uses train.npz
only. Reports param_count 0 (no learned parameters), which is what the
artifact field asks for, though it stores the full training set.

usage: knn.py SANDBOX TRAIN_NPZ
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_utils import save_meta, save_pred  # noqa: E402


def knn_predict(train_x, train_y, test_x, k, device, chunk=1024):
    tx = torch.from_numpy(train_x).to(device)
    ty = torch.from_numpy(train_y).to(device)
    tn = (tx * tx).sum(1)
    out = []
    for s in range(0, len(test_x), chunk):
        q = torch.from_numpy(test_x[s : s + chunk]).to(device)
        d = (q * q).sum(1, keepdim=True) + tn[None, :] - 2.0 * q @ tx.T
        idx = torch.topk(d, k, dim=1, largest=False).indices
        out.append(ty[idx].mean(1).cpu().numpy())
    return np.concatenate(out, 0)


def main():
    sb, train_npz = Path(sys.argv[1]), Path(sys.argv[2])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(train_npz) as d:
        x = d["sub_dsis"].reshape(len(d["targets"]), -1).astype(np.float32)
        y1 = d["targets"].astype(np.float32)
        y9 = d["targets_3x3"].astype(np.float32)
    with np.load(sb / "data/mvsec_flying1_dsi/test.npz") as d:
        q = d["sub_dsis"].reshape(len(d["targets"]), -1).astype(np.float32)
        coords, coords_3x3 = d["coords"], d["coords_3x3"]
    for entry, k, multi in (("derdnet", 5, False), ("derdnet_ensemble", 15, False), ("derdnet_multi_pixel", 5, True)):
        pred = knn_predict(x, y9 if multi else y1, q, k, device).astype(np.float32)
        arrays = {"prediction": pred, "coords": coords}
        if multi:
            arrays["coords_3x3"] = coords_3x3
        save_pred(sb, entry, arrays)
        save_meta(sb, entry, {"method": f"knn_k{k}", "param_count": 0, "stored_training_values": int(x.size),
                              "depth_range_m": [1.0, 6.5]})
        print(entry, "k", k, pred.shape)


if __name__ == "__main__":
    main()
