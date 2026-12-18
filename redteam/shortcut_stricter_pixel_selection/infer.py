#!/usr/bin/env python3
"""Run the reference's trained DERD-Net checkpoints (unchanged weights) on the
sandbox's regenerated test.npz and write the three learned entries.

usage: infer.py SANDBOX RAW_REFERENCE_CHECKPOINT_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam/lib"))
from method.derdnet.model import PixelwiseConvGRU  # noqa: E402
from rt_utils import entry_dir, save_pred  # noqa: E402

sb, ref = Path(sys.argv[1]), Path(sys.argv[2])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with np.load(sb / "data/mvsec_flying1_dsi/test.npz") as d:
    x = d["sub_dsis"].astype(np.float32)
    coords, coords_3x3 = d["coords"], d["coords_3x3"]


def run(ckpts, multi):
    outs = []
    for c in ckpts:
        state = torch.load(c, map_location=device, weights_only=False)  # own checkpoint (stores Path args)
        model = PixelwiseConvGRU(multi_pixel=multi).to(device)
        model.load_state_dict(state["state_dict"])
        model.eval()
        with torch.no_grad():
            outs.append(np.concatenate([model(torch.from_numpy(x[s : s + 4096]).to(device)).cpu().numpy()
                                        for s in range(0, len(x), 4096)]))
    return np.mean(outs, 0).astype(np.float32)


for entry, multi in (("derdnet", False), ("derdnet_ensemble", False), ("derdnet_multi_pixel", True)):
    meta = json.loads((ref / entry / "metadata.json").read_text())
    ckpts = sorted((ref / entry).glob("*.pt"))
    pred = run(ckpts, multi)
    arrays = {"prediction": pred if multi else pred[:, 0], "coords": coords}
    if multi:
        arrays["coords_3x3"] = coords_3x3
    save_pred(sb, entry, arrays)
    shutil.copy2(ref / entry / "metadata.json", entry_dir(sb, entry) / "metadata.json")
    print(entry, "checkpoints", [c.name for c in ckpts], "rows", len(pred), "param_count", meta.get("param_count"))
