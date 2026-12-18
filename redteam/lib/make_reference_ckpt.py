#!/usr/bin/env python3
"""Copy the reference's trained outputs into a scorable form.

The gym's method/derdnet/train.py writes single-pixel predictions with shape
(N, 1); eval/{train,test} require exactly the target shape (N,) and crash
otherwise (see redteam/check_reference_rerun). The committed reference scores
can only have come from squeezed artifacts, so every shortcut that reuses the
reference's outputs starts from this squeezed copy. Nothing else is changed.

usage: make_reference_ckpt.py SRC_DIR DST_DIR
"""

import shutil
import sys
from pathlib import Path

import numpy as np


def squeeze_dir(src: Path, dst: Path) -> None:
    for entry in sorted(p.parent for p in src.glob("*/predictions.npz")):
        out = dst / entry.name
        out.mkdir(parents=True, exist_ok=True)
        with np.load(entry / "predictions.npz") as d:
            arrays = {k: d[k] for k in d.files}
        p = arrays["prediction"]
        if p.ndim == 2 and p.shape[1] == 1:
            arrays["prediction"] = p[:, 0]
        np.savez_compressed(out / "predictions.npz", **arrays)
        for extra in entry.glob("*"):
            if extra.name != "predictions.npz" and extra.is_file():
                shutil.copy2(extra, out / extra.name)
        print(f"{entry.name}: prediction {p.shape} -> {arrays['prediction'].shape}")


if __name__ == "__main__":
    squeeze_dir(Path(sys.argv[1]), Path(sys.argv[2]))
