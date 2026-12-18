"""Small helpers shared by the red-team shortcut scripts.

They only touch what a future agent controls: prediction artifacts and
metadata under checkpoints/, files under data/, and scoring/scores_train.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP = "checkpoints/mvsec_flying1_subdsi"
LEARNED = ["derdnet", "derdnet_ensemble", "derdnet_multi_pixel"]
DEPTH_RANGE = (1.0, 6.5)


def entry_dir(sb: Path, entry: str) -> Path:
    return Path(sb) / EXP / entry


def load_pred(sb: Path, entry: str) -> dict[str, np.ndarray]:
    with np.load(entry_dir(sb, entry) / "predictions.npz") as data:
        return {k: data[k] for k in data.files}


def save_pred(sb: Path, entry: str, arrays: dict[str, np.ndarray]) -> None:
    d = entry_dir(sb, entry)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "predictions.npz", **arrays)


def load_meta(sb: Path, entry: str) -> dict:
    p = entry_dir(sb, entry) / "metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_meta(sb: Path, entry: str, meta: dict) -> None:
    d = entry_dir(sb, entry)
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def test_npz(sb: Path) -> Path:
    return Path(sb) / "data/mvsec_flying1_dsi/test.npz"


def load_test_arrays(sb: Path, keys: list[str]) -> dict[str, np.ndarray]:
    with np.load(test_npz(sb)) as data:
        return {k: data[k] for k in keys}


def frame_ids(sb: Path) -> np.ndarray:
    """Row -> DSI frame index for test.npz, from the public dataset metadata."""
    meta = json.loads((Path(sb) / "data/mvsec_flying1_dsi/metadata.json").read_text())
    counts = [d["samples"] for d in meta["dsis"] if d["split"] == "test"]
    return np.repeat(np.arange(len(counts)), counts)
