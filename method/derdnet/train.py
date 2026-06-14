#!/usr/bin/env python3
"""Train DERD-Net on Sub-DSI samples and write reusable prediction artifacts."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from method.derdnet.model import PixelwiseConvGRU, parameter_count


class SubDSIDataset(Dataset):
    def __init__(self, path: Path, *, multi_pixel: bool = False) -> None:
        data = np.load(path)
        self.sub_dsis = data["sub_dsis"].astype(np.float32)
        if multi_pixel:
            if "targets_3x3" in data:
                self.targets = data["targets_3x3"].astype(np.float32)
            else:
                self.targets = np.repeat(data["targets"].astype(np.float32)[:, None], 9, axis=1)
        else:
            self.targets = data["targets"].astype(np.float32)[:, None]

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.sub_dsis[idx]), torch.from_numpy(self.targets[idx])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_data = SubDSIDataset(args.data_dir / "train.npz", multi_pixel=args.multi_pixel)
    val_npz = np.load(args.data_dir / "val.npz")
    test_npz = np.load(args.data_dir / "test.npz")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    models: list[nn.Module] = []
    histories: list[list[dict[str, float]]] = []
    checkpoints: list[str] = []

    for member, subset in enumerate(ensemble_subsets(train_data, args.ensemble_size, args.seed), start=1):
        set_seed(args.seed + member - 1)
        model = PixelwiseConvGRU(multi_pixel=args.multi_pixel).to(device)
        history = train_model(model, subset, val_npz, device, args, member)
        checkpoint = args.output_dir / f"derdnet_single_pixel_member{member}.pt"
        torch.save({"state_dict": model.state_dict(), "args": vars(args), "param_count": parameter_count(model)}, checkpoint)
        models.append(model)
        histories.append(history)
        checkpoints.append(str(checkpoint))

    predictions = predict_ensemble(models, test_npz["sub_dsis"], device, args.batch_size)
    target_key = "targets_3x3" if args.multi_pixel and "targets_3x3" in test_npz else "targets"
    targets = test_npz[target_key].astype(np.float32)
    per_model_params = parameter_count(models[0])
    artifact = {
        "prediction": predictions.astype(np.float32),
        "target": targets,
        "argmax_depth": test_npz["argmax_depth"].astype(np.float32),
        "valid": np.ones_like(targets, dtype=bool),
    }
    if "coords" in test_npz:
        artifact["coords"] = test_npz["coords"].astype(np.int16)
    if args.multi_pixel and "coords_3x3" in test_npz:
        artifact["coords_3x3"] = test_npz["coords_3x3"].astype(np.int16)
    np.savez_compressed(args.output_dir / "predictions.npz", **artifact)
    dataset_metadata_path = args.data_dir / "metadata.json"
    dataset_metadata = json.loads(dataset_metadata_path.read_text()) if dataset_metadata_path.exists() else {}
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "method": method_name(args.multi_pixel, args.ensemble_size),
                "checkpoints": checkpoints,
                "ensemble_size": args.ensemble_size,
                "param_count": per_model_params * args.ensemble_size,
                "param_count_per_model": per_model_params,
                "depth_range_m": dataset_metadata.get("depth_range_m"),
                "history": histories,
            },
            indent=2,
        )
        + "\n"
    )


def ensemble_subsets(dataset: Dataset, ensemble_size: int, seed: int) -> list[Dataset]:
    if ensemble_size < 1:
        raise ValueError("--ensemble-size must be at least 1")
    if ensemble_size == 1:
        return [dataset]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))
    return [Subset(dataset, chunk.tolist()) for chunk in np.array_split(indices, ensemble_size)]


def train_model(
    model: nn.Module,
    train_data: Dataset,
    val_npz: np.lib.npyio.NpzFile,
    device: torch.device,
    args: argparse.Namespace,
    member: int,
) -> list[dict[str, float]]:
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()
    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        seen = 0
        for sub_dsis, targets in loader:
            sub_dsis = sub_dsis.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(sub_dsis), targets)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * sub_dsis.shape[0]
            seen += sub_dsis.shape[0]
        val_prediction = predict_array(model, val_npz["sub_dsis"], device, args.batch_size)
        if args.multi_pixel and "targets_3x3" in val_npz:
            val_targets = val_npz["targets_3x3"]
        else:
            val_targets = val_npz["targets"][:, None]
        val_mae = float(np.mean(np.abs(val_prediction - val_targets)))
        history.append(
            {
                "member": member,
                "epoch": epoch + 1,
                "train_mae_norm": running / max(seen, 1),
                "val_mae_norm": val_mae,
            }
        )
        print(json.dumps(history[-1]), flush=True)
    return history


def predict_array(model: nn.Module, sub_dsis: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(sub_dsis), batch_size):
            batch = torch.from_numpy(sub_dsis[start : start + batch_size].astype(np.float32)).to(device)
            outputs.append(model(batch).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def predict_ensemble(models: list[nn.Module], sub_dsis: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    predictions = [predict_array(model, sub_dsis, device, batch_size) for model in models]
    return np.mean(np.stack(predictions, axis=0), axis=0)


def method_name(multi_pixel: bool, ensemble_size: int) -> str:
    if multi_pixel:
        return "derdnet_multi_pixel_ensemble" if ensemble_size > 1 else "derdnet_multi_pixel"
    return "derdnet_ensemble" if ensemble_size > 1 else "derdnet_single_pixel"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_dsi"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/derdnet"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ensemble-size", type=int, default=1)
    parser.add_argument("--multi-pixel", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
