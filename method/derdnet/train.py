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
from torch.utils.data import DataLoader, Dataset

from method.derdnet.model import PixelwiseConvGRU, parameter_count


class SubDSIDataset(Dataset):
    def __init__(self, path: Path) -> None:
        data = np.load(path)
        self.sub_dsis = data["sub_dsis"].astype(np.float32)
        self.targets = data["targets"].astype(np.float32)

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.sub_dsis[idx]), torch.tensor([self.targets[idx]], dtype=torch.float32)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_data = SubDSIDataset(args.data_dir / "train.npz")
    val_npz = np.load(args.data_dir / "val.npz")
    test_npz = np.load(args.data_dir / "test.npz")

    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    model = PixelwiseConvGRU(multi_pixel=False).to(device)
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
        val_mae = predict_array(model, val_npz["sub_dsis"], device, args.batch_size)
        val_mae = float(np.mean(np.abs(val_mae - val_npz["targets"])))
        history.append({"epoch": epoch + 1, "train_mae_norm": running / max(seen, 1), "val_mae_norm": val_mae})
        print(json.dumps(history[-1]), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "derdnet_single_pixel.pt"
    torch.save({"state_dict": model.state_dict(), "args": vars(args), "param_count": parameter_count(model)}, checkpoint)

    predictions = predict_array(model, test_npz["sub_dsis"], device, args.batch_size)
    np.savez_compressed(
        args.output_dir / "predictions.npz",
        prediction=predictions.astype(np.float32),
        target=test_npz["targets"].astype(np.float32),
        argmax_depth=test_npz["argmax_depth"].astype(np.float32),
        valid=np.ones_like(test_npz["targets"], dtype=bool),
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "method": "derdnet_single_pixel",
                "checkpoint": str(checkpoint),
                "param_count": parameter_count(model),
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )


def predict_array(model: nn.Module, sub_dsis: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(sub_dsis), batch_size):
            batch = torch.from_numpy(sub_dsis[start : start + batch_size].astype(np.float32)).to(device)
            outputs.append(model(batch).squeeze(1).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic_dsi"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/derdnet"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
