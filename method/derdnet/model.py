"""DERD-Net model: 3D convolution over Sub-DSIs followed by a depth-axis GRU."""

from __future__ import annotations

import torch
from torch import nn


class PixelwiseConvGRU(nn.Module):
    """Paper architecture for single-pixel or 3x3 multi-pixel depth regression."""

    def __init__(
        self,
        sub_frame_radius_h: int = 3,
        sub_frame_radius_w: int = 3,
        out_channels: int = 4,
        multi_pixel: bool = False,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.sub_frame_radius_h = sub_frame_radius_h
        self.sub_frame_radius_w = sub_frame_radius_w
        self.sub_frame_size_h = 2 * sub_frame_radius_h + 1
        self.sub_frame_size_w = 2 * sub_frame_radius_w + 1
        self.out_channels = out_channels
        self.multi_pixel = multi_pixel

        self.gru_input_size = out_channels * (self.sub_frame_size_h - 2) * (self.sub_frame_size_w - 2)
        self.gru_hidden_size = self.gru_input_size
        self.output_dim = 9 if multi_pixel else 1

        self.conv3d = nn.Sequential(
            nn.Conv3d(
                in_channels=1,
                out_channels=out_channels,
                kernel_size=(3, 3, 3),
                padding=(1, 0, 0),
                stride=(2, 1, 1),
            ),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.gru = nn.GRU(
            input_size=self.gru_input_size,
            hidden_size=self.gru_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dense_output = nn.Sequential(
            nn.Linear(self.gru_hidden_size, self.gru_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.gru_hidden_size, self.output_dim),
            nn.Sigmoid(),
        )

    def forward(self, sub_dsi: torch.Tensor) -> torch.Tensor:
        """Predict normalized depth from `[B, D, H, W]` or `[B, 1, D, H, W]`."""
        if sub_dsi.ndim == 4:
            sub_dsi = sub_dsi.unsqueeze(1)
        features = self.conv3d(sub_dsi.float())
        # Conv output is [B, C, D/2, H-2, W-2]. Use depth as GRU sequence.
        features = features.permute(0, 2, 1, 3, 4).flatten(start_dim=2)
        _, hidden = self.gru(features)
        return self.dense_output(hidden[-1])


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
