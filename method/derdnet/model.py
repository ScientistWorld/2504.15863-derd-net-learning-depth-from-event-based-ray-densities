"""DERD-Net model (paper Sec. 3.2, Tab. 1): 3D convolution over a Sub-DSI, GRU along depth, dense head.

Matches the authors' PixelwiseConvGRU: Conv3d(1->4, k=3, padding (1,0,0),
stride (2,1,1)) + ReLU, flatten per depth step, GRU with hidden size equal to its
input size, final hidden state -> Linear + ReLU -> Linear (1 or 9 outputs). The
output is linear normalised depth; it is clipped to [0, 1] at inference.
"""

from __future__ import annotations

import torch
from torch import nn


class PixelwiseConvGRU(nn.Module):
    def __init__(self, sub_frame_radius_h: int = 3, sub_frame_radius_w: int = 3, out_channels: int = 4, multi_pixel: bool = False) -> None:
        super().__init__()
        self.multi_pixel = multi_pixel
        size_h = 2 * sub_frame_radius_h + 1
        size_w = 2 * sub_frame_radius_w + 1
        self.gru_input_size = out_channels * (size_h - 2) * (size_w - 2)
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, out_channels, kernel_size=(3, 3, 3), padding=(1, 0, 0), stride=(2, 1, 1)),
            nn.ReLU(),
            nn.Dropout(0.0),
        )
        self.gru = nn.GRU(self.gru_input_size, self.gru_input_size, num_layers=1, batch_first=True)
        self.dense_output = nn.Sequential(
            nn.Linear(self.gru_input_size, self.gru_input_size),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(self.gru_input_size, 9 if multi_pixel else 1),
        )

    def forward(self, sub_dsi: torch.Tensor) -> torch.Tensor:
        """[B, D, H, W] normalised Sub-DSI -> [B, 1] or [B, 9] normalised depth (unclipped)."""
        x = self.conv3d(sub_dsi.float().unsqueeze(1))  # [B, C, D/2, H-2, W-2]
        x = x.transpose(1, 2).flatten(start_dim=2)  # [B, D/2, C*(H-2)*(W-2)]
        h, _ = self.gru(x)
        return self.dense_output(h[:, -1, :])


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
