"""为 2048 棋盘设计的 CNN 特征提取器（供 SB3 策略使用）。

为什么不用 SB3 默认的 NatureCNN：它为 84x84 图像设计，含大 kernel 和大 stride，
会把 4x4 的棋盘迅速缩成 1 个像素、丢掉空间信息。这里用小 kernel、不做降采样，
专门提取相邻格子的合并关系（2048 的核心结构）。

输入：one-hot 棋盘 (16, 4, 4)。
"""
from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class Board2048CNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        c = observation_space.shape[0]  # 16 个通道
        # kernel=2 捕捉任意相邻两格；逐层不补零，4->3->2，保留空间结构
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 128, kernel_size=2, padding=1), nn.ReLU(),   # 4 -> 5
            nn.Conv2d(128, 128, kernel_size=2), nn.ReLU(),            # 5 -> 4
            nn.Conv2d(128, 128, kernel_size=2), nn.ReLU(),            # 4 -> 3
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, *observation_space.shape)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(x))


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        return F.relu(x + out)


class AfterstateResNet(nn.Module):
    """Afterstate value network V(s') for 2048.

    Uses full-row (1x4), full-column (4x1), and local (3x3) convolutions in the stem
    followed by residual blocks without BatchNorm (BatchNorm couples samples and hurts
    TD value targets). Outputs scalar expected future scaled merge score per board.
    """

    def __init__(self, num_channels: int = 16, channels: int = 192, num_blocks: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.channels = channels
        self.num_blocks = num_blocks

        self.row_conv = nn.Conv2d(num_channels, channels, kernel_size=(1, 4))
        self.col_conv = nn.Conv2d(num_channels, channels, kernel_size=(4, 1))
        self.loc_conv = nn.Conv2d(num_channels, channels, kernel_size=3, padding=1)

        self.blocks = nn.Sequential(*(_ResBlock(channels) for _ in range(num_blocks)))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 16, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on one-hot boards of shape (B, 16, 4, 4) -> (B,)."""
        h = self.loc_conv(x) + self.row_conv(x) + self.col_conv(x)
        h = F.relu(h)
        h = self.blocks(h)
        return self.head(h).squeeze(-1)

    def forward_exp(self, exp_boards: torch.Tensor) -> torch.Tensor:
        """Forward pass directly on exponent boards of shape (B, 4, 4) -> (B,)."""
        oh = F.one_hot(exp_boards.to(torch.int64), num_classes=self.num_channels)
        x = oh.permute(0, 3, 1, 2).to(dtype=torch.float32)
        return self.forward(x)
