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
