"""2048 的 Gymnasium 环境封装。

观测默认采用 one-hot 编码：形状 (16, 4, 4)，第 0 通道表示空格，
第 k 通道表示数值为 2**k 的方块。这种编码对神经网络友好，
既能配合 SB3 的 MlpPolicy（自动展平），也能喂给自定义 CNN。

动作空间：Discrete(4) —— 0=上, 1=下, 2=左, 3=右（见 game.py）。

非法动作（不改变棋盘的移动）处理：默认不报错、不生成新方块、
奖励为 0，并在 info['action_mask'] 中给出合法动作掩码，便于做动作屏蔽。
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import game

# one-hot 通道数：支持到 2**15 = 32768，对 2048 足够
NUM_CHANNELS = 16


def encode_onehot(board: np.ndarray) -> np.ndarray:
    """把棋盘编码为 (NUM_CHANNELS, 4, 4) 的 one-hot，dtype=float32。"""
    exp = np.zeros_like(board, dtype=np.int64)
    nonzero = board > 0
    exp[nonzero] = np.log2(board[nonzero]).astype(np.int64)
    exp = np.clip(exp, 0, NUM_CHANNELS - 1)
    onehot = np.zeros((NUM_CHANNELS, 4, 4), dtype=np.float32)
    rows, cols = np.indices((4, 4))
    onehot[exp, rows, cols] = 1.0
    return onehot


class Gym2048Env(gym.Env):
    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}

    def __init__(
        self,
        render_mode: str | None = None,
        invalid_action_penalty: float = 0.0,
        reward_scale: float = 1.0,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.invalid_action_penalty = invalid_action_penalty
        self.reward_scale = reward_scale

        self.action_space = spaces.Discrete(len(game.ACTIONS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(NUM_CHANNELS, 4, 4), dtype=np.float32
        )

        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0  # 累计游戏得分（合并分之和，未缩放）

    # ------------------------------------------------------------------ #
    def _obs(self) -> np.ndarray:
        return encode_onehot(self.board)

    def _info(self, valid: bool = True) -> dict[str, Any]:
        return {
            "action_mask": game.action_mask(self.board),
            "score": self.score,
            "max_tile": int(self.board.max()),
            "valid_action": valid,
        }

    def action_masks(self) -> np.ndarray:
        """供 sb3-contrib MaskablePPO 调用：返回长度 4 的布尔掩码（合法动作为 True）。"""
        return game.action_mask(self.board)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # gym.Env.reset 已用 seed 初始化 self.np_random（一个 Generator）
        self.board = game.new_board(self.np_random)
        self.score = 0
        return self._obs(), self._info()

    def step(self, action: int):
        new_board, gain, changed = game.apply_move(self.board, int(action))

        if not changed:
            # 非法动作：棋盘不变，可选给惩罚
            reward = self.invalid_action_penalty
            terminated = game.is_game_over(self.board)
            return self._obs(), reward, terminated, False, self._info(valid=False)

        self.board = new_board
        self.score += gain
        game.spawn_tile(self.board, self.np_random)

        terminated = game.is_game_over(self.board)
        reward = float(gain) * self.reward_scale
        return self._obs(), reward, terminated, False, self._info(valid=True)

    # ------------------------------------------------------------------ #
    def render(self):
        if self.render_mode in ("ansi", "human"):
            lines = []
            for row in self.board:
                lines.append(" ".join(f"{v:5d}" if v else "    ." for v in row))
            text = "\n".join(lines) + f"\nscore={self.score} max={self.board.max()}"
            if self.render_mode == "human":
                print(text + "\n")
                return None
            return text
        return None
