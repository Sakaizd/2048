"""GPU-vectorized 2048 engine using 16-bit row lookup tables.

Boards are represented as exponent grids of shape (N, 4, 4) with values in 0..15,
where 0 denotes empty and k denotes tile 2**k (up to 32768).
Action indices match env2048.game: UP=0, DOWN=1, LEFT=2, RIGHT=3.
"""
from __future__ import annotations

import numpy as np
import torch

from . import game

MAX_EXP = 15  # 2**15 = 32768, matches gym_env.NUM_CHANNELS = 16


def _build_row_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute left-move transitions for all 16**4 = 65536 possible rows."""
    n = 1 << 16
    out_cells = np.zeros((n, 4), dtype=np.uint8)
    out_score = np.zeros(n, dtype=np.int32)
    out_changed = np.zeros(n, dtype=np.bool_)

    for idx in range(n):
        c0 = (idx >> 12) & 0xF
        c1 = (idx >> 8) & 0xF
        c2 = (idx >> 4) & 0xF
        c3 = idx & 0xF
        orig = (c0, c1, c2, c3)
        nz = [x for x in orig if x != 0]

        res: list[int] = []
        score = 0
        i = 0
        while i < len(nz):
            if i + 1 < len(nz) and nz[i] == nz[i + 1]:
                merged = nz[i] + 1
                score += 1 << merged
                res.append(min(merged, MAX_EXP))
                i += 2
            else:
                res.append(nz[i])
                i += 1
        while len(res) < 4:
            res.append(0)

        out_cells[idx] = res
        out_score[idx] = score
        out_changed[idx] = tuple(res) != orig

    return out_cells, out_score, out_changed


# Precomputed D4 symmetry (4 rotations x 2 flips) cell-index permutations on a flattened 4x4 grid.
def _build_d4_perms() -> np.ndarray:
    base = np.arange(16, dtype=np.int64).reshape(4, 4)
    perms = []
    for k in range(4):
        rot = np.rot90(base, k)
        perms.append(rot.reshape(-1))
        perms.append(np.fliplr(rot).reshape(-1))
    return np.stack(perms, axis=0)


_ROW_CELLS_NP, _ROW_SCORE_NP, _ROW_CHANGED_NP = _build_row_tables()
_D4_PERMS_NP = _build_d4_perms()


def board_to_exp(board: np.ndarray) -> np.ndarray:
    """Convert raw tile-value board (..., 4, 4) to uint8 exponent board."""
    exp = np.zeros(board.shape, dtype=np.uint8)
    nz = board > 0
    exp[nz] = np.clip(np.rint(np.log2(board[nz])).astype(np.int64), 0, MAX_EXP)
    return exp


def exp_to_board(exp: np.ndarray) -> np.ndarray:
    """Convert exponent board (..., 4, 4) back to int32 raw tile values."""
    out = np.zeros(exp.shape, dtype=np.int32)
    nz = exp > 0
    out[nz] = 1 << exp[nz].astype(np.int32)
    return out


class Fast2048Engine:
    """Batched 2048 transition engine running on CPU or CUDA."""

    def __init__(self, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        self.row_cells = torch.from_numpy(_ROW_CELLS_NP).to(self.device)
        self.row_score = torch.from_numpy(_ROW_SCORE_NP).to(self.device, dtype=torch.float32)
        self.row_changed = torch.from_numpy(_ROW_CHANGED_NP).to(self.device)
        self.d4_perms = torch.from_numpy(_D4_PERMS_NP).to(self.device)

    def _move_left(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply LEFT move to (N, 4, 4) uint8/int64 exponent boards."""
        b = boards.to(torch.int64)
        idx = (b[:, :, 0] << 12) | (b[:, :, 1] << 8) | (b[:, :, 2] << 4) | b[:, :, 3]
        new_boards = self.row_cells[idx]
        scores = self.row_score[idx].sum(dim=1)
        changed = self.row_changed[idx].any(dim=1)
        return new_boards, scores, changed

    def all_moves(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute all 4 actions (UP, DOWN, LEFT, RIGHT) simultaneously.

        Args:
            boards: (N, 4, 4) uint8 exponent boards.

        Returns:
            afterstates: (N, 4, 4, 4) uint8 exponent boards.
            rewards: (N, 4) float32 raw merge scores.
            legal: (N, 4) bool mask of actions that change the board.
        """
        # UP (0): transpose -> left -> transpose
        up_b, up_s, up_c = self._move_left(boards.transpose(1, 2))
        up_b = up_b.transpose(1, 2)

        # DOWN (1): transpose + flip -> left -> flip + transpose
        dn_b, dn_s, dn_c = self._move_left(boards.transpose(1, 2).flip(2))
        dn_b = dn_b.flip(2).transpose(1, 2)

        # LEFT (2)
        lt_b, lt_s, lt_c = self._move_left(boards)

        # RIGHT (3): flip -> left -> flip
        rt_b, rt_s, rt_c = self._move_left(boards.flip(2))
        rt_b = rt_b.flip(2)

        # Stack in game.ACTIONS order: (UP=0, DOWN=1, LEFT=2, RIGHT=3)
        afterstates = torch.stack((up_b, dn_b, lt_b, rt_b), dim=1)
        rewards = torch.stack((up_s, dn_s, lt_s, rt_s), dim=1)
        legal = torch.stack((up_c, dn_c, lt_c, rt_c), dim=1)
        return afterstates, rewards, legal

    def spawn_tiles(self, boards: torch.Tensor) -> torch.Tensor:
        """Spawn one random tile (90% 2 -> exp 1, 10% 4 -> exp 2) in-place per board."""
        n = boards.shape[0]
        flat = boards.reshape(n, 16)
        empty = flat == 0
        has_empty = empty.any(dim=1)

        rand_scores = torch.rand((n, 16), device=self.device)
        rand_scores.masked_fill_(~empty, -1.0)
        chosen = rand_scores.argmax(dim=1)

        tile = torch.where(
            torch.rand(n, device=self.device) < 0.9,
            torch.ones(n, device=self.device, dtype=torch.uint8),
            torch.full((n,), 2, device=self.device, dtype=torch.uint8),
        )
        rows = torch.arange(n, device=self.device)[has_empty]
        flat[rows, chosen[has_empty]] = tile[has_empty]
        return boards

    def reset_boards(self, n: int) -> torch.Tensor:
        """Create N fresh boards with two spawned starting tiles."""
        boards = torch.zeros((n, 4, 4), device=self.device, dtype=torch.uint8)
        self.spawn_tiles(boards)
        self.spawn_tiles(boards)
        return boards

    def random_d4(self, boards: torch.Tensor) -> torch.Tensor:
        """Apply an independent random D4 symmetry to each board in (N, 4, 4)."""
        n = boards.shape[0]
        sym = torch.randint(0, 8, (n,), device=self.device)
        perms = self.d4_perms[sym]  # (N, 16)
        flat = boards.reshape(n, 16)
        return flat.gather(1, perms).reshape(n, 4, 4)

    def all_d4(self, boards: torch.Tensor) -> torch.Tensor:
        """Return all 8 D4 orientations of (N, 4, 4) as (N, 8, 4, 4)."""
        n = boards.shape[0]
        flat = boards.reshape(n, 16)
        # perms: (8, 16) -> gather across dim=1
        out = flat[:, self.d4_perms]  # (N, 8, 16)
        return out.reshape(n, 8, 4, 4)
