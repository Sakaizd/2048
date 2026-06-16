"""2048 游戏核心逻辑（纯 numpy 实现，与 RL 框架解耦）。

棋盘用 4x4 的 int 数组表示，存放实际方块数值（0 表示空格，其余为 2/4/8...）。
所有移动通过「先把方向旋转/转置成向左，再统一处理向左合并」实现，逻辑只写一份。
"""
from __future__ import annotations

import numpy as np

# 动作编号
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = (UP, DOWN, LEFT, RIGHT)


def _merge_row_left(row: np.ndarray) -> tuple[np.ndarray, int]:
    """把一行（1D）向左滑动并合并相同方块，返回 (新行, 本次合并得分)。

    规则：非空方块向左靠拢；相邻相等的一对合并成两倍，合并后的格子本回合不再参与合并。
    得分为所有合并产生的新方块数值之和（标准 2048 计分）。
    """
    n = len(row)
    tiles = row[row != 0]
    result: list[int] = []
    score = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            merged = int(tiles[i]) * 2
            result.append(merged)
            score += merged
            i += 2
        else:
            result.append(int(tiles[i]))
            i += 1
    result.extend([0] * (n - len(result)))
    return np.array(result, dtype=row.dtype), score


def _move_left(board: np.ndarray) -> tuple[np.ndarray, int]:
    new = np.empty_like(board)
    total = 0
    for r in range(board.shape[0]):
        new[r], s = _merge_row_left(board[r])
        total += s
    return new, total


def apply_move(board: np.ndarray, action: int) -> tuple[np.ndarray, int, bool]:
    """对棋盘施加一个移动，返回 (新棋盘, 得分, 棋盘是否发生变化)。

    不在此处生成新方块——生成随机方块属于环境职责，便于单独测试纯逻辑。
    """
    if action == LEFT:
        new, score = _move_left(board)
    elif action == RIGHT:
        flipped, score = _move_left(board[:, ::-1])
        new = flipped[:, ::-1]
    elif action == UP:
        new, score = _move_left(board.T)
        new = new.T
    elif action == DOWN:
        flipped, score = _move_left(board.T[:, ::-1])
        new = flipped[:, ::-1].T
    else:
        raise ValueError(f"非法动作: {action}")
    changed = not np.array_equal(new, board)
    return new, score, changed


def legal_actions(board: np.ndarray) -> list[int]:
    """返回当前棋盘下所有会改变棋盘的合法动作。"""
    return [a for a in ACTIONS if apply_move(board, a)[2]]


def action_mask(board: np.ndarray) -> np.ndarray:
    """返回长度 4 的布尔掩码，True 表示该动作合法。"""
    mask = np.zeros(len(ACTIONS), dtype=bool)
    for a in ACTIONS:
        mask[a] = apply_move(board, a)[2]
    return mask


def is_game_over(board: np.ndarray) -> bool:
    """没有任何合法动作时游戏结束。"""
    return not any(apply_move(board, a)[2] for a in ACTIONS)


def spawn_tile(board: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """在随机空格生成一个新方块（90% 概率为 2，10% 为 4）。原地修改并返回。"""
    empties = np.argwhere(board == 0)
    if len(empties) == 0:
        return board
    r, c = empties[rng.integers(len(empties))]
    board[r, c] = 2 if rng.random() < 0.9 else 4
    return board


def new_board(rng: np.random.Generator) -> np.ndarray:
    """初始化棋盘：全空，放入两个起始方块。"""
    board = np.zeros((4, 4), dtype=np.int32)
    spawn_tile(board, rng)
    spawn_tile(board, rng)
    return board
