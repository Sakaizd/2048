"""Expectimax 搜索：推理时前瞻若干层，叶子用评估函数打分。

2048 是随机环境（每步随机出一个 2/4）。纯策略网络只做"一步直觉"，
而 expectimax 显式展开：
  - Max 节点：玩家选 4 个方向里最好的；
  - Chance 节点：对所有空格 × {2:0.9, 4:0.1} 求期望；
  - 叶子（到达搜索深度或终局）：用评估函数打分。

评估函数有两种（--eval）：
  - heuristic（默认，推荐）：经典手工启发式（空格/单调性/平滑度/最大值），
    纯 numpy、快、准，是 2048 搜索的黄金标准；
  - cnn：用训练好的 PPO value head 估值（带噪声，增益有限，仅作对比）。

用法：
  uv run python search.py --model models/maskppo_2048 --eval heuristic --depth 3 --episodes 50
  uv run python search.py --model models/maskppo_2048 --depth 0   # 基线：纯策略网络
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO

import nets  # noqa: F401  使 Board2048CNN 可被反序列化
from env2048 import game
from env2048.gym_env import encode_onehot

CHANCE = ((2, 0.9), (4, 0.1))

# 启发式权重（参考公认很强的 2048 AI，ovolve 风格）
W_EMPTY = 2.7
W_MONO = 1.0
W_SMOOTH = 0.1
W_MAX = 1.0


def _log_board(board: np.ndarray) -> np.ndarray:
    lb = np.zeros((4, 4), dtype=np.float64)
    nz = board > 0
    lb[nz] = np.log2(board[nz])
    return lb


def heuristic_value_batch(boards: np.ndarray) -> np.ndarray:
    """经典 2048 局面评估的批量版：输入 (N,4,4)，输出 (N,) 分数，越大越好。

    在一批棋盘上一次性向量化计算，摊薄 numpy 在 4x4 小数组上的固定开销
    （逐个调用会慢一个数量级）。
    """
    boards = boards.astype(np.int64)
    lb = np.zeros_like(boards, dtype=np.float64)
    nz = boards > 0
    lb[nz] = np.log2(boards[nz])

    empty = (boards == 0).sum(axis=(1, 2))
    empty_term = np.where(empty > 0, np.log(np.maximum(empty, 1)), 0.0)

    # 平滑度：相邻且都非空的格子 log 值差越小越好（取负）
    hmask = (boards[:, :, :-1] != 0) & (boards[:, :, 1:] != 0)
    vmask = (boards[:, :-1, :] != 0) & (boards[:, 1:, :] != 0)
    smooth_h = (np.abs(lb[:, :, :-1] - lb[:, :, 1:]) * hmask).sum(axis=(1, 2))
    smooth_v = (np.abs(lb[:, :-1, :] - lb[:, 1:, :]) * vmask).sum(axis=(1, 2))
    smooth = -(smooth_h + smooth_v)

    # 单调性：行/列尽量朝一个方向单调（取上升/下降违反量里较小的）
    hdiff = lb[:, :, 1:] - lb[:, :, :-1]
    vdiff = lb[:, 1:, :] - lb[:, :-1, :]
    mono_h = np.minimum(np.clip(hdiff, 0, None).sum(axis=(1, 2)),
                        np.clip(-hdiff, 0, None).sum(axis=(1, 2)))
    mono_v = np.minimum(np.clip(vdiff, 0, None).sum(axis=(1, 2)),
                        np.clip(-vdiff, 0, None).sum(axis=(1, 2)))
    mono = -(mono_h + mono_v)

    max_log = lb.max(axis=(1, 2))
    return (W_EMPTY * empty_term + W_MONO * mono
            + W_SMOOTH * smooth + W_MAX * max_log)


def heuristic_value(board: np.ndarray) -> float:
    """单个棋盘的启发式评估（便于在别处直接调用）。"""
    return float(heuristic_value_batch(board[None])[0])


class HeuristicEvaluator:
    """启发式评估器：与 CNN 评估器同样的「收集叶子→批量评估」机制，
    一次性在一批棋盘上向量化计算，避免逐叶子调用的 numpy 开销。"""

    def __init__(self):
        self.cache: dict[bytes, float] = {}
        self.pending: dict[bytes, np.ndarray] = {}

    def value(self, board: np.ndarray) -> float:
        key = board.tobytes()
        if key in self.cache:
            return self.cache[key]
        self.pending[key] = board
        return 0.0

    def flush(self) -> bool:
        if not self.pending:
            return False
        keys = list(self.pending.keys())
        vals = heuristic_value_batch(np.stack(list(self.pending.values())))
        for k, v in zip(keys, vals):
            self.cache[k] = float(v)
        self.pending.clear()
        return True


class BatchEvaluator:
    """CNN 评估器：把分散在叶子上的 value 查询攒成一批，一次性过网络。"""

    def __init__(self, model: MaskablePPO):
        self.model = model
        self.cache: dict[bytes, float] = {}
        self.pending: dict[bytes, np.ndarray] = {}

    def value(self, board: np.ndarray) -> float:
        key = board.tobytes()
        if key in self.cache:
            return self.cache[key]
        self.pending[key] = board
        return 0.0

    def flush(self) -> bool:
        if not self.pending:
            return False
        keys = list(self.pending.keys())
        obs = np.stack([encode_onehot(b) for b in self.pending.values()])
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.model.device)
            vals = self.model.policy.predict_values(t).cpu().numpy().ravel()
        for k, v in zip(keys, vals):
            self.cache[k] = float(v)
        self.pending.clear()
        return True


def _state_value(board: np.ndarray, ev, plies: int) -> float:
    """Max 节点：轮到玩家。plies = 还允许玩家走几步。"""
    if plies <= 0 or game.is_game_over(board):
        return ev.value(board)
    best = -np.inf
    for a in game.ACTIONS:
        nb, _, changed = game.apply_move(board, a)
        if changed:
            best = max(best, _chance_value(nb, ev, plies))
    return best


def _chance_value(board_after_move: np.ndarray, ev, plies: int) -> float:
    """Chance 节点：随机出块，对所有空格 × {2,4} 求期望。"""
    empties = np.argwhere(board_after_move == 0)
    if len(empties) == 0:
        return _state_value(board_after_move, ev, plies - 1)
    acc = 0.0
    for r, c in empties:
        for tile, prob in CHANCE:
            b2 = board_after_move.copy()
            b2[r, c] = tile
            acc += prob * _state_value(b2, ev, plies - 1)
    return acc / len(empties)


def expectimax_action(board: np.ndarray, ev, depth: int) -> int | None:
    """返回 expectimax 选出的最佳动作；无合法动作时返回 None。"""
    legal = game.legal_actions(board)
    if not legal:
        return None
    qs: dict[int, float] = {}
    while True:  # 反复跑递归直到所有叶子都已评估（启发式 1 次；CNN 通常 2 次）
        for a in legal:
            nb, _, _ = game.apply_move(board, a)
            qs[a] = _chance_value(nb, ev, depth)
        if not ev.flush():
            break
    return max(qs, key=qs.get)


def play_episode(model, make_ev, depth: int, rng: np.random.Generator) -> tuple[int, int]:
    """玩一整局，返回 (得分, 最大方块)。depth==0 表示纯策略网络（无搜索）。"""
    board = game.new_board(rng)
    score = 0
    while not game.is_game_over(board):
        if depth == 0:
            obs = encode_onehot(board)[None]
            mask = game.action_mask(board)[None]
            a, _ = model.predict(obs, action_masks=mask, deterministic=True)
            action = int(a[0])
            if not game.action_mask(board)[action]:
                action = game.legal_actions(board)[0]
        else:
            action = expectimax_action(board, make_ev(), depth)
        nb, gain, _ = game.apply_move(board, action)
        board = nb
        score += gain
        game.spawn_tile(board, rng)
    return score, int(board.max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/maskppo_2048")
    p.add_argument("--eval", choices=["heuristic", "cnn"], default="heuristic")
    p.add_argument("--depth", type=int, default=3, help="前瞻玩家步数；0=纯策略基线")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # 启发式+搜索不需要网络；纯策略基线(depth=0)和 cnn 评估才需要
    model = None
    if args.depth == 0 or args.eval == "cnn":
        model = MaskablePPO.load(args.model, device=args.device)

    if args.eval == "cnn":
        make_ev = lambda: BatchEvaluator(model)  # noqa: E731
    else:
        make_ev = lambda: HeuristicEvaluator()  # noqa: E731

    rng = np.random.default_rng(args.seed)
    scores, tiles = [], []
    t0 = time.time()
    for i in range(args.episodes):
        s, mt = play_episode(model, make_ev, args.depth, rng)
        scores.append(s)
        tiles.append(mt)
        print(f"  局 {i + 1:3d}/{args.episodes}: score={s:6d}  max_tile={mt}")

    scores = np.array(scores)
    dt = time.time() - t0
    if args.depth == 0:
        label = "纯策略(无搜索)"
    else:
        label = f"expectimax depth={args.depth} eval={args.eval}"
    print(f"\n===== {label} | {args.episodes} 局 | 用时 {dt:.1f}s ({dt / args.episodes:.1f}s/局) =====")
    print(f"平均分: {scores.mean():.0f}   中位数: {np.median(scores):.0f}   最高: {scores.max()}")
    uniq, cnt = np.unique(tiles, return_counts=True)
    for tile, c in sorted(zip(uniq, cnt), reverse=True):
        print(f"  达到 {tile:5d}: {c / args.episodes * 100:5.1f}%")
    print(f"  >= 2048 比例: {np.mean(np.array(tiles) >= 2048) * 100:.1f}%")


if __name__ == "__main__":
    main()
