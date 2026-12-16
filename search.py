"""Expectimax search for 2048 with Afterstate RL, legacy PPO CNN, and heuristic evaluators.

Evaluators (--eval):
  - afterstate (default): Deep Afterstate Value Network trained via pure RL (TD(0)).
    Supports GPU-vectorized expectimax:
      depth=0 -> 0-ply pure greedy afterstate (4 evals/move, no search tree)
      depth=1 -> 1-ply expectimax (1 chance layer + next max layer)
      depth=2 -> 2-ply expectimax (2 chance layers + 2 max layers)
  - heuristic: Classic hand-crafted heuristic (empty/monotonicity/smoothness/max).
  - cnn: Legacy MaskablePPO value head with Bellman reward backup and terminal=0 fix.

Usage:
  uv run python search.py --eval afterstate --depth 0 --episodes 30
  uv run python search.py --eval afterstate --depth 1 --episodes 30
  uv run python search.py --eval heuristic --depth 2 --episodes 30
  uv run python search.py --eval cnn --depth 2 --episodes 30
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch

import nets  # noqa: F401  Ensure Board2048CNN can be unpickled when loading legacy PPO
from env2048 import game
from env2048.fast_env import Fast2048Engine, board_to_exp
from env2048.gym_env import encode_onehot
from nets import AfterstateResNet

CHANCE = ((2, 0.9), (4, 0.1))

# Hand-crafted heuristic weights (ovolve-style baseline)
W_EMPTY = 2.7
W_MONO = 1.0
W_SMOOTH = 0.1
W_MAX = 1.0


def heuristic_value_batch(boards: np.ndarray) -> np.ndarray:
    """Batch heuristic evaluator: input (N, 4, 4), output (N,)."""
    boards = boards.astype(np.int64)
    lb = np.zeros_like(boards, dtype=np.float64)
    nz = boards > 0
    lb[nz] = np.log2(boards[nz])

    empty = (boards == 0).sum(axis=(1, 2))
    empty_term = np.where(empty > 0, np.log(np.maximum(empty, 1)), 0.0)

    hmask = (boards[:, :, :-1] != 0) & (boards[:, :, 1:] != 0)
    vmask = (boards[:, :-1, :] != 0) & (boards[:, 1:, :] != 0)
    smooth_h = (np.abs(lb[:, :, :-1] - lb[:, :, 1:]) * hmask).sum(axis=(1, 2))
    smooth_v = (np.abs(lb[:, :-1, :] - lb[:, 1:, :]) * vmask).sum(axis=(1, 2))
    smooth = -(smooth_h + smooth_v)

    hdiff = lb[:, :, 1:] - lb[:, :, :-1]
    vdiff = lb[:, 1:, :] - lb[:, :-1, :]
    mono_h = np.minimum(
        np.clip(hdiff, 0, None).sum(axis=(1, 2)),
        np.clip(-hdiff, 0, None).sum(axis=(1, 2)),
    )
    mono_v = np.minimum(
        np.clip(vdiff, 0, None).sum(axis=(1, 2)),
        np.clip(-vdiff, 0, None).sum(axis=(1, 2)),
    )
    mono = -(mono_h + mono_v)

    max_log = lb.max(axis=(1, 2))
    return W_EMPTY * empty_term + W_MONO * mono + W_SMOOTH * smooth + W_MAX * max_log


def heuristic_value(board: np.ndarray) -> float:
    return float(heuristic_value_batch(board[None])[0])


class HeuristicEvaluator:
    """Batched leaf evaluator for the hand-crafted heuristic."""

    use_bellman: bool = False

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
    """Legacy PPO CNN value evaluator with proper Bellman reward scaling and terminal=0."""

    use_bellman: bool = True

    def __init__(self, model, rew_std: float = 1.0, gamma: float = 0.999):
        self.model = model
        self.rew_std = rew_std
        self.gamma = gamma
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


def load_ppo_vecnorm_std(model_path: str) -> float:
    """Load VecNormalize return std if saved alongside the PPO model."""
    p = Path(model_path)
    stem_path = p.with_suffix("") if p.suffix == ".zip" else p
    vn_path = Path(str(stem_path) + "_vecnorm.pkl")
    if vn_path.exists():
        with open(vn_path, "rb") as f:
            vn = pickle.load(f)
        return float(np.sqrt(vn.ret_rms.var + vn.epsilon))
    return 1.0


class AfterstateAgent:
    """GPU-vectorized Afterstate RL agent supporting 0-ply greedy and multi-ply expectimax."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        d4_avg: bool = False,
        chunk_size: int = 8192,
    ):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        self.d4_avg = d4_avg
        self.chunk_size = chunk_size

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.gamma = float(ckpt.get("gamma", 0.9995))
        self.reward_scale = float(ckpt.get("reward_scale", 1e-3))
        self.net = AfterstateResNet(
            num_channels=int(ckpt.get("num_channels", 16)),
            channels=int(ckpt.get("channels", 192)),
            num_blocks=int(ckpt.get("num_blocks", 4)),
        ).to(self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.engine = Fast2048Engine(device=self.device)

    @torch.no_grad()
    def _eval_afterstates(self, boards_exp: torch.Tensor) -> torch.Tensor:
        """Evaluate afterstate values V(s') for (N, 4, 4) uint8 tensor in chunks."""
        n = boards_exp.shape[0]
        if n == 0:
            return torch.empty((0,), device=self.device, dtype=torch.float32)

        if self.d4_avg:
            # Average predictions over all 8 D4 orientations.
            all8 = self.engine.all_d4(boards_exp).reshape(n * 8, 4, 4)
            vals = self._eval_raw(all8).reshape(n, 8).mean(dim=1)
            return vals
        return self._eval_raw(boards_exp)

    @torch.no_grad()
    def _eval_raw(self, boards_exp: torch.Tensor) -> torch.Tensor:
        n = boards_exp.shape[0]
        out = torch.empty((n,), device=self.device, dtype=torch.float32)
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            with torch.amp.autocast(self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                v = self.net.forward_exp(boards_exp[start:end])
            out[start:end] = v.float()
        return out

    def _expand_chance(
        self, afterstates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand all random tile spawns (empty cells x {2:0.9, 4:0.1}) on GPU.

        Args:
            afterstates: (M, 4, 4) uint8 exponent boards.

        Returns:
            next_states: (K, 4, 4) uint8 spawned boards.
            parent_idx: (K,) int64 index into [0, M).
            weights: (K,) float32 transition probabilities summing to 1 per parent.
        """
        m = afterstates.shape[0]
        flat = afterstates.reshape(m, 16)
        empty = flat == 0
        counts = empty.sum(dim=1)  # (M,)
        nz_parent, nz_pos = empty.nonzero(as_tuple=True)  # (E,), (E,)
        e = nz_parent.shape[0]

        if e == 0:
            # No empty cells (rare edge case): board unchanged with prob 1.
            return (
                afterstates,
                torch.arange(m, device=self.device, dtype=torch.int64),
                torch.ones(m, device=self.device, dtype=torch.float32),
            )

        base = flat[nz_parent]  # (E, 16)
        b2 = base.clone()
        b4 = base.clone()
        ar = torch.arange(e, device=self.device)
        b2[ar, nz_pos] = 1
        b4[ar, nz_pos] = 2

        next_states = torch.cat((b2, b4), dim=0).reshape(2 * e, 4, 4)
        parent_idx = torch.cat((nz_parent, nz_parent), dim=0)
        inv_cnt = 1.0 / counts[nz_parent].to(torch.float32)
        weights = torch.cat((0.9 * inv_cnt, 0.1 * inv_cnt), dim=0)
        return next_states, parent_idx, weights

    @torch.no_grad()
    def _max_state_values(self, states: torch.Tensor, remaining_chance: int) -> torch.Tensor:
        """Compute exact expectimax value V_max(s) for a batch of pre-move states."""
        n = states.shape[0]
        afters, rews, legal = self.engine.all_moves(states)
        has_legal = legal.any(dim=1)
        out = torch.zeros(n, device=self.device, dtype=torch.float32)
        if not has_legal.any():
            return out

        if remaining_chance <= 0:
            # Leaf max layer: evaluate only legal afterstates.
            p_idx, a_idx = legal.nonzero(as_tuple=True)
            legal_afters = afters[p_idx, a_idx]
            legal_rews = rews[p_idx, a_idx] * self.reward_scale
            v_after = self._eval_afterstates(legal_afters)
            q_vals = legal_rews + self.gamma * v_after
            best = torch.full((n,), -1e9, device=self.device, dtype=torch.float32)
            best.scatter_reduce_(0, p_idx, q_vals, reduce="amax", include_self=True)
            return torch.where(has_legal, best, out)

        # Recursive chance layer expansion.
        p_idx, a_idx = legal.nonzero(as_tuple=True)
        legal_afters = afters[p_idx, a_idx]
        legal_rews = rews[p_idx, a_idx] * self.reward_scale
        child_states, child_parent, child_w = self._expand_chance(legal_afters)
        child_v = self._max_state_values(child_states, remaining_chance - 1)

        after_v = torch.zeros(legal_afters.shape[0], device=self.device, dtype=torch.float32)
        after_v.index_add_(0, child_parent, child_w * child_v)
        q_vals = legal_rews + self.gamma * after_v

        best = torch.full((n,), -1e9, device=self.device, dtype=torch.float32)
        best.scatter_reduce_(0, p_idx, q_vals, reduce="amax", include_self=True)
        return torch.where(has_legal, best, out)

    @torch.no_grad()
    def select_action(self, board: np.ndarray, depth: int = 1) -> int | None:
        """Select the best legal action for a single raw numpy board."""
        exp = torch.from_numpy(board_to_exp(board)).to(self.device).unsqueeze(0)
        afters, rews, legal = self.engine.all_moves(exp)
        legal_mask = legal[0]
        if not legal_mask.any():
            return None

        legal_actions = legal_mask.nonzero(as_tuple=False).squeeze(-1)
        legal_afters = afters[0, legal_actions]
        legal_rews = rews[0, legal_actions] * self.reward_scale

        if depth <= 0:
            v_after = self._eval_afterstates(legal_afters)
        else:
            child_states, child_parent, child_w = self._expand_chance(legal_afters)
            child_v = self._max_state_values(child_states, depth - 1)
            v_after = torch.zeros(legal_afters.shape[0], device=self.device, dtype=torch.float32)
            v_after.index_add_(0, child_parent, child_w * child_v)

        q = legal_rews + self.gamma * v_after
        best_i = int(q.argmax().item())
        return int(legal_actions[best_i].item())


def _state_value(board: np.ndarray, ev, plies: int) -> float:
    """Max node for heuristic or Bellman-consistent CNN state value search."""
    if game.is_game_over(board):
        return 0.0 if ev.use_bellman else ev.value(board)
    if plies <= 0:
        return ev.value(board)
    best = -np.inf
    for a in game.ACTIONS:
        nb, gain, changed = game.apply_move(board, a)
        if changed:
            cv = _chance_value(nb, ev, plies)
            val = (gain / ev.rew_std) + ev.gamma * cv if ev.use_bellman else cv
            if val > best:
                best = val
    return best


def _chance_value(board_after_move: np.ndarray, ev, plies: int) -> float:
    """Chance node: expectation over all empty cells x {2:0.9, 4:0.1}."""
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
    """Select best action using recursive expectimax (for heuristic or legacy CNN)."""
    legal = game.legal_actions(board)
    if not legal:
        return None
    qs: dict[int, float] = {}
    while True:
        for a in legal:
            nb, gain, _ = game.apply_move(board, a)
            cv = _chance_value(nb, ev, depth)
            qs[a] = (gain / ev.rew_std) + ev.gamma * cv if ev.use_bellman else cv
        if not ev.flush():
            break
    return max(qs, key=qs.get)


def play_episode(
    eval_mode: str,
    depth: int,
    rng: np.random.Generator,
    *,
    model=None,
    make_ev=None,
    afterstate_agent: AfterstateAgent | None = None,
) -> tuple[int, int]:
    """Play a complete episode on env2048.game, returning (score, max_tile)."""
    board = game.new_board(rng)
    score = 0
    while not game.is_game_over(board):
        if eval_mode == "afterstate":
            action = afterstate_agent.select_action(board, depth=depth)
        elif depth == 0:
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
    p.add_argument("--eval", choices=["afterstate", "heuristic", "cnn"], default="afterstate")
    p.add_argument("--model", default=None, help="Checkpoint path (defaults by --eval)")
    p.add_argument("--depth", type=int, default=1, help="Lookahead plies; 0=greedy / pure policy")
    p.add_argument("--d4-avg", action="store_true", help="Average over 8 D4 symmetries (afterstate)")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model = None
    make_ev = None
    afterstate_agent = None

    if args.eval == "afterstate":
        ckpt_path = args.model or "models/afterstate_2048_best.pt"
        afterstate_agent = AfterstateAgent(ckpt_path, device=args.device, d4_avg=args.d4_avg)
    elif args.eval == "cnn":
        from sb3_contrib import MaskablePPO

        ckpt_path = args.model or "models/maskppo_2048"
        model = MaskablePPO.load(ckpt_path, device=args.device)
        rew_std = load_ppo_vecnorm_std(ckpt_path)
        gamma = float(model.gamma)
        make_ev = lambda: BatchEvaluator(model, rew_std=rew_std, gamma=gamma)  # noqa: E731
    else:
        if args.depth == 0:
            from sb3_contrib import MaskablePPO

            ckpt_path = args.model or "models/maskppo_2048"
            model = MaskablePPO.load(ckpt_path, device=args.device)
        make_ev = lambda: HeuristicEvaluator()  # noqa: E731

    rng = np.random.default_rng(args.seed)
    scores, tiles = [], []
    t0 = time.time()
    for i in range(args.episodes):
        s, mt = play_episode(
            args.eval,
            args.depth,
            rng,
            model=model,
            make_ev=make_ev,
            afterstate_agent=afterstate_agent,
        )
        scores.append(s)
        tiles.append(mt)
        print(f"  局 {i + 1:3d}/{args.episodes}: score={s:6d}  max_tile={mt}", flush=True)

    scores = np.array(scores)
    dt = time.time() - t0
    if args.eval != "afterstate" and args.depth == 0:
        label = "纯策略(无搜索)"
    else:
        sym = " +D4" if (args.eval == "afterstate" and args.d4_avg) else ""
        label = f"expectimax depth={args.depth} eval={args.eval}{sym}"
    print(f"\n===== {label} | {args.episodes} 局 | 用时 {dt:.1f}s ({dt / args.episodes:.2f}s/局) =====")
    print(f"平均分: {scores.mean():.0f}   中位数: {np.median(scores):.0f}   最高: {scores.max()}")
    uniq, cnt = np.unique(tiles, return_counts=True)
    for tile, c in sorted(zip(uniq, cnt), reverse=True):
        print(f"  达到 {tile:5d}: {c / args.episodes * 100:5.1f}%")
    print(f"  >= 2048 比例: {np.mean(np.array(tiles) >= 2048) * 100:.1f}%")
    print(f"  >= 4096 比例: {np.mean(np.array(tiles) >= 4096) * 100:.1f}%")


if __name__ == "__main__":
    main()
