"""Train a pure-RL Deep Afterstate Value Network for 2048 using Double Afterstate TD(0).

No hand-crafted heuristic features or reward shaping are used: the network learns
solely from standard 2048 merge scores via Bellman backups on afterstates, combined
with GPU-vectorized environments and 8-fold D4 board symmetry augmentation.

Usage:
  uv run python train_afterstate.py --steps 40_000_000
  uv run tensorboard --logdir runs
"""
from __future__ import annotations

import argparse
import copy
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from env2048.fast_env import Fast2048Engine
from nets import AfterstateResNet


class AfterstateReplayBuffer:
    """Compact GPU ring buffer storing uint8 (afterstate, next_state) pairs."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.afters = torch.empty((capacity, 4, 4), dtype=torch.uint8, device=device)
        self.nexts = torch.empty((capacity, 4, 4), dtype=torch.uint8, device=device)
        self.ptr = 0
        self.size = 0

    def push(self, afters: torch.Tensor, nexts: torch.Tensor) -> None:
        n = afters.shape[0]
        end = self.ptr + n
        if end <= self.capacity:
            self.afters[self.ptr:end] = afters
            self.nexts[self.ptr:end] = nexts
        else:
            first = self.capacity - self.ptr
            self.afters[self.ptr:] = afters[:first]
            self.nexts[self.ptr:] = nexts[:first]
            rem = n - first
            self.afters[:rem] = afters[first:]
            self.nexts[:rem] = nexts[first:]
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.afters[idx], self.nexts[idx]


@torch.no_grad()
def evaluate_greedy(
    net: AfterstateResNet,
    engine: Fast2048Engine,
    n_games: int,
    gamma: float,
    reward_scale: float,
    use_amp: bool,
) -> dict[str, float]:
    """Run n_games full greedy episodes in parallel on GPU (0-ply, no search tree)."""
    net.eval()
    boards = engine.reset_boards(n_games)
    scores = torch.zeros(n_games, device=engine.device, dtype=torch.float32)
    alive = torch.ones(n_games, device=engine.device, dtype=torch.bool)
    final_scores = torch.zeros(n_games, device=engine.device, dtype=torch.float32)
    final_max_exp = torch.zeros(n_games, device=engine.device, dtype=torch.int64)

    amp_dtype = torch.bfloat16 if engine.device.type == "cuda" else torch.float32
    rows_all = torch.arange(n_games, device=engine.device)
    while alive.any():
        # Keep batch size fixed at n_games so cuDNN benchmark never re-tunes for shrinking m.
        afters, rews, legal = engine.all_moves(boards)
        has_legal = legal.any(dim=1)
        newly_done = alive & ~has_legal

        if newly_done.any():
            final_scores[newly_done] = scores[newly_done]
            final_max_exp[newly_done] = boards[newly_done].reshape(-1, 16).max(dim=1).values.to(torch.int64)
            alive[newly_done] = False

        if not alive.any():
            break

        with torch.amp.autocast(engine.device.type, enabled=use_amp, dtype=amp_dtype):
            v = net.forward_exp(afters.reshape(n_games * 4, 4, 4)).reshape(n_games, 4)
        q = rews * reward_scale + gamma * v.float()
        q.masked_fill_(~legal, -1e9)
        act = q.argmax(dim=1)

        chosen_after = afters[rows_all, act]
        next_boards = engine.spawn_tiles(chosen_after.clone())
        scores = torch.where(alive, scores + rews[rows_all, act], scores)
        boards = torch.where(alive[:, None, None], next_boards, boards)

    net.train()
    sc_np = final_scores.cpu().numpy()
    tiles_np = (1 << final_max_exp.cpu().numpy())
    return {
        "score_mean": float(sc_np.mean()),
        "score_median": float(np.median(sc_np)),
        "score_max": float(sc_np.max()),
        "max_tile_best": int(tiles_np.max()),
        "rate_1024": float(np.mean(tiles_np >= 1024)),
        "rate_2048": float(np.mean(tiles_np >= 2048)),
        "rate_4096": float(np.mean(tiles_np >= 4096)),
    }


def make_env_eps_template(n_envs: int, device: torch.device) -> torch.Tensor:
    """Normalized [0, 1] per-env exploration template: 50% pure greedy, 50% log-spaced.

    2048 already has strong stochastic exploration from tile spawns, so keeping half
    the environments pure greedy lets trajectories reach deep 2048/4096 endgames.
    """
    n_greedy = n_envs // 2
    n_exp = n_envs - n_greedy
    tmpl = torch.zeros(n_envs, device=device, dtype=torch.float32)
    if n_exp > 0:
        tmpl[n_greedy:] = torch.logspace(-1.5, 0.0, steps=n_exp, device=device)
    return tmpl


def save_checkpoint(
    path: Path,
    net: AfterstateResNet,
    gamma: float,
    reward_scale: float,
    total_steps: int,
    eval_stats: dict[str, float] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "channels": net.channels,
            "num_blocks": net.num_blocks,
            "num_channels": net.num_channels,
            "gamma": gamma,
            "reward_scale": reward_scale,
            "total_steps": total_steps,
            "eval_stats": eval_stats or {},
        },
        path,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=16_000_000, help="Total environment transitions")
    p.add_argument("--n-envs", type=int, default=512, help="Parallel GPU environments")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--updates-per-step", type=int, default=1, help="Gradient updates per env batch step")
    p.add_argument("--buffer-size", type=int, default=524_288)
    p.add_argument("--warmup-steps", type=int, default=50_000)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--gamma", type=float, default=0.9995)
    p.add_argument("--reward-scale", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.005, help="Polyak target update rate")
    p.add_argument("--eps-start", type=float, default=0.03)
    p.add_argument("--eps-end", type=float, default=0.005)
    p.add_argument("--eval-every", type=int, default=2_000_000)
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--logdir", default="runs/AfterstateTD")
    p.add_argument("--save", default="models/afterstate_2048.pt")
    p.add_argument("--load", default=None, help="Resume weights from existing checkpoint")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    engine = Fast2048Engine(device=device)
    online_net = AfterstateResNet(channels=args.channels, num_blocks=args.blocks).to(device)
    if args.load:
        ckpt = torch.load(args.load, map_location=device, weights_only=True)
        online_net.load_state_dict(ckpt["state_dict"])
    target_net = copy.deepcopy(online_net).to(device)
    target_net.eval()
    online_params = list(online_net.parameters())
    target_params = list(target_net.parameters())

    optimizer = torch.optim.AdamW(online_params, lr=args.lr, weight_decay=1e-5)
    total_outer_iters = max(args.steps // args.n_envs, 1)
    total_grad_steps = max((args.steps - args.warmup_steps) // args.n_envs * args.updates_per_step, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_grad_steps, eta_min=args.lr_min
    )

    buf = AfterstateReplayBuffer(args.buffer_size, device=device)
    writer = SummaryWriter(log_dir=args.logdir)

    boards = engine.reset_boards(args.n_envs)
    afters, rews, legal = engine.all_moves(boards)
    scores = torch.zeros(args.n_envs, device=device, dtype=torch.float32)
    env_rows = torch.arange(args.n_envs, device=device)
    batch_rows = torch.arange(args.batch_size, device=device)
    eps_tmpl = make_env_eps_template(args.n_envs, device)

    recent_scores: deque[float] = deque(maxlen=200)
    recent_tiles: deque[int] = deque(maxlen=200)
    best_eval_score = -1.0
    env_steps = 0
    grad_steps = 0
    next_eval_at = args.eval_every
    t0 = time.time()
    last_log_t = t0
    last_log_steps = 0
    running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    running_loss_cnt = 0

    n_params = sum(param.numel() for param in online_params)
    print(
        f"AfterstateResNet ({n_params/1e6:.2f}M params) on {device} | "
        f"n_envs={args.n_envs}, steps={args.steps:,}, gamma={args.gamma}, scale={args.reward_scale}",
        flush=True,
    )

    for it in range(1, total_outer_iters + 1):
        frac = min(env_steps / max(args.steps, 1), 1.0)
        eps_max = args.eps_start + (args.eps_end - args.eps_start) * frac
        env_eps = eps_tmpl * eps_max

        # 1. Select actions for all parallel environments
        with torch.no_grad():
            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                v_all = online_net.forward_exp(afters.reshape(args.n_envs * 4, 4, 4)).reshape(args.n_envs, 4)
            q_all = rews * args.reward_scale + args.gamma * v_all.float()
            q_all.masked_fill_(~legal, -1e9)
            actions = q_all.argmax(dim=1)

            explore = torch.rand(args.n_envs, device=device) < env_eps
            if explore.any():
                rand_u = torch.rand((args.n_envs, 4), device=device)
                rand_u.masked_fill_(~legal, -1.0)
                rand_act = rand_u.argmax(dim=1)
                actions = torch.where(explore, rand_act, actions)

        chosen_after = afters[env_rows, actions]
        chosen_rew = rews[env_rows, actions]
        scores += chosen_rew

        # 2. Spawn random tile and store (afterstate, next_state) transition
        next_boards = engine.spawn_tiles(chosen_after.clone())
        buf.push(chosen_after, next_boards)
        env_steps += args.n_envs

        # 3. Compute next-step moves and reset finished episodes
        next_afters, next_rews, next_legal = engine.all_moves(next_boards)
        done = ~next_legal.any(dim=1)
        if done.any():
            done_idx = done.nonzero(as_tuple=False).squeeze(-1)
            done_scores = scores[done_idx].cpu().tolist()
            done_exps = next_boards[done_idx].reshape(-1, 16).max(dim=1).values.cpu().tolist()
            for sc, ex in zip(done_scores, done_exps):
                recent_scores.append(sc)
                recent_tiles.append(1 << int(ex))

            fresh = engine.reset_boards(done_idx.shape[0])
            next_boards[done_idx] = fresh
            scores[done_idx] = 0.0
            fa, fr, fl = engine.all_moves(fresh)
            next_afters[done_idx] = fa
            next_rews[done_idx] = fr
            next_legal[done_idx] = fl

        boards = next_boards
        afters, rews, legal = next_afters, next_rews, next_legal

        # 4. Double Afterstate TD(0) updates with 8-fold D4 symmetry augmentation
        if env_steps >= args.warmup_steps and buf.size >= args.batch_size:
            for _ in range(args.updates_per_step):
                s_after, s_next = buf.sample(args.batch_size)
                s_after_aug = engine.random_d4(s_after)
                s_next_aug = engine.random_d4(s_next)

                with torch.no_grad():
                    na, nr, nl = engine.all_moves(s_next_aug)
                    has_legal = nl.any(dim=1)
                    with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                        v_on = online_net.forward_exp(na.reshape(args.batch_size * 4, 4, 4)).reshape(args.batch_size, 4)
                    q_on = nr * args.reward_scale + args.gamma * v_on.float()
                    q_on.masked_fill_(~nl, -1e9)
                    best_a = q_on.argmax(dim=1)
                    best_after = na[batch_rows, best_a]
                    best_rew = nr[batch_rows, best_a]

                    with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                        v_tgt = target_net.forward_exp(best_after)
                    v_tgt = v_tgt.float().clamp_min(0.0)
                    target = torch.where(
                        has_legal,
                        best_rew * args.reward_scale + args.gamma * v_tgt,
                        torch.zeros_like(best_rew),
                    )

                with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                    pred = online_net.forward_exp(s_after_aug)
                loss = F.mse_loss(pred.float(), target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online_params, 5.0)
                optimizer.step()
                scheduler.step()

                # Fused Polyak soft target update
                with torch.no_grad():
                    torch._foreach_lerp_(target_params, online_params, args.tau)

                running_loss_t += loss.detach()
                running_loss_cnt += 1
                grad_steps += 1

        # 5. Periodic console & TensorBoard logging
        now = time.time()
        if now - last_log_t >= 10.0 or it == total_outer_iters:
            sps = (env_steps - last_log_steps) / max(now - last_log_t, 1e-6)
            mean_loss = float(running_loss_t.item()) / max(running_loss_cnt, 1)
            sc_mean = float(np.mean(recent_scores)) if recent_scores else 0.0
            r2048 = float(np.mean([t >= 2048 for t in recent_tiles])) * 100.0 if recent_tiles else 0.0
            best_t = max(recent_tiles) if recent_tiles else 0
            lr_now = optimizer.param_groups[0]["lr"]

            writer.add_scalar("train/td_loss", mean_loss, env_steps)
            writer.add_scalar("train/lr", lr_now, env_steps)
            writer.add_scalar("train/sps", sps, env_steps)
            if recent_scores:
                writer.add_scalar("game/score_mean", sc_mean, env_steps)
                writer.add_scalar("game/rate_2048", r2048 / 100.0, env_steps)
                writer.add_scalar("game/max_tile_best", best_t, env_steps)

            print(
                f"[{now - t0:6.1f}s] step={env_steps:10,d} ({sps:8.0f} sps) | "
                f"loss={mean_loss:.4f} | rollout_score={sc_mean:7.0f} "
                f">=2048={r2048:5.1f}% best={best_t:5d} | lr={lr_now:.2e}",
                flush=True,
            )
            last_log_t = now
            last_log_steps = env_steps
            running_loss_t.zero_()
            running_loss_cnt = 0

        # 6. Periodic pure-greedy GPU evaluation & best checkpoint saving
        if env_steps >= next_eval_at or it == total_outer_iters:
            ev = evaluate_greedy(
                online_net, engine, args.eval_games, args.gamma, args.reward_scale, use_amp
            )
            writer.add_scalar("eval/score_mean", ev["score_mean"], env_steps)
            writer.add_scalar("eval/rate_1024", ev["rate_1024"], env_steps)
            writer.add_scalar("eval/rate_2048", ev["rate_2048"], env_steps)
            writer.add_scalar("eval/rate_4096", ev["rate_4096"], env_steps)
            writer.add_scalar("eval/max_tile_best", ev["max_tile_best"], env_steps)

            print(
                f"  >>> EVAL ({args.eval_games} greedy games, 0-ply): "
                f"mean={ev['score_mean']:.0f} median={ev['score_median']:.0f} max={ev['score_max']:.0f} | "
                f">=1024={ev['rate_1024']*100:.1f}% >=2048={ev['rate_2048']*100:.1f}% "
                f">=4096={ev['rate_4096']*100:.1f}% best={ev['max_tile_best']}",
                flush=True,
            )

            save_path = Path(args.save)
            save_checkpoint(save_path, online_net, args.gamma, args.reward_scale, env_steps, ev)
            if ev["score_mean"] > best_eval_score:
                best_eval_score = ev["score_mean"]
                best_path = save_path.with_name(save_path.stem + "_best" + save_path.suffix)
                save_checkpoint(best_path, online_net, args.gamma, args.reward_scale, env_steps, ev)

            next_eval_at += args.eval_every

    writer.close()
    print(f"Done in {time.time() - t0:.1f}s. Best 0-ply greedy eval mean score: {best_eval_score:.0f}")


if __name__ == "__main__":
    main()
