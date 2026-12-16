"""在 pygame 窗口里实时观看 agent 玩 2048。

默认使用纯 RL 训练的 AfterstateResNet（afterstate + expectimax depth=1）；
可切换 --depth 0（无搜索贪心）或 --eval heuristic / --eval cnn 对比。

用法：
  uv run python watch.py                                 # Afterstate RL + depth=1（默认）
  uv run python watch.py --eval afterstate --depth 0     # Afterstate RL 纯贪心（无搜索）
  uv run python watch.py --eval heuristic --depth 2      # 手工启发式 expectimax
  uv run python watch.py --eval cnn --depth 0            # 旧版 PPO 纯策略网络

操作：Esc / 关闭窗口退出；空格暂停/继续；R 立即重开一局。
复用 play.py 的渲染与 env2048 的规则，保证所见即所玩。
"""
from __future__ import annotations

import argparse
import time

import pygame

import nets  # noqa: F401  确保加载旧 PPO 模型时 Board2048CNN 可被反序列化
import play
import search
from env2048.gym_env import Gym2048Env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", choices=["afterstate", "heuristic", "cnn"], default="afterstate")
    p.add_argument("--model", default=None)
    p.add_argument("--depth", type=int, default=1, help="expectimax 前瞻层数；0=无搜索")
    p.add_argument("--d4-avg", action="store_true", help="afterstate 模式下启用 8 重 D4 对称平均")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fps", type=float, default=6.0, help="每秒走几步")
    p.add_argument("--deterministic", action="store_true", help="旧 PPO 纯策略时贪心选动作")
    args = p.parse_args()

    model = None
    afterstate_agent = None
    rew_std = 1.0
    gamma = 0.999

    if args.eval == "afterstate":
        ckpt = args.model or "models/afterstate_2048_best.pt"
        afterstate_agent = search.AfterstateAgent(ckpt, device=args.device, d4_avg=args.d4_avg)
    elif args.eval == "cnn" or args.depth == 0:
        from sb3_contrib import MaskablePPO

        ckpt = args.model or "models/maskppo_2048"
        model = MaskablePPO.load(ckpt, device="cpu")
        rew_std = search.load_ppo_vecnorm_std(ckpt)
        gamma = float(model.gamma)

    def make_ev():
        if args.eval == "cnn":
            return search.BatchEvaluator(model, rew_std=rew_std, gamma=gamma)
        return search.HeuristicEvaluator()

    env = Gym2048Env()

    pygame.init()
    pygame.display.set_caption(f"2048 — {args.eval} (depth={args.depth})")
    screen = pygame.display.set_mode((play.WIDTH, play.HEIGHT))
    fonts = play.load_fonts()

    obs, info = env.reset()
    best = 0
    paused = False
    last_step = 0.0
    interval = 1.0 / max(args.fps, 0.1)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    obs, info = env.reset()

        over = play.game.is_game_over(env.board)
        now = time.time()
        if not paused and not over and now - last_step >= interval:
            if args.eval == "afterstate":
                action = afterstate_agent.select_action(env.board, depth=args.depth)
            elif args.depth == 0:
                mask = env.action_masks()
                a, _ = model.predict(obs, action_masks=mask, deterministic=args.deterministic)
                action = int(a)
            else:
                action = search.expectimax_action(env.board, make_ev(), args.depth)
            obs, _, terminated, truncated, info = env.step(action)
            best = max(best, env.score)
            last_step = now

        play.draw(screen, fonts, env.board, env.score, best, over)
        pygame.time.delay(16)

    pygame.quit()


if __name__ == "__main__":
    main()
