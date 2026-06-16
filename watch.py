"""在 pygame 窗口里实时观看 agent 玩 2048。

默认看最强的 expectimax + 启发式 agent；--depth 0 可退回纯策略网络。

用法：
  uv run python watch.py                       # 启发式 expectimax depth=2（最强）
  uv run python watch.py --depth 0             # 纯策略网络（看训练成果）
  uv run python watch.py --eval cnn --depth 2  # CNN value 当评估函数

操作：Esc / 关闭窗口退出；空格暂停/继续；R 立即重开一局。
复用 play.py 的渲染与 env2048 的规则，保证所见即所玩。
"""
from __future__ import annotations

import argparse
import time

import pygame

import play
import nets  # noqa: F401  确保加载 CNN 模型时 Board2048CNN 可被反序列化
import search
from env2048.gym_env import Gym2048Env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/maskppo_2048")
    p.add_argument("--depth", type=int, default=2, help="expectimax 前瞻步数；0=纯策略网络")
    p.add_argument("--eval", choices=["heuristic", "cnn"], default="heuristic")
    p.add_argument("--fps", type=float, default=4.0, help="每秒走几步")
    p.add_argument("--deterministic", action="store_true", help="纯策略时贪心选动作")
    args = p.parse_args()

    # 纯策略基线或 CNN 评估才需要加载网络；启发式搜索完全不依赖模型
    model = None
    if args.depth == 0 or args.eval == "cnn":
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.model, device="cpu")

    def make_ev():
        return search.BatchEvaluator(model) if args.eval == "cnn" else search.HeuristicEvaluator()

    env = Gym2048Env()

    pygame.init()
    pygame.display.set_caption("2048 — agent")
    screen = pygame.display.set_mode((play.WIDTH, play.HEIGHT))
    fonts = (
        pygame.font.SysFont("arial", 44, bold=True),
        pygame.font.SysFont("arial", 36, bold=True),
        pygame.font.SysFont("arial", 22, bold=True),
    )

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
            if args.depth == 0:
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
