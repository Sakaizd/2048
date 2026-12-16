"""2048 可视化 demo（pygame）—— 复用 env2048 的游戏逻辑，手动键盘游玩。

操作：
  方向键 / WASD  —— 上下左右移动
  R              —— 重新开始
  Esc / 关闭窗口 —— 退出

复用 env2048.game 里的核心逻辑，保证「人玩的规则」和「RL 训练的规则」完全一致。
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pygame

from env2048 import game

# ---- 布局参数 ----
SIZE = 4
TILE = 110          # 单格边长
GAP = 12            # 格间距
MARGIN = 16         # 棋盘外边距
HEADER = 96         # 顶部分数区高度
BOARD_PX = SIZE * TILE + (SIZE + 1) * GAP
WIDTH = BOARD_PX + 2 * MARGIN
HEIGHT = HEADER + BOARD_PX + MARGIN

# ---- 配色（仿经典 2048）----
C_BG = (250, 248, 239)
C_BOARD = (187, 173, 160)
C_EMPTY = (205, 193, 180)
C_TEXT_DARK = (119, 110, 101)
C_TEXT_LIGHT = (249, 246, 242)
TILE_COLORS = {
    0: (205, 193, 180), 2: (238, 228, 218), 4: (237, 224, 200),
    8: (242, 177, 121), 16: (245, 149, 99), 32: (246, 124, 95),
    64: (246, 94, 59), 128: (237, 207, 114), 256: (237, 204, 97),
    512: (237, 200, 80), 1024: (237, 197, 63), 2048: (237, 194, 46),
}
SUPER = (60, 58, 50)  # 超过 2048 的统一深色

# 键位 -> 动作
KEYMAP = {
    pygame.K_UP: game.UP, pygame.K_w: game.UP,
    pygame.K_DOWN: game.DOWN, pygame.K_s: game.DOWN,
    pygame.K_LEFT: game.LEFT, pygame.K_a: game.LEFT,
    pygame.K_RIGHT: game.RIGHT, pygame.K_d: game.RIGHT,
}


def tile_color(v: int) -> tuple[int, int, int]:
    return TILE_COLORS.get(v, SUPER)


def text_color(v: int) -> tuple[int, int, int]:
    return C_TEXT_DARK if v <= 4 else C_TEXT_LIGHT


def draw(screen, fonts, board, score, best, over):
    screen.fill(C_BG)
    big, mid, small = fonts

    # 顶部：标题 + 分数
    title = big.render("2048", True, C_TEXT_DARK)
    screen.blit(title, (MARGIN, 18))
    s1 = small.render(f"SCORE  {score}", True, C_TEXT_DARK)
    s2 = small.render(f"BEST  {best}", True, C_TEXT_DARK)
    screen.blit(s1, (WIDTH - MARGIN - s1.get_width(), 24))
    screen.blit(s2, (WIDTH - MARGIN - s2.get_width(), 52))

    # 棋盘底板
    board_rect = pygame.Rect(MARGIN, HEADER, BOARD_PX, BOARD_PX)
    pygame.draw.rect(screen, C_BOARD, board_rect, border_radius=8)

    for r in range(SIZE):
        for c in range(SIZE):
            v = int(board[r, c])
            x = MARGIN + GAP + c * (TILE + GAP)
            y = HEADER + GAP + r * (TILE + GAP)
            rect = pygame.Rect(x, y, TILE, TILE)
            pygame.draw.rect(screen, tile_color(v), rect, border_radius=6)
            if v:
                f = mid if v < 1000 else small
                label = f.render(str(v), True, text_color(v))
                screen.blit(label, label.get_rect(center=rect.center))

    if over:
        overlay = pygame.Surface((BOARD_PX, BOARD_PX), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 160))
        screen.blit(overlay, (MARGIN, HEADER))
        msg = big.render("Game Over", True, C_TEXT_DARK)
        tip = small.render("Press R to restart", True, C_TEXT_DARK)
        cx = MARGIN + BOARD_PX // 2
        screen.blit(msg, msg.get_rect(center=(cx, HEADER + BOARD_PX // 2 - 18)))
        screen.blit(tip, tip.get_rect(center=(cx, HEADER + BOARD_PX // 2 + 24)))

    pygame.display.flip()


def load_fonts() -> tuple[pygame.font.Font, pygame.font.Font, pygame.font.Font]:
    """Load UI fonts without hitting pygame 2.6's Windows registry SysFont bug."""
    sizes = (44, 36, 22)
    for candidate in (Path(r"C:\Windows\Fonts\arialbd.ttf"), Path(r"C:\Windows\Fonts\arial.ttf")):
        if candidate.exists():
            return tuple(pygame.font.Font(str(candidate), s) for s in sizes)
    try:
        return tuple(pygame.font.SysFont("arial", s, bold=True) for s in sizes)
    except TypeError:
        return tuple(pygame.font.Font(None, s) for s in sizes)


def main():
    rng = np.random.default_rng()
    pygame.init()
    pygame.display.set_caption("2048")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    fonts = load_fonts()

    board = game.new_board(rng)
    score = 0
    best = 0
    over = game.is_game_over(board)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    board = game.new_board(rng)
                    score = 0
                    over = game.is_game_over(board)
                elif not over and event.key in KEYMAP:
                    new_board, gain, changed = game.apply_move(board, KEYMAP[event.key])
                    if changed:
                        board = new_board
                        score += gain
                        best = max(best, score)
                        game.spawn_tile(board, rng)
                        over = game.is_game_over(board)

        draw(screen, fonts, board, score, best, over)
        clock.tick(60)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
