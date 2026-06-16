"""游戏核心逻辑的正确性测试（仅依赖 numpy，可直接 python 运行）。"""
import numpy as np

from env2048 import game


def _b(rows):
    return np.array(rows, dtype=np.int32)


def test_merge_basic_left():
    board = _b([[2, 2, 0, 0],
                [4, 0, 4, 0],
                [0, 0, 0, 0],
                [2, 2, 2, 2]])
    new, score, changed = game.apply_move(board, game.LEFT)
    assert np.array_equal(new, _b([[4, 0, 0, 0],
                                   [8, 0, 0, 0],
                                   [0, 0, 0, 0],
                                   [4, 4, 0, 0]]))
    assert score == 4 + 8 + 4 + 4
    assert changed


def test_triple_merges_only_one_pair():
    # 2 2 2 -> 4 2，只合并最左一对
    board = _b([[2, 2, 2, 0]] + [[0, 0, 0, 0]] * 3)
    new, score, _ = game.apply_move(board, game.LEFT)
    assert np.array_equal(new[0], _b([4, 2, 0, 0]))
    assert score == 4


def test_directions():
    board = _b([[0, 0, 0, 2],
                [0, 0, 0, 2],
                [0, 0, 0, 0],
                [0, 0, 0, 0]])
    up, _, _ = game.apply_move(board, game.UP)
    assert up[0, 3] == 4 and up[1, 3] == 0
    down, _, _ = game.apply_move(board, game.DOWN)
    assert down[3, 3] == 4 and down[2, 3] == 0
    right, _, _ = game.apply_move(board, game.RIGHT)
    assert right[0, 3] == 2 and right[1, 3] == 2


def test_invalid_move_no_change():
    board = _b([[2, 4, 2, 4],
                [4, 2, 4, 2],
                [2, 4, 2, 4],
                [4, 2, 4, 2]])
    # 棋盘满且无相邻相等，向任意方向都不变
    for a in game.ACTIONS:
        _, _, changed = game.apply_move(board, a)
        assert not changed
    assert game.is_game_over(board)
    assert game.action_mask(board).sum() == 0


def test_game_not_over_with_merge_available():
    board = _b([[2, 2, 4, 8],
                [4, 8, 16, 32],
                [2, 4, 8, 16],
                [4, 8, 16, 32]])
    assert not game.is_game_over(board)


def test_spawn_and_new_board():
    rng = np.random.default_rng(0)
    board = game.new_board(rng)
    assert (board != 0).sum() == 2
    assert set(np.unique(board[board != 0])).issubset({2, 4})


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception:
            failed += 1
            print(f"[FAIL] {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
