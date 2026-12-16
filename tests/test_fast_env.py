"""Verify GPU/CPU Fast2048Engine matches env2048.game bit-for-bit."""
import numpy as np
import torch

from env2048 import game
from env2048.fast_env import Fast2048Engine, board_to_exp, exp_to_board


def test_all_moves_match_reference():
    rng = np.random.default_rng(42)
    exps = rng.integers(0, 12, size=(1000, 4, 4), dtype=np.uint8)
    # Increase sparsity on half the boards to cover typical game states.
    mask = rng.random((500, 4, 4)) < 0.4
    exps[:500][mask] = 0
    raw_boards = exp_to_board(exps)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = Fast2048Engine(device=device)
    t_exps = torch.from_numpy(exps).to(device)
    afters, rews, legal = engine.all_moves(t_exps)

    afters_np = exp_to_board(afters.cpu().numpy())
    rews_np = rews.cpu().numpy()
    legal_np = legal.cpu().numpy()

    for i in range(len(raw_boards)):
        for a in game.ACTIONS:
            ref_b, ref_s, ref_c = game.apply_move(raw_boards[i], a)
            assert np.array_equal(afters_np[i, a], ref_b), f"Board mismatch at {i}, action {a}"
            assert int(rews_np[i, a]) == ref_s, f"Score mismatch at {i}, action {a}"
            assert bool(legal_np[i, a]) == ref_c, f"Legal mismatch at {i}, action {a}"


def test_d4_symmetry_preserves_multiset_and_structure():
    engine = Fast2048Engine(device="cpu")
    b = torch.arange(16, dtype=torch.uint8).reshape(1, 4, 4)
    all8 = engine.all_d4(b)[0]
    assert all8.shape == (8, 4, 4)
    # All 8 orientations must be distinct on a board with 16 unique values.
    uniq = {tuple(x.reshape(-1).tolist()) for x in all8}
    assert len(uniq) == 8


def test_spawn_and_roundtrip():
    raw = np.array(
        [[0, 2, 4, 8], [16, 32, 64, 128], [256, 512, 1024, 2048], [4096, 8192, 16384, 32768]],
        dtype=np.int32,
    )
    assert np.array_equal(exp_to_board(board_to_exp(raw)), raw)

    engine = Fast2048Engine(device="cpu")
    boards = engine.reset_boards(100)
    nz = (boards > 0).reshape(100, 16).sum(dim=1)
    assert torch.all(nz == 2)
    vals = boards[boards > 0]
    assert torch.all((vals == 1) | (vals == 2))


def test_vectorized_expectimax_matches_recursive():
    import search
    from nets import AfterstateResNet

    torch.manual_seed(0)
    net = AfterstateResNet(channels=16, num_blocks=1).eval()

    agent = search.AfterstateAgent.__new__(search.AfterstateAgent)
    agent.device = torch.device("cpu")
    agent.use_amp = False
    agent.amp_dtype = torch.float32
    agent.d4_avg = False
    agent.chunk_size = 4096
    agent.gamma = 0.999
    agent.reward_scale = 1e-3
    agent.net = net
    agent.engine = Fast2048Engine(device="cpu")

    def eval_single(b: np.ndarray) -> float:
        t = torch.from_numpy(board_to_exp(b)).unsqueeze(0)
        with torch.no_grad():
            return float(net.forward_exp(t).item())

    def ref_max(b: np.ndarray, rem_chance: int) -> float:
        legal = game.legal_actions(b)
        if not legal:
            return 0.0
        best = -1e18
        for a in legal:
            nb, gain, _ = game.apply_move(b, a)
            r = gain * agent.reward_scale
            if rem_chance <= 0:
                val = r + agent.gamma * eval_single(nb)
            else:
                val = r + agent.gamma * ref_chance(nb, rem_chance - 1)
            best = max(best, val)
        return best

    def ref_chance(nb: np.ndarray, rem_chance_after: int) -> float:
        empties = np.argwhere(nb == 0)
        if len(empties) == 0:
            return ref_max(nb, rem_chance_after)
        acc = 0.0
        for r_idx, c_idx in empties:
            for tile, prob in ((2, 0.9), (4, 0.1)):
                b2 = nb.copy()
                b2[r_idx, c_idx] = tile
                acc += prob * ref_max(b2, rem_chance_after)
        return acc / len(empties)

    board = np.array(
        [[2, 4, 8, 16], [32, 64, 128, 256], [4, 2, 0, 8], [0, 2, 4, 0]],
        dtype=np.int32,
    )
    for depth in (0, 1, 2):
        # Compare vectorized root Q-values against brute-force recursion.
        exp = torch.from_numpy(board_to_exp(board)).unsqueeze(0)
        afters, rews, legal = agent.engine.all_moves(exp)
        legal_actions = legal[0].nonzero(as_tuple=False).squeeze(-1)
        legal_afters = afters[0, legal_actions]
        legal_rews = rews[0, legal_actions] * agent.reward_scale
        if depth == 0:
            v_after = agent._eval_afterstates(legal_afters)
        else:
            cs, cp, cw = agent._expand_chance(legal_afters)
            cv = agent._max_state_values(cs, depth - 1)
            v_after = torch.zeros(legal_afters.shape[0])
            v_after.index_add_(0, cp, cw * cv)
        vec_qs = (legal_rews + agent.gamma * v_after).tolist()

        for act, vq in zip(legal_actions.tolist(), vec_qs):
            nb, gain, _ = game.apply_move(board, act)
            r = gain * agent.reward_scale
            ref_v = eval_single(nb) if depth == 0 else ref_chance(nb, depth - 1)
            ref_q = r + agent.gamma * ref_v
            assert abs(vq - ref_q) < 1e-4, f"depth={depth} act={act}: vec={vq} ref={ref_q}"


if __name__ == "__main__":
    test_all_moves_match_reference()
    test_d4_symmetry_preserves_multiset_and_structure()
    test_spawn_and_roundtrip()
    test_vectorized_expectimax_matches_recursive()
    print("All fast_env tests passed!")
