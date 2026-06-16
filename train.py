"""用 MaskablePPO 训练 2048 智能体。

为什么用 MaskablePPO（来自 sb3-contrib）：2048 里每一步往往有 1~2 个方向是非法的
（移动后棋盘不变），普通 PPO/DQN 会浪费大量样本去尝试非法动作。动作掩码让策略
只在合法动作上分配概率，训练效率显著更高。环境通过 `action_masks()` 暴露掩码。

观测为 (16,4,4) one-hot，MlpPolicy 会自动展平成 256 维。奖励用 VecNormalize 归一化
（原始奖励是单步合并分，量纲跨度大），观测本身是 0/1 不归一化。

用法示例：
  uv run python train.py --timesteps 2_000_000 --n-envs 16
  uv run tensorboard --logdir runs        # 另开终端看曲线
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from env2048.gym_env import Gym2048Env
from nets import Board2048CNN


def make_env_fn(reward_scale: float):
    def _init():
        return Gym2048Env(reward_scale=reward_scale)
    return _init


def build_vec_env(n_envs: int, seed: int, reward_scale: float):
    """构建并行向量环境。MaskablePPO 需要能在每个子环境上调用 action_masks()，
    SubprocVecEnv 通过 env_method 转发即可，这里用 DummyVecEnv（单进程）更省心，
    n_envs 较大时可换 SubprocVecEnv。"""
    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([make_env_fn(reward_scale) for _ in range(n_envs)])
    venv.seed(seed)
    venv = VecMonitor(venv)  # 记录 episode 累计 reward / 长度
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.999)
    return venv


class TileStatsCallback(BaseCallback):
    """把每局结束时的「游戏原始得分」和「最大方块」写入 TensorBoard。

    注意 ep_rew 是归一化/缩放后的奖励，不等于游戏分数；这里从 info 里取真实分数。
    """

    def __init__(self, window: int = 100):
        super().__init__()
        self.scores: list[int] = []
        self.max_tiles: list[int] = []
        self.window = window

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                # VecMonitor/VecNormalize 在 episode 结束时仍透传我们 env 的 info 字段
                self.scores.append(int(info.get("score", 0)))
                self.max_tiles.append(int(info.get("max_tile", 0)))
        if self.scores:
            recent_s = self.scores[-self.window:]
            recent_t = self.max_tiles[-self.window:]
            self.logger.record("game/score_mean", float(np.mean(recent_s)))
            self.logger.record("game/score_max", int(np.max(recent_s)))
            self.logger.record("game/max_tile_mean", float(np.mean(recent_t)))
            self.logger.record("game/max_tile_best", int(np.max(recent_t)))
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward-scale", type=float, default=1.0)
    p.add_argument("--policy", choices=["mlp", "cnn"], default="cnn",
                   help="cnn=棋盘专用卷积特征提取器（推荐）；mlp=展平全连接")
    p.add_argument("--device", default="cuda", help="cuda / cpu / auto")
    p.add_argument("--logdir", default="runs")
    p.add_argument("--save", default="models/maskppo_2048")
    p.add_argument("--load", default=None, help="从已有模型继续训练")
    args = p.parse_args()

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)

    venv = build_vec_env(args.n_envs, args.seed, args.reward_scale)

    if args.policy == "cnn":
        # 自定义 CNN 提特征，之后接一个小 MLP 头
        policy_kwargs = dict(
            features_extractor_class=Board2048CNN,
            features_extractor_kwargs=dict(features_dim=512),
            net_arch=[256],
        )
    else:
        policy_kwargs = dict(net_arch=[256, 256])
    if args.load:
        model = MaskablePPO.load(args.load, env=venv, device=args.device)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            venv,
            learning_rate=3e-4,
            n_steps=512,            # 每个 env 采样步数
            batch_size=2048,
            n_epochs=4,
            gamma=0.999,            # 2048 回合很长，折扣设高
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,          # 鼓励探索
            policy_kwargs=policy_kwargs,
            tensorboard_log=args.logdir,
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    ckpt = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path="models/checkpoints",
        name_prefix="maskppo_2048",
    )
    stats = TileStatsCallback()

    model.learn(
        total_timesteps=args.timesteps,
        callback=[ckpt, stats],
        progress_bar=True,
    )

    model.save(args.save)
    venv.save(args.save + "_vecnorm.pkl")  # 保存奖励归一化统计，评估时需要
    print(f"\n模型已保存到 {args.save}.zip")
    if stats.scores:
        print(f"最近 {stats.window} 局平均分 {np.mean(stats.scores[-stats.window:]):.0f}，"
              f"历史最大方块 {max(stats.max_tiles)}")


if __name__ == "__main__":
    main()
