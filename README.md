# 2048 强化学习

用强化学习训练智能体玩 2048。

## 环境状态

| 组件 | 状态 |
|------|------|
| GPU | RTX 4070 Ti / 12GB |
| 驱动 / CUDA | 支持到 CUDA 13.3，nvcc 13.2 已装 |
| PyTorch | **待安装**（见下） |

## 安装（uv 管理）

项目用 [uv](https://docs.astral.sh/uv/) 管理环境与依赖，Python 锁定 3.11。

```powershell
# 同步当前依赖（首次会自动下载 Python 3.11 + 建 .venv）
uv sync
```

demo 依赖（numpy / gymnasium / pygame）已在 pyproject 中。
训练阶段再加 PyTorch（GPU 版，CUDA 13 驱动可装 cu128 wheel，向下兼容）：

```powershell
uv add torch --index-url https://download.pytorch.org/whl/cu128
uv add stable-baselines3 tensorboard
# 验证 GPU 可见
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> PyTorch 自带 CUDA runtime，不依赖系统的 nvcc。

## 项目结构

```
env2048/
  game.py      # 纯 numpy 的 2048 核心逻辑（移动/合并/计分/合法性）
  gym_env.py   # Gymnasium 环境封装（one-hot 观测、动作掩码）
play.py        # pygame 可视化 demo（手动键盘游玩）
tests/
  test_game.py # 核心逻辑正确性测试
```

## 玩 demo

```powershell
uv run python play.py
```

操作：方向键 / WASD 移动，R 重开，Esc 退出。
人玩和 RL 训练共用 `env2048.game` 的同一套规则。

## 环境接口要点

- **观测**：`(16, 4, 4)` one-hot，通道 k = 数值 `2**k`（通道 0 = 空格）。
- **动作**：`Discrete(4)`，0=上 1=下 2=左 3=右。
- **奖励**：每步合并得分（标准 2048 计分），可用 `reward_scale` 缩放。
- **非法动作**：不改变棋盘的移动；`info['action_mask']` 给出合法动作，便于做动作屏蔽。
- **结束**：无任何合法动作时 `terminated=True`。

## 快速自测

```powershell
$env:PYTHONPATH = "C:\Codes\2048"
python tests/test_game.py
```

## 训练

用 **MaskablePPO**（sb3-contrib）。2048 每步常有方向非法，动作掩码让策略只在
合法动作上分配概率，效率远高于普通 PPO/DQN。环境通过 `action_masks()` 暴露掩码。

```powershell
# 开训（默认 200 万步 / 16 并行环境 / GPU）
uv run python train.py --timesteps 2_000_000 --n-envs 16

# 看训练曲线（另开一个终端）
uv run tensorboard --logdir runs
# 重点看 game/score_mean、game/max_tile_best
```

常用参数：`--timesteps`、`--n-envs`、`--device cuda|cpu`、`--load <模型>`（续训）。
模型存到 `models/maskppo_2048.zip`，归一化统计存 `*_vecnorm.pkl`。

## 推理时搜索（expectimax）

策略网络只做"一步直觉"。[search.py](search.py) 在推理时做 expectimax 前瞻
（Max 节点选方向 × Chance 节点对随机出块求期望），叶子用评估函数打分，
显著提升表现。叶子评估批量化（收集整层后一次性向量化/过 GPU）。

```powershell
# 启发式评估（推荐，最强）
uv run python search.py --eval heuristic --depth 2 --episodes 30
# 纯策略基线对比
uv run python search.py --depth 0 --episodes 30
```

**评估函数对比（30 局，同 seed）**：

| 方案 | 平均分 | ≥2048 | 速度 |
|------|--------|-------|------|
| 纯策略网络 | 10399 | 0% | 2.2s/局 |
| expectimax + CNN value | 11367 | 3.3% | 21s/局 |
| **expectimax + 启发式** | **18014** | **23.3%** | 16s/局 |

结论：**2048 搜索里评估函数质量 >> 神经网络**。经典启发式（空格/单调性/平滑度/
最大值）远胜 PPO 的 value head。瓶颈现在在 Python 递归遍历，depth≥3 需要性能优化
（numba / 限制 chance 分支）。

## 观看 agent 玩

```powershell
uv run python watch.py                # 最强：启发式 expectimax depth=2
uv run python watch.py --depth 0      # 纯策略网络（看训练成果）
```

空格暂停，R 重开，Esc 退出。复用 demo 的渲染，所见即所玩。

## 关键设计要点

- **动作掩码**：避免策略浪费样本在非法动作上（最重要）。
- **观测编码**：one-hot `(16,4,4)` 远好于喂原始数值。
- **奖励**：单步合并分，用 `VecNormalize(norm_reward)` 归一化以稳定 PPO。
- **高折扣** `gamma=0.999`：2048 回合很长，需要看到远期收益。
- **网络**：棋盘专用小 CNN（[nets.py](nets.py)）远胜 MLP（1024→2048 的关键）。
- **推理搜索**：expectimax + 启发式评估，平均分再翻倍。
