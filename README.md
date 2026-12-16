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
  game.py          # 纯 numpy 的 2048 核心逻辑（移动/合并/计分/合法性）
  gym_env.py       # Gymnasium 环境封装（one-hot 观测、动作掩码）
  fast_env.py      # GPU 向量化 2048 引擎（16-bit 行查表 + D4 对称）
nets.py            # Board2048CNN（旧 PPO）与 AfterstateResNet（afterstate 价值网）
train_afterstate.py # Double Afterstate TD(0) 纯 RL 训练（推荐）
train.py           # MaskablePPO 训练（基线对照）
search.py          # Expectimax 搜索（afterstate / heuristic / cnn）
watch.py           # pygame 实时观战
play.py            # pygame 手动游玩
tests/
  test_game.py     # 核心逻辑测试
  test_fast_env.py # GPU 引擎与向量化 expectimax 一致性测试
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

### Double Afterstate TD(0)（推荐，纯 RL）

利用 2048 的 afterstate（移动后、出块前的确定性状态）结构，搭配 16-bit 查表 GPU 向量化环境与 8 重 D4 对称增广，仅用原始合并得分训练 [AfterstateResNet](nets.py)，不引入手工启发式特征或奖励塑形。

```powershell
# 开训（1600 万步，RTX 4070 Ti 约 17 分钟）
uv run python train_afterstate.py --steps 16_000_000 --eval-every 2_000_000

# 看训练曲线
uv run tensorboard --logdir runs
```

最优权重存到 `models/afterstate_2048_best.pt`。

### MaskablePPO（旧基线）

```powershell
uv run python train.py --timesteps 2_000_000 --n-envs 16
```

模型存到 `models/maskppo_2048.zip`，归一化统计存 `*_vecnorm.pkl`。

## 推理与搜索（expectimax）

[search.py](search.py) 支持三类评估器（`--eval afterstate|heuristic|cnn`）：

```powershell
# AfterstateResNet 纯贪心（无搜索，每步仅 4 次前向）
uv run python search.py --eval afterstate --depth 0 --episodes 30 --seed 0

# AfterstateResNet + GPU 向量化 1-ply expectimax（推荐）
uv run python search.py --eval afterstate --depth 1 --episodes 30 --seed 0

# 手工启发式基线对比
uv run python search.py --eval heuristic --depth 2 --episodes 30 --seed 0
```

**同种子对照（30 局，`--seed 0`）**：

| 方案 | 平均分 | 最高分 | >=2048 | >=4096 | 速度 |
|------|--------|--------|--------|--------|------|
| 旧 PPO 纯策略（`depth=0`） | 10399 | - | 0% | 0% | 2.2s/局 |
| 旧 PPO `expectimax + CNN`（`depth=2`，旧版无 Bellman 奖励） | 11367 | - | 3.3% | 0% | 21s/局 |
| 手工启发式 `expectimax`（`depth=2`） | 18014 | - | 23.3% | 0% | 16s/局 |
| **AfterstateResNet 纯 RL（`depth=0`，无搜索）** | **24576** | **52708** | **60.0%** | **13.3%** | **7.55s/局** |
| **AfterstateResNet 纯 RL + `expectimax depth=1`** | **46707** | **75932** | **96.7%** | **46.7%** | **19.42s/局** |

## 观看 agent 玩

```powershell
uv run python watch.py                                 # Afterstate RL + depth=1（默认）
uv run python watch.py --eval afterstate --depth 0     # Afterstate RL 无搜索贪心
uv run python watch.py --eval heuristic --depth 2      # 手工启发式对照
```

空格暂停，R 重开，Esc 退出。复用 demo 的渲染，所见即所玩。

## 关键设计要点

- **Afterstate TD(0)**：把 2048 拆成确定性移动和随机出块，在 afterstate 上用 Double-Q + Polyak 目标网络做精确 Bellman 备份，终局显式置 0。
- **固定奖励缩放与高折扣**：固定 `reward_scale=1e-3`、`gamma=0.9995`，避免在线归一化导致价值目标漂移。
- **8 重 D4 对称增广**：棋盘价值对旋转和翻转严格不变，训练采样时施加随机 D4 变换。
- **多尺度棋盘网络**：[AfterstateResNet](nets.py) 在首层融合 `1x4`（整行）、`4x1`（整列）和 `3x3` 卷积并接 4 个无 BatchNorm 残差块。
- **GPU 向量化环境与搜索**：[fast_env.py](env2048/fast_env.py) 用 65536 项行查表并行推进 512 路环境（约 2 万步/秒），[search.py](search.py) 批量展开 expectimax 树。
