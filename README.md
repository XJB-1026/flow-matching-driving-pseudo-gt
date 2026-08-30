# Flow Matching Driving Lab

> 个人自动驾驶规划项目：从多模态控制 Anchor、条件 Flow Matching 到经过独立安全门禁的 pseudo-GT 轨迹闭环。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://github.com/XJB-1026/flow-matching-driving-pseudo-gt/actions/workflows/ci.yml/badge.svg)](https://github.com/XJB-1026/flow-matching-driving-pseudo-gt/actions/workflows/ci.yml)

作者：[@XJB-1026](https://github.com/XJB-1026)｜北京理工大学车辆工程硕士在读

这是一个可以在 **CPU 上运行**、逐层检查张量、运行自动测试并生成轨迹图的完整个人实践项目。目标不是包装生产级自动驾驶系统，而是用一套透明、可验证的代码串起以下链路：

```text
Ego / Neighbors / Map
        ↓
独立场景编码
        ↓
ControlAnchorNet 生成 A 条初始控制候选
        ↓
Best-of-A Anchor Loss
        ↓
Conditional Vector Field 学习修正方向
        ↓
Euler 积分：Anchor → 更像演示数据的控制序列
        ↓
Bicycle Model：控制序列 → 车辆轨迹
        ↓
Top-K + 重采样 + 规则检查 + 最终选择 / fallback
```

## 项目亮点

- 从场景编码、多模态 Anchor、条件向量场、Euler 积分到运动学 rollout 的端到端实现。
- 使用 ego query 对周车与多车道 token 做风险感知 Cross-Attention，并保留可解释的注意力诊断。
- 将碰撞、冲突区、红灯、越界、曲率、jerk 与动力学一致性作为不可被软奖励抵消的 hard gates。
- 在没有高质量 ego 专家 GT 时，提供多意图 teacher 候选、独立 validator、版本化 JSONL、数据血缘与 student loader。
- 默认保持原训练路径不变；pseudo-GT 链路必须显式开启，并对未来信息泄漏和传感器不一致做断言。
- 配套中文讲义、最小演示、消融脚本与自动测试，适合学习、复现和面试展示。

### pseudo-GT 数据流

```text
Toy world state（当前）/ real-log adapter（待接入）
        ↓
ScenarioAdapter + counterfactual eligibility
        ↓
KinematicSearchTeacher：多意图、多 seed、K 条候选
        ↓
Independent PseudoGTValidator：hard gates + soft quality
        ↓
Versioned JSONL：轨迹、控制、质量、不确定度、失败原因、血缘
        ↓
PseudoGTStudentDataset → 现有 Anchor + Flow imitation learning
        ↓
ClosedLoopRelabelingHook：记录 student 偏移/失败状态，等待外部闭环执行器聚合
```

## 重要说明

我从一个最小训练脚本给出的训练与调用接口出发，对其中未提供的 `ToyDataset`、`DIPPModel`、`ControlAnchorNet`、`ConditionalControlVectorField` 和 `FlowCandidatePlanner` 做了透明的教学型重构。因此，本项目分成两部分：

1. **严格复现参考脚本中可见的部分**：Best-of-A、线性 Rectified Flow bridge、目标速度 `x1-x0`、Euler 积分、Bicycle Model、ADE 评估。
2. **对缺失模块进行透明的教学型重构**：所有结构都可读、可打印、可测试，但不声称这是任何生产系统的唯一真实实现。

最小参考脚本只用于本地接口核对。由于其公开授权范围未知，公共仓库不分发该文件；README、源码和测试均可独立运行。

---

## 1. 环境安装

### Windows PowerShell

```powershell
git clone https://github.com/XJB-1026/flow-matching-driving-pseudo-gt.git
cd flow-matching-driving-pseudo-gt
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Conda

CPU 教学环境：

```bash
conda env create -f environment.yml
conda activate flow-driving-tutorial
```

Windows + NVIDIA GPU 环境（Conda prefix 和全部依赖实际落在 D 盘）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_conda_gpu.ps1
```

默认位置是 `D:\conda-envs\flow-matching-driving-pseudo-gt`。脚本使用
`environment-gpu.yml` 安装 PyTorch 2.11 + CUDA 12.8，并同时验证 NumPy
矩阵乘法、CUDA kernel 与真实设备名称。RTX 50 系列环境固定使用 OpenBLAS，
避免 Windows 下 PyTorch wheel 与 NumPy 同时加载不兼容 MKL runtime。

验证环境：

```bash
pytest -q
```

---

## 2. 最推荐的学习顺序

不要直接从训练脚本开始。按下面顺序运行：

```bash
python demos/01_inspect_sample.py
python demos/02_trace_tensor_shapes.py
python demos/03_anchor_best_of_a.py
python demos/04_flow_bridge.py
python demos/05_euler_integration.py
python demos/06_rule_loss_unit_test.py
python demos/07_small_overfit.py
```

### 每一步解决什么问题？

| 步骤 | 你要真正理解的内容 |
|---|---|
| 01 | 一个场景样本里到底有哪些数组、每个维度代表什么 |
| 02 | Ego / Agent / Map 如何变成场景条件，Anchor 和向量场的输入输出维度 |
| 03 | 为什么用 Best-of-A，为什么不是所有 Anchor 都拟合同一条 GT |
| 04 | `x0、x_t、x1、target_velocity` 分别是什么 |
| 05 | 向量场如何通过 Euler 数值积分一步步推样本 |
| 06 | 红灯 ReLU Loss 为什么安全为 0、违规为正，并且梯度方向正确 |
| 07 | 用 12 个样本过拟合，判断系统实现是否真的能学 |

对应讲义位于 `docs/`。

### 无高质量 ego 专家 GT 的 pseudo-GT 纵向切片

仓库现在提供一条默认关闭的实验链路：多意图 fixture teacher 生成候选，独立 hard-gate validator 验收，写出带版本和血缘的 JSONL，再以原六元组 Dataset 接口训练 student。当前能力只适用于合成 vector/world-state 和非反应式固定未来，不是完整闭环仿真，也没有接入 SAC。

```powershell
python generate_pseudo_gt.py --size 64 --candidates 8 --output outputs/pseudo_gt/train.jsonl --overwrite --smoke-load --require-accepted
python train.py --pseudo-gt-manifest outputs/pseudo_gt/train.jsonl --output-dir outputs/pseudo_gt/student
```

完整设计、审计结论和能力边界见 [`docs/11_pseudo_gt_closed_loop.md`](docs/11_pseudo_gt_closed_loop.md)。

---

## 3. 快速训练完整模型

先运行一个较快版本：

```bash
python train.py \
  --epochs 5 \
  --train-size 128 \
  --val-size 32 \
  --batch-size 16 \
  --output-dir outputs/quick_run
```

Windows 单行命令：

```powershell
python train.py --epochs 5 --train-size 128 --val-size 32 --batch-size 16 --output-dir outputs/quick_run
```

更完整的 CPU 实验：

```bash
python train.py --epochs 20 --train-size 512 --val-size 128 --output-dir outputs/full_run
```

训练后会生成：

```text
outputs/quick_run/
├── config.json
├── metrics.csv
├── training_curves.png
├── validation_epoch_001.png
├── ...
└── checkpoints/
    ├── best.pt
    └── last.pt
```

评估：

```bash
python evaluate.py \
  --checkpoint outputs/quick_run/checkpoints/best.pt \
  --output outputs/quick_run/test_scene.png
```

### 最新模型：自动训练、复评与可视化

下面的单条命令会自动训练 3 个 paired seeds 的 compact baseline 与
full-budget model，共 6 个模型；训练结束后继续在同一未见测试集上复评，并生成
训练动态、指标对比、同场景轨迹对比、模型卡、运行血缘和精选 checkpoint：

```powershell
conda run --no-capture-output --prefix D:\conda-envs\flow-matching-driving-pseudo-gt `
  python -u run_model_scaling_study.py --device cuda
```

本次实跑把 compact 配置（72,579 参数、128 个训练场景、6 epochs）与当前
full-budget 配置（269,731 参数、512 个训练场景、20 epochs）对比。所有模型在
固定的 256 场景测试集上复评，表中为 3 seeds 的 mean；这是一组**模型代际与
训练预算对比**，不是把收益归因于某一个超参数的单变量消融。

| 指标 | Compact baseline | Latest full-budget | 变化 |
|---|---:|---:|---:|
| Final ADE | 1.2141 m | 0.6015 m | **降低 50.45%** |
| 候选可行率 | 57.94% | 68.23% | **提高 10.29 pp** |
| 平均碰撞成本 | 0.4069 | 0.2190 | **降低 46.17%** |
| 平均红灯成本 | 2.7846 | 0.0312 | **降低 98.88%** |
| Min-candidate ADE | 0.3698 m | 0.2884 m | **降低 22.02%** |
| 平均冲突成本 | 0.0834 | 0.0855 | 退化 2.45% |
| 紧急停车率 | 2.60% | 15.62% | 退化 13.02 pp |
| Oracle selected-unsafe | 0.00% | 0.00% | 持平 |

![三 seed 模型代际指标对比](artifacts/latest/figures/metric_comparison.png)

![训练动态](artifacts/latest/figures/training_dynamics.png)

![同一未见路口场景的轨迹与风险诊断对比](artifacts/latest/figures/trajectory_comparison.png)

完整 mean/std、paired CI、选择规则、限制和 SHA-256 见
[`artifacts/latest/MODEL_CARD.md`](artifacts/latest/MODEL_CARD.md)。可直接加载的
精选权重位于 [`artifacts/latest/checkpoints/latest_best.pt`](artifacts/latest/checkpoints/latest_best.pt)。
强 safety-loss 配方在探索实验中虽然降低了部分风险成本，但多 seed 下出现
精度、可行率和紧急停车回退，因此没有被包装成“最新模型提升”。

---

## 4. 项目结构

```text
flow-matching-driving-pseudo-gt/
├── generate_pseudo_gt.py            # pseudo-GT 生成与 smoke-load CLI
├── train.py                         # 完整训练入口
├── evaluate.py                      # 加载 checkpoint 评估
├── run_training_study.py            # 匹配安全权重消融与多 seed 汇总
├── run_model_scaling_study.py       # 模型代际训练、复评和自动可视化
├── environment-gpu.yml              # CUDA 12.8 GPU 环境
├── scripts/setup_conda_gpu.ps1      # D 盘 Conda 环境一键配置
├── artifacts/latest/                # 精选 checkpoint、指标、模型卡与图片
├── inspect_project.py               # 一次前向过程的全部关键张量
├── demos/                           # 按知识顺序设计的学习脚本
├── src/
│   ├── data/toy_dataset.py          # 透明的路口/跟车/停车/让行合成数据
│   ├── models/encoders.py           # Ego / Agent / Map 独立编码
│   ├── models/anchor_net.py         # ControlAnchorNet
│   ├── models/vector_field.py       # ConditionalControlVectorField
│   ├── models/dipp_model.py         # 三部分总装与 Euler 积分
│   ├── planning/bicycle_model.py    # 控制量和轨迹之间转换
│   ├── planning/rules.py            # 红灯、车距、碰撞、车道、舒适规则
│   ├── planning/flow_candidate_planner.py
│   ├── pseudo_gt/                   # adapter、teacher、validator、writer、student adapter
│   ├── training/losses.py           # Best-of-A + Flow Matching Loss
│   ├── training/engine.py           # 训练、验证、checkpoint
│   └── visualization/plotting.py
├── tests/                           # 数据、梯度、维度、规划器单元测试
└── docs/                            # 中文原理讲义
```

---

## 5. 你需要抓住的 4 个核心对象

### 5.1 Anchor

```text
anchors.shape = [B, A, T, 2]
```

- `B`：Batch Size
- `A`：候选数量
- `T`：未来时刻数量
- `2`：加速度、转向

每个 Anchor 是一整条控制序列，不是一个点。

### 5.2 Flow 中间样本

```python
x_t = (1 - t) * x0 + t * x1
```

- `x0`：加噪 Anchor
- `x1`：演示控制序列
- `x_t`：二者之间随机时刻的中间控制序列

### 5.3 向量场

```python
predicted_velocity = vector_field(x_t, t, scene_condition)
```

它输出的不是最终轨迹，而是：

> 当前整条控制序列应该往哪个方向修改。

### 5.4 Euler 积分

```python
controls = controls + velocity * delta_t
```

重复多步后，初始 Anchor 被逐渐修正。

---

## 6. 默认 Loss 与参考脚本的关系

默认总损失：

```text
total_loss = anchor_loss + flow_weight * flow_loss
```

其中：

```text
anchor_loss
= 最佳 Anchor 的 Smooth L1
+ 0.1 × Anchor 分类交叉熵
```

```text
flow_loss
= MSE(predicted_velocity, target_controls - x0)
```

以下扩展项已实现，但默认权重为 0，以避免悄悄改变参考脚本：

- `--diversity-weight`
- `--comfort-weight`
- `--red-light-weight`
- `--detach-anchor-for-flow`

可以通过消融实验逐项打开。

---

## 7. 最值得做的三个对比实验

### 对比 1：Flow 是否真的有用

```bash
python train.py --sample-steps 1 --output-dir outputs/flow_steps_1
python train.py --sample-steps 8 --output-dir outputs/flow_steps_8
```

比较 `final_ade`、候选可行率和图像中的轨迹变化。

### 对比 2：Anchor 是否发生坍塌

```bash
python train.py --diversity-weight 0.0 --output-dir outputs/no_diversity
python train.py --diversity-weight 0.02 --output-dir outputs/with_diversity
```

观察不同 Anchor 是否越来越相似。

### 对比 3：Flow Loss 是否应该更新 Anchor 网络

```bash
python train.py --output-dir outputs/joint_train
python train.py --detach-anchor-for-flow --output-dir outputs/detach_anchor
```

这对应“联合训练”与“职责解耦”的设计取舍。

---

## 8. 学完后应能回答的问题

1. 为什么生成控制序列，而不是直接生成 `(x,y)`？
2. 为什么 Anchor 的形状是 `[B,A,T,2]`？
3. Best-of-A 为什么有利于多候选，但仍可能发生 Anchor 坍塌？
4. 为什么线性 Rectified Flow 的目标速度等于 `x1-x0`？
5. Flow 时间 `t∈[0,1]` 和车辆真实驾驶时间有什么区别？
6. Euler 步数过少或过多分别有什么影响？
7. `min_candidate_ADE` 与 `final_ADE` 为什么不能混为一谈？
8. 可行性检查为什么不能只看 ADE？
9. 为什么红灯 Loss 需要人工安全/违规轨迹做单元测试？
10. 为什么要做 8～16 个样本的最小过拟合测试？

---

## 9. 推荐阅读顺序

```text
docs/00_learning_path.md
→ docs/01_architecture.md
→ docs/02_tensor_shapes.md
→ docs/03_flow_math.md
→ docs/04_design_choices.md
→ docs/05_debugging.md
→ docs/06_interview.md
```

---

## 10. 测试与复现

```bash
python -m compileall -q src
python -m pytest -q
```

本次发布前在 D 盘 Conda 环境（Python 3.10.21、PyTorch 2.11.0+cu128、
RTX 5060 Laptop GPU）中的实际结果：

| 检查 | 结果 |
|---|---|
| 全量 `pytest` | 35 passed |
| `compileall` | passed |
| CUDA smoke | `sm_120` kernel 与 1024×1024 matmul passed |
| pseudo-GT smoke | 8 场景、3 accepted、11 accepted candidates，六元组 loader 读取成功 |

针对 pseudo-GT 的测试覆盖：

- teacher-only 特征不会进入 student 输入；
- 高交互 non-reactive log replay 会被拒绝或显式降级；
- camera/LiDAR 与无法重投影的 ego-centric OCC 不会被伪造为新轨迹监督；
- hard constraints 不会被进度、舒适性或效率分数抵消；
- schema、场景 fingerprint、candidate/record hash 与 manifest 血缘可校验；
- 默认 legacy 训练、配置和 checkpoint 接口保持兼容。

## 11. 能力边界

- 当前数据源是合成 `ToyDataset`，并不等同于真实场景日志 reader。
- 当前 teacher 是可替换的运动学搜索 fixture，不是训练完成的专家策略，也没有为了算法名称机械加入 SAC。
- 周车未来固定时属于 `fixed_log_replay_nonreactive`，不是 reactive multi-agent closed loop。
- 仓库没有相机/LiDAR renderer 或通用 OCC 重投影器，因此不会把新 ego 轨迹直接配给旧传感器帧。
- `ClosedLoopRelabelingHook` 已定义失败状态落盘协议，但自动 student rollout、teacher 重标和数据聚合仍需要外部闭环环境。
- 车辆模型与安全约束都是教学型简化，不构成实车安全证明。
- checkpoint loader 使用 PyTorch `weights_only=True`；仍建议只加载可信来源的模型文件。

更完整的架构审计、schema 与风险说明见 [`docs/11_pseudo_gt_closed_loop.md`](docs/11_pseudo_gt_closed_loop.md)。

## 12. 作者与项目声明

本项目由夏敬博（[@XJB-1026](https://github.com/XJB-1026)）维护，是一个面向自动驾驶规划与机器学习系统工程的个人学习和工程实践项目。

项目基于公开算法概念及一个仅提供训练/调用接口的最小参考脚本，对缺失模块进行了独立、透明的教学型重构。它不代表任何公司、量产系统或原始仓库实现，也不构成实车安全证明。仓库中的规则 ego 轨迹仅作为 baseline 和诊断信息，不作为专家监督；生成标签统一称为 pseudo-GT 或 validated candidate。
