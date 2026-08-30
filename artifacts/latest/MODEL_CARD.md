# Latest trained model card

## 模型定位

该 checkpoint 是当前完整训练预算下的 Anchor + Flow Matching 轨迹模型。
对照组是仓库原先用于快速教学验证的 compact configuration；两代模型均未启用
额外 safety loss，避免把上一轮不稳定的安全权重直接包装成改进。

| 配置 | Compact baseline | Latest full-budget |
|---|---:|---:|
| 参数量 | 72,579 | 269,731 |
| 训练场景 | 128 | 512 |
| 验证场景 | 48 | 128 |
| Epochs | 6 | 20 |
| Hidden dim | 32 | 64 |

下表来自 **3 个 paired seeds**，所有模型在同一个训练期间未见的
固定测试集（N=256, test seed=20260831）上复评。数值为
mean ± sample std；95% CI 基于 paired seed differences。

| 指标 | Compact baseline | Latest | Latest 的变化 |
|---|---:|---:|---:|
| Final ADE / m | 1.2141 ± 0.0334 | 0.6015 ± 0.0648 | 改善 50.45% (95% CI ±0.2360) |
| Candidate feasible rate | 57.94% ± 3.19 pp | 68.23% ± 3.20 pp | 改善 10.29 pp (95% CI ±8.16 pp) |
| Mean collision cost | 0.4069 ± 0.1202 | 0.2190 ± 0.0583 | 改善 46.17% (95% CI ±0.1543) |
| Mean conflict cost | 0.0834 ± 0.0172 | 0.0855 ± 0.0137 | 退化 2.45% (95% CI ±0.0088) |
| Mean red-light cost | 2.7846 ± 0.5536 | 0.0312 ± 0.0260 | 改善 98.88% (95% CI ±1.3116) |
| Emergency-stop rate | 2.60% ± 0.45 pp | 15.62% ± 2.82 pp | 退化 13.02 pp (95% CI ±7.35 pp) |
| Min-candidate ADE / m | 0.3698 ± 0.0383 | 0.2884 ± 0.0204 | 改善 22.02% (95% CI ±0.0738) |
| Oracle selected-unsafe rate | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp | 持平 0.00 pp (95% CI ±0.00 pp) |

## 发布模型

- Seed：`7`
- Checkpoint epoch：`11`
- SHA-256：`de87ace0989c2628ce0b5e8db881fc9d82b6ebb6ba2687b4a6713c6e4b457a0e`
- 选择规则：oracle unsafe → emergency stop → collision → conflict → red light → ADE；
  硬安全指标优先，软精度不能抵消更差的硬失败率。

```powershell
conda run --no-capture-output --prefix D:\conda-envs\flow-matching-driving-pseudo-gt `
  python -u run_model_scaling_study.py --device cuda
```

## 解释限制

- 这是“模型代际/训练预算”对比，不是单变量算法消融；参数量、数据量和 epochs
  同时增加，不能把提升只归因于其中一个因素。
- 数据来自合成 `ToyDataset`，不是公开真实道路 benchmark。
- 周车未来固定且非反应式，不是 reactive multi-agent closed loop。
- 规则成本和 oracle future 只用于评估，不能作为实车安全证明。
- 强 safety-loss 配方的探索实验虽降低部分风险成本，但多 seed 下出现精度、
  可行率和紧急停车回退，因此没有被选为本次发布模型。
