# 04｜设计考虑与取舍

## 为什么生成控制量，而不是直接生成坐标？

控制量经过 Bicycle Model 后天然带有运动学结构。直接坐标回归更容易出现几何上平滑、车辆却无法执行的轨迹。

## 为什么使用 Anchor？

从纯噪声到高维控制序列的距离过远。Anchor 提供一个场景相关的粗起点，Flow 只负责局部细化。

## 为什么用 Best-of-A？

如果所有 Anchor 都拟合同一条 GT，它们容易变得一模一样。Best-of-A 只要求至少一个候选接近 GT。

风险：未获胜 Anchor 的直接回归梯度很少，仍可能产生“死 Anchor”。因此项目提供可选 `diversity_weight`。

## 为什么向量场用 Transformer？

一条控制序列不同未来时刻相互关联：当前制动会影响后续速度，当前转向会影响后续位置。Transformer 能显式建模时间步之间的关系。

## Flow Loss 是否应该回传到 Anchor 网络？

### 不 detach

优点：Anchor 与 Flow 联合适配。

风险：Anchor 可能直接靠近 GT，使 Flow 任务过于简单。

### detach

优点：Anchor 与 Flow 职责更清晰。

风险：两阶段不能联合协同优化。

运行：

```bash
python train.py --detach-anchor-for-flow
```

## 为什么 Planner 还需要规则？

模仿误差低不等于安全。Planner 还要处理：

- 碰撞；
- 越界；
- 红灯；
- 控制边界；
- 舒适性；
- fallback。

## 本项目与上传脚本的边界

可以确认：

- Best-of-A；
- noisy anchor 到演示控制的线性 bridge；
- `target_velocity=x1-x0`；
- Euler 积分；
- Bicycle Model；
- Planner 接口和评估指标。

不能从上传文件确认：

- Encoder 内部结构；
- AnchorNet 内部层数；
- Vector Field 是否使用 Transformer；
- Top-K 评分和重采样公式；
- Energy Field 的具体实现。

本项目对这些缺失部分采用教学型、可验证的实现。
