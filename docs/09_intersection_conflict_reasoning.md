# 路口时空冲突推理：本次设计的边界

本模块回答的不是“障碍物离我近不近”，而是：自车和某个参与者会不会在**同一预测时刻**占用同一个路口冲突区，因此应通行、让行、缓行还是停车。

```text
ego / agent history + 3 map polylines
        │
        ├─ per-agent kinematics: relative position/velocity, TTC
        ├─ continue / brake / accelerate future hypotheses [B,N,M,T,2]
        └─ ego/agent ETA to conflict zone and same-time occupancy
                    │
        ego query ─ Cross-Attention ─ agent and lane tokens
                    │
     proceed / yield / creep / stop control anchors
                    │
     Flow refinement → bicycle rollout → same-time safety rules
                    │
        feasible best trajectory / emergency-stop fallback
```

## 已避免的泄漏

旧版 toy map 的第 6 个特征含有由未来示范行为推导出的 `behavior_code`。这相当于把“应该让行/停车”的答案放进模型输入。本版将其保留为始终为零的保留位；`MapEncoder` 也会强制清零该位作为二次防线。真实路口中的路线、信号灯、车道几何和冲突区属于可观测上下文，仍可进入模型。

## 同时性如何计算

对候选自车位置 `ego[B,C,T,2]` 和邻车模式 `agent[B,N,M,T,2]`，只在相同 `T` 相减：

```text
distance[B,C,N,M,T] = || ego[:, :, t] - agent[:, :, :, t] ||
```

因此两条几何路径虽然会经过同一位置、但到达时间不同，不会被判为碰撞。冲突区代价还计算两者在同一 `t` 对同一圆形路口冲突区的平滑占用乘积；它补足了仅用车心距离时对路口交汇的解释力。

训练安全损失按 Anchor score 的 softmax 概率加权，而非对每条候选一视同仁地强制制动。原因是后者会压垮行为候选的多样性；高概率将被选择的候选应主动学安全，低概率备选仍由推理阶段的硬约束淘汰。`safety_selection_temperature` 控制这种聚焦程度。

## 多模态的诚实表述

当前 `predict_neighbor_futures` 是透明的规则式不确定性包络：`continue`、`brake`、`accelerate`，而不是已经通过真实数据监督的学习式多模态预测器。Toy 数据的邻车真值本身是恒速生成，所以只可验证 `continue` 模式与真值一致；不能据此声称已获得真实世界的意图预测能力。

## 图的读法

`*_intersection.png` 有三个面板：

1. 左图：虚线是自车参考路线，红色圆区是冲突区；各颜色轨迹是带语义的候选（实线可行、虚线被规则淘汰），橙线是最终选择；每个邻车的点划/虚线是多种未来假设。
2. 中图：Ego Query 对每个 agent/lane token 的多头平均注意力。这是诊断信息，不是安全性或因果性的证明。
3. 右图：最终选中轨迹在每个预测时刻到所有有效邻车模式的最小距离；红虚线是安全半径，低于它代表直接碰撞风险。

## 复现

在项目目录中运行：

```powershell
conda run -n flow-driving-tutorial python -m pytest -q -p no:cacheprovider

$run = 'outputs/intersection_conflict_run'
conda run -n flow-driving-tutorial python train.py `
  --epochs 20 --train-size 512 --val-size 128 --batch-size 16 `
  --hidden-dim 64 --anchors 4 --top-k 4 --sample-steps 8 `
  --safety-flow-steps 4 --collision-weight 0.25 --conflict-weight 0.20 `
  --resamples-per-anchor 1 --seed 7 --device cpu --output-dir $run

conda run -n flow-driving-tutorial python evaluate.py `
  --checkpoint "$run/checkpoints/best.pt" --size 128 --device cpu `
  --output "$run/test_scene.png"
Invoke-Item "$run/test_scene_intersection.png"
```

为了做安全损失消融，只将 `--collision-weight 0 --conflict-weight 0`，其余参数、数据划分和种子保持一致。不要用不同随机种子、不同 `top-k` 或随机重采样的结果下结论。

已有两组 checkpoint 时，可自动复评并画汇总柱状图：

```powershell
conda run -n flow-driving-tutorial python compare_safety_ablation.py `
  --without-safety outputs/requirement_audit/conflict_without_safety_loss/checkpoints/best.pt `
  --with-safety outputs/requirement_audit/upgraded_ranked_safety/checkpoints/best.pt `
  --size 128 --device cpu --output-dir outputs/requirement_audit/safety_ablation
Invoke-Item outputs/requirement_audit/safety_ablation/safety_ablation.png
```
