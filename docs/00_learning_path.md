# 00｜学习路线：不要一上来就训练

## 第一阶段：只看数据

运行：

```bash
python demos/01_inspect_sample.py
```

目标：能够自己解释以下维度：

```text
ego          [H,8]
neighbors    [N,H,8]
map_lanes    [L,P,10]
ref_line     [P,3]
gt_future    [1,T,4]
```

## 第二阶段：只做一次前向传播

```bash
python demos/02_trace_tensor_shapes.py
```

暂时不要看 Loss。先确认：

```text
场景输入 → Ego/Agent/Map Token → agent_map/agent_agent
→ anchors/logits → x_t → predicted_velocity
```

## 第三阶段：理解 Anchor

```bash
python demos/03_anchor_best_of_a.py
```

你必须亲眼看到：每条 Anchor 的误差不同，只选择最接近 GT 的一条承担回归损失。

## 第四阶段：理解 Flow bridge

```bash
python demos/04_flow_bridge.py
```

重点不是背公式，而是明确：

```text
x0 = noisy anchor
x1 = demonstration
x_t = 二者之间的中间样本
目标向量 = x1 - x0
```

## 第五阶段：理解积分

```bash
python demos/05_euler_integration.py
```

先用理想向量场验证 Euler，再去理解神经网络为什么要预测这个向量场。

## 第六阶段：理解规则 Loss

```bash
python demos/06_rule_loss_unit_test.py
```

检查数值、梯度和 mask，而不是只看训练总 Loss。

## 第七阶段：做最小过拟合

```bash
python demos/07_small_overfit.py
```

连 12 个样本都拟合不了时，优先检查数据、结构、Loss 和优化器，不要先讨论泛化。
