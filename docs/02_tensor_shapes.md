# 02｜张量维度

设：

```text
B = batch size
H = history steps
N = neighbor count
L = lane polyline count
P = map points
A = anchor count
T = future steps
D = hidden dimension
```

## 输入

| 张量 | 形状 | 含义 |
|---|---:|---|
| ego | `[B,H,8]` | 自车历史 |
| neighbors | `[B,N,H,8]` | 周围参与者历史 |
| map_lanes | `[B,L,P,10]` | 3 条地图 polyline（自车路线、横穿走廊、相邻车道）与场景条件 |
| gt_future | `[B,1,T,4]` | GT 的 x/y/yaw/speed |

## 场景编码

| 张量 | 形状 |
|---|---:|
| ego_token | `[B,D]` |
| map_token | `[B,D]` |
| agent_tokens | `[B,N,D]` |
| map_tokens | `[B,L,D]` |
| interaction | `[B,N,13]`（基础运动学 + 冲突区到达时间/同时占用） |
| agent_context | `[B,D]` |
| attention_weights | `[B,heads,1,N+L]` |
| agent_agent | `[B,D]` |
| agent_map | `[B,D]` |

## Anchor

```text
anchors       [B,A,T,2]
anchor_logits [B,A]
target        [B,A,T,2]
per_error     [B,A]
best_anchor   [B]
```

`2` 表示：

```text
[...,0] acceleration
[...,1] steering
```

## Flow bridge

```text
x0                 [B,A,T,2]
flow_time t        [B,A]
x_t                [B,A,T,2]
target_velocity    [B,A,T,2]
predicted_velocity [B,A,T,2]
```

## Bicycle Model

```text
controls     [B*A,T,2]
initial      [B*A,8]
trajectories [B*A,T,4]
```

再 reshape 为：

```text
[B,A,T,4]
```

## 最容易犯的维度错误

1. 忘记给 GT 增加 Anchor 维度；
2. `t` 没有扩展到 `[B,A,1,1]`；
3. `B*A` 展平后，初始状态没有同步复制；
4. 对错误的维度求均值，导致 Best-of-A 不是每条轨迹一个误差；
5. Planner 的候选数经过 Top-K/重采样后，不再等于原始 Anchor 数。
