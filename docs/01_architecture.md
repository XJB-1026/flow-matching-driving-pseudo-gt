# 01｜模型结构

## 总体链路

```text
Ego history ─────────────┐
Neighbors history ───────┼─→ SceneEncoder
Map / route / light ─────┘       │
                                 ├─→ agent_agent
                                 └─→ agent_map
                                          │
                                          ▼
                                  ControlAnchorNet
                                  anchors + logits
                                          │
                                          ▼
                         ConditionalControlVectorField
                                          │
                                          ▼
                                  Euler integration
                                          │
                                          ▼
                                  control candidates
                                          │
                                          ▼
                                    Bicycle Model
                                          │
                                          ▼
                              Top-K / rules / selection
```

## SceneEncoder

### Ego Encoder

GRU 对自车历史状态编码，输出 `Ego Token`。

### Agent Encoder

同一个 GRU 编码每个周车/行人历史，随后对有效 Agent 做池化。

### Map Encoder

对车道点逐点编码，再沿 polyline 进行聚合，输出 `Map Token`。

### 两种融合特征

```text
agent_agent = fuse(Ego Token, Agent Token)
agent_map   = fuse(Ego Token, Map Token)
```

这样做是为了让向量场同时知道：

- 自车与交通参与者如何交互；
- 自车与道路/规则如何对应。

## ControlAnchorNet

输入场景条件和每个 Anchor 的可学习 embedding，输出：

```text
anchors       [B,A,T,2]
anchor_logits [B,A]
```

本项目给不同 Anchor 初始化了直行、停车、左转、右转原型，再由神经网络预测场景相关残差。这个原型设计是教学型重构，不是上传脚本中能确认的内部实现。

## ConditionalControlVectorField

输入：

```text
当前中间控制序列 x_t
Flow 时间 t
agent_map
agent_agent
```

输出：

```text
当前控制序列的修正速度 v_theta(x_t,t,c)
```

项目使用 Transformer 编码控制序列内部各未来时刻之间的联系。

## Planner

上传文件没有给出 Planner 内部实现。本项目使用透明规则进行重构：

1. Anchor logits 选 Top-K；
2. 在候选附近添加小噪声；
3. 沿向量场积分；
4. Bicycle Model 转换成轨迹；
5. 检查车道、碰撞、红灯和控制边界；
6. 对可行轨迹评分；
7. 无可行候选时使用紧急停车 fallback。
