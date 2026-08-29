# 05｜故障排查

固定顺序：

```text
数据 → 结构 → Loss → 优化
```

## 数据层

检查：

- 灯态是否正确；
- 停止线坐标是否正确；
- GT 是否本身违规；
- Ego 局部坐标与全局坐标是否混用；
- valid mask 是否把真实 Agent 当成 padding。

## 结构层

只改变一个场景条件，例如红灯改绿灯，观察：

- 场景 Token 是否变化；
- Anchor 是否变化；
- Flow 向量是否变化；
- 最终轨迹是否变化。

完全不变时，说明条件可能没有真正进入 Decoder/Vector Field。

## Loss 层

用人工轨迹做单元测试：

```text
安全轨迹：Loss≈0
违规轨迹：Loss>0
越界越远：Loss越大
违规位置梯度：非零且方向正确
```

运行：

```bash
python demos/06_rule_loss_unit_test.py
```

## 优化层

检查：

- 参数是否在 optimizer 中；
- 梯度是否非零、有限；
- `optimizer.step()` 后参数是否变化；
- 各项 Loss 权重是否相差过大；
- 学习率是否造成不下降或震荡。

## 最小过拟合

运行：

```bash
python demos/07_small_overfit.py
```

少量样本都无法拟合，优先怀疑实现；少量样本可拟合、验证差，再讨论数据分布和泛化。
