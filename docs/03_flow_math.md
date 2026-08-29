# 03｜Flow Matching 数学推导

## 1. 选择起点与终点

```text
x0 = noisy anchor
x1 = demonstrated control sequence
```

## 2. 定义线性概率路径

\[
x_t=(1-t)x_0+t x_1,\qquad t\in[0,1]
\]

## 3. 对 t 求导

\[
\frac{dx_t}{dt}=x_1-x_0
\]

因此监督目标为：

\[
v^*(x_t,t)=x_1-x_0
\]

这就是代码中的：

```python
target_velocity = target - x0
```

## 4. 网络训练

\[
L_{flow}=\|v_\theta(x_t,t,c)-(x_1-x_0)\|_2^2
\]

`c` 是地图、Agent、自车和驾驶意图等场景条件。

## 5. 推理积分

连续形式：

\[
\frac{dx}{dt}=v_\theta(x,t,c)
\]

Euler 离散化：

\[
x_{k+1}=x_k+v_\theta(x_k,t_k,c)\Delta t
\]

代码对应：

```python
state = state + velocity * delta_t
```

## 6. 两个时间轴

### 驾驶时间

控制序列中第 1、2、3……个未来时刻。

### Flow 时间

样本从 Anchor 修正到目标分布的生成进度 `t∈[0,1]`。

二者不能混淆。

## 7. 为什么“更像真实”不是数学上自动保证的？

只有以下条件成立时，积分结果才会更像真实数据：

1. 数据中的演示轨迹本身合理；
2. 场景条件真的进入向量场；
3. 网络正确拟合目标速度；
4. 推理起点与训练起点分布接近；
5. 数值积分误差可接受；
6. 还需规划器或规则保证安全和可执行性。
