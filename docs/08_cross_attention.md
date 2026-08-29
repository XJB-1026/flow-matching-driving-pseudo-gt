# 08｜路口 Cross-Attention 交互编码

旧实现先将所有周车压缩为一个 `agent_token`，再与 `ego_token` 拼接。当前实现保留每辆周车和每条车道各自的 Token：

```text
neighbor history -> Agent GRU -> agent_tokens [B,N,D]
map lanes        -> point MLP -> map_tokens [B,L,D]

Query:  ego_token [B,1,D]
Key/Value: concat(agent_tokens + risk_embedding, map_tokens) [B,N+L,D]
```

`risk_embedding` 将相对位置、相对速度、距离、闭合速度与 TTC 的 7 维风险特征注入对应周车 Token。Cross-Attention 输出 `agent_context [B,D]`，随后与 `ego_token` 融合为下游 Anchor 网络和 Flow 向量场使用的 `agent_agent [B,D]`。

调试入口 `python inspect_project.py` 会显示 `attention_weights [B,heads,1,N+L]`。前 `N` 个位置对应周车，后 `L` 个位置对应车道；padding 的周车和车道会通过 mask 获得零注意力权重。

当前 toy 数据默认只有一条车道，所以地图侧注意力的学习空间有限。真实多车道数据应提供多条有效 lane 或更细粒度的 lane segment Token。
