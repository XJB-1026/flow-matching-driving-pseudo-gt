# 07｜与最小训练接口逐项对应

| 最小接口中的概念 | 本项目位置 |
|---|---|
| `ToyDataset` | `src/data/toy_dataset.py` |
| `DIPPModel` | `src/models/dipp_model.py` |
| `ControlAnchorNet` | `src/models/anchor_net.py` |
| `ConditionalControlVectorField` | `src/models/vector_field.py` |
| `controls_from_ego_future` | `src/planning/bicycle_model.py` |
| `sample_flow_controls` | `DIPPModel.sample_flow_controls` |
| Best-of-A Anchor Loss | `src/training/losses.py` |
| Rectified Flow bridge | `rectified_flow_bridge` |
| Euler integration | `DIPPModel.integrate_flow_controls` |
| `bicycle_model` | `src/planning/bicycle_model.py` |
| `FlowCandidatePlanner` | `src/planning/flow_candidate_planner.py` |
| 验证和曲线 | `src/training/engine.py`、`src/visualization/plotting.py` |

注意：表中后五项可以依据最小训练/调用接口直接对应；缺失模块的内部网络是本项目的透明重构，不应冒充任何生产仓库实现。参考脚本因公开授权范围未知，不随公共仓库分发。
