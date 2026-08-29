# 11｜没有高质量 ego 专家 GT 时的 pseudo-GT 纵向切片

## 结论先行

本仓库不是实车日志或完整仿真平台，而是一个合成 vector/world-state 教学项目。它没有相机、LiDAR、OCC、传感器渲染、reactive agents，也没有 `reset/step/reward/termination` 环境。因此当前实现：

- 不接 SAC；
- 不宣称 reactive multi-agent closed loop；
- 只在低交互 world-state 场景中允许固定未来回放；
- 高交互、非反应式场景默认在 teacher 运行前拒绝；
- 单个 `reactive_agents_available=True` 布尔值不会被当作闭环能力；没有 candidate-conditioned rollout provider 时仍拒绝；
- 将原 `gt_future` 明确降级为 `baseline_not_expert`，不会传入 teacher，也不会在 pseudo-GT 模式下进入监督槽。

## 1. 仓库事实映射

| 能力 | 现有位置 | 事实与边界 |
|---|---|---|
| 合成场景 | `src/data/toy_dataset.py` | 确定性在线生成，不是真实日志 reader |
| 场景协议 | `ToyDataset.__getitem__` | 六元组：ego、neighbors、map、neighbor future、ref line、rule ego future |
| 坐标系 | `toy_dataset.py`、`bicycle_model.py` | 当前 ego 位于局部原点；x 向前、y 向左、yaw 逆时针 |
| Student 输入 | `DIPPModel.flow_matching_condition` | 只接收 ego history、neighbor history、map polylines |
| Student 输出 | `ControlAnchorNet` / Flow field | A 条 `[T,2]` 加速度/转向控制序列及 logits |
| 原监督 | `training/engine.py`、`training/losses.py` | 将规则生成的单条 ego future 反解为控制量；Best-of-A anchor 回归/分类、flow MSE、多样性和可选安全损失 |
| 车辆模型 | `planning/bicycle_model.py` | 简化运动学整段 rollout；不是环境 step |
| 现有 planner | `planning/flow_candidate_planner.py` | 单快照候选生成、规则过滤、选择和 emergency stop |
| 他车未来 | `models/interaction.py` | history-only 固定假设；数据集 future 仅作 oracle evaluator |
| 离线指标 | `training/engine.py` | 原有 ADE、候选可行率、fallback、碰撞/冲突/红灯 cost；pseudo 模式增加进度用于选 checkpoint；没有闭环 episode 指标 |
| 规则指标 | `planning/rules.py` | 中心点间距、圆形冲突区、车道、红灯、舒适、进度 |
| 配置/CLI | `src/config.py`、`train.py` | dataclass + argparse，无注册器/Hydra |
| 序列化 | checkpoint/config/CSV | 原仓库没有场景或 pseudo-label schema |
| 测试 | `tests/` | pytest；已有动力学、规则、交互和泄漏测试 |

当前没有真实 OCC。`simultaneous_conflict_occupancy` 只是标量交互特征，不是栅格 OCC。

六元组的精确形状和字段是：

- ego history `[H,8]`：`x,y,yaw,vx,vy,ax,ay,yaw_rate`；
- neighbor history `[N,H,8]`，以及仅供 evaluator 的 neighbor future `[N,T,4]`；
- map `[L,P,10]`：位置、航向、曲率、车道宽度、route code、保留且必须为零的 future hint、红灯、归一化停止线和 lane-role；
- reference line `[P,3]`；
- 原规则 ego future `[1,T,4]`，现只作 baseline/诊断。

建议复用点是六元组 Dataset 协议、`bicycle_model`、已有 rules/conflict evaluator、dataclass 配置、argparse CLI、PyTorch checkpoint 和 pytest；不建议把 `FlowCandidatePlanner` 的 emergency fallback 直接当 pseudo-GT，因为 fallback 本身没有再次通过独立验收。仓库没有 registry、真实日志序列化器或 controller 可复用。

## 2. 新数据流

```text
ToyDataset world state
  └─ ToyScenarioAdapter
       ├─ student-visible: ego / neighbors / map_lanes
       ├─ online context: reference_line
       └─ teacher-only: neighbor_future / rule baseline / scenario metadata
             ↓
CounterfactualEligibilityChecker
  ├─ high interaction + no reactive agents → reject by default
  └─ low interaction → fixed_log_replay_nonreactive (explicitly recorded)
             ↓
KinematicSearchTeacher through TrajectoryTeacher protocol
  └─ K × {proceed, yield, creep, stop} × deterministic seeds
             ↓
PseudoGTValidator
  ├─ hard AND gate: collision, conflict, lane, red light, controls,
  │                 curvature, jerk, lateral-acceleration proxy, dynamics consistency
  └─ soft quality: progress, clearance, lane margin, comfort, energy, smoothness
             ↓
PseudoGTDatasetWriter → pseudo_gt.v1 JSONL
             ↓
PseudoGTStudentDataset
  └─ keeps the legacy six-tuple, replaces only field 6 with validated pseudo-GT
             ↓
unchanged anchor + flow imitation-learning losses
```

Teacher proposal prior is never used by the validator. A high soft score cannot override a failed hard condition.
Writer 会从持久化 metrics 和 versioned constraint spec 重建固定的 10 项 hard gate，并要求 key、flag、`hard_feasible` 与 accepted 状态完全一致，不能靠自报布尔值绕过。Teacher/validator 的 `dt`、`wheelbase`、`reference_length` 也必须与源 DataConfig 绑定。

## 3. 新模块职责

- `src/pseudo_gt/contracts.py`
  - `TrajectoryTeacher` protocol、feature visibility contract、candidate/result types。
- `src/pseudo_gt/scenario.py`
  - Toy scene adapter、坐标一致性断言、反事实资格门禁。
- `src/pseudo_gt/teacher.py`
  - 可替换 teacher 与多 seed、多意图 fixture generator；不接收规则 ego baseline。
- `src/pseudo_gt/validator.py`
  - 独立 oracle-future 验收、hard constraints、soft quality、不确定度。
- `src/pseudo_gt/io.py`
  - `pseudo_gt.v1` JSONL writer/reader、fingerprint 和六元组 student dataset adapter。
- `src/pseudo_gt/student.py`
  - 明确丢弃 teacher-only neighbor future 与非模型 ref line 的训练边界。
- `src/pseudo_gt/pipeline.py`
  - 端到端编排和 `ClosedLoopRelabelingHook` 请求落盘接口。
- `generate_pseudo_gt.py`
  - 与现有仓库一致的 argparse CLI。

## 4. Schema 与数据血缘

每条场景记录包含：

- `schema_version = pseudo_gt.v1`；
- dataset split/seed/index、DataConfig、场景与 student feature SHA-256；
- 坐标系名称、单位、轴方向和原点；
- 仿真模式、交互等级、reactive-agent 可用性和降级原因；
- teacher 名称、版本、完整配置、配置 hash、每条候选 seed；
- K 条轨迹、控制、模式、质量分、硬约束、指标、拒绝原因；
- accepted IDs、selected ID 和候选分歧/端点方差/质量熵；
- 规则 ego 轨迹的独立诊断结果，角色固定为 `baseline_not_expert`；
- validator 完整配置、阈值和 hash；candidate 与整条 record 的内容 hash；
- 创建时间及可选 parent relabel request ID。

Reader 只接受显式支持的版本；不会猜测或静默升级无版本旧文件。Student loader 会再次核对坐标系、DataConfig、完整场景 fingerprint 和 student feature fingerprint。pseudo 模式的 config/checkpoint 还写入 manifest SHA-256、选择策略、teacher/validator 配置 hash；默认 legacy 模式不增加这个 `data_lineage` 顶层字段。原 ToyDataset 六元组格式不变，因此“旧数据兼容”通过 sidecar 和默认关闭实现。

## 5. 运行方式

生成并立即用现有六元组协议读取：

```powershell
python generate_pseudo_gt.py `
  --size 64 `
  --candidates 8 `
  --output outputs/pseudo_gt/train.jsonl `
  --overwrite `
  --smoke-load `
  --require-accepted
```

使用 pseudo-GT 训练：

```powershell
python train.py `
  --epochs 5 `
  --train-size 64 `
  --pseudo-gt-manifest outputs/pseudo_gt/train.jsonl `
  --pseudo-gt-selection best_quality `
  --output-dir outputs/pseudo_gt/student
```

默认不传 `--pseudo-gt-manifest` 时，训练、评测和 checkpoint 行为保持原样。

只有显式传入 `--pseudo-gt-allow-degraded`，student loader 才会接收反事实有效性受限的记录；默认只训练非降级记录。pseudo 模式的 best-checkpoint 选择不使用规则 ego baseline ADE，而使用安全率、fallback、进度和规则 cost 的词典序门禁。

可选监督策略：

- `best_quality`：每个场景取质量最高的 accepted candidate，默认且最小侵入；
- `all_accepted`：每条 accepted candidate 展开为一个训练样本；
- `quality_weighted`：按质量分确定性抽取一条候选。

`quality_weighted` 当前是数据层抽样，不是 loss 的 per-sample 权重。真正的多目标集合 loss 或质量加权 loss 尚未实现，不能混称。

## 6. 安全与一致性门禁

### 反事实一致性

Toy 周车不会响应 ego。默认策略拒绝 crossing/slow-lead 等高交互场景；低交互记录仍明确标为 `fixed_log_replay_nonreactive`。即使外部把 `reactive_agents_available` 设为真，本实现也会因没有逐候选周车 rollout provider 而拒绝，不会改写成 reactive closed loop。固定未来验收只证明“给定外生未来下可行”，不是完整闭环安全证明。

### 观测一致性

当前只有 vector/world-state，所以候选与初始观测可在同一局部 frame 下组合。当前 schema 没有重建后的 sensor/OCC payload、变换血缘或障碍物验收路径，因此 camera/LiDAR/raw-sensor、BEV 和任何 OCC 都一律阻止，即使 availability 布尔值为真也不能放行。仓库没有传感器 renderer，也没有可重投影 BEV/OCC adapter。

### 未来泄漏

Schema 明确区分 student-visible、online-context 和 teacher-only 字段。`StudentTrainingAdapter` 只返回 ego、neighbors、map 和目标轨迹；真实周车未来不进入模型。历史遗留 map feature 6 继续受到 dataset、encoder 和运行时三重清零/断言保护。

### Reward hacking

Teacher 不使用 validator 质量分生成候选；validator 不使用 teacher prior。所有 hard conditions 逻辑与后才允许接收，progress/comfort/energy 不能抵消碰撞、越界、红灯或动力学不一致。

## 7. 当前未实现边界

- 真实日志、HD map、route service、OCC、相机/LiDAR adapter；
- reactive multi-agent simulator 和真正的 environment `reset/step`；
- SAC 或其他 RL teacher；
- 车辆 footprint/polygon 碰撞、轮胎动力学、摩擦圆和真实侧翻模型；
- 自动 student episode rollout 与 failure hook 调用；
- relabel request 的任意偏移 world-state 重建 reader；
- 真正的 per-sample quality-weighted loss 或 set-valued multimodal loss；
- 生产级 parquet/sharded storage 和并行 label workers。

`ClosedLoopRelabelingHook` 已能保存 student 失败 world state、源 DataConfig、轨迹、指标、checkpoint、原因、fingerprint 和 record hash，但因为仓库没有闭环 environment，目前只能作为未来接入点，不能宣称数据聚合循环已经自动运行。它不包含 failure-timestep collector、request reader、自动 teacher relabel 或 dataset aggregation。

## 8. 测试

```powershell
python -m pytest tests/test_pseudo_gt_pipeline.py -vv -p no:cacheprovider
python -m pytest -vv -p no:cacheprovider
```

Targeted tests 覆盖：

- 场景 → teacher → validator → writer → legacy loader；
- 规则 baseline 未进入监督；
- 高交互 fixed replay 在 teacher 前拒绝；
- 碰撞 hard failure 不会被 soft quality 抵消；
- 过大 jerk 是 hard failure；
- teacher-only future 泄漏与 stale sensor pairing 被阻止；
- raw sensor/BEV/OCC availability 布尔值不能冒充重建能力；
- reactive capability 布尔值不能冒充 candidate-conditioned closed loop；
- persisted hard flags 必须可由 metrics/spec 重建；
- SE(2) 坐标变换往返；
- relabel request schema、传感器防护与禁止虚报 reactive 模式；
- 非默认 wheelbase 在 teacher/validator 中保持一致；
- pseudo-GT feature flag 默认关闭。
