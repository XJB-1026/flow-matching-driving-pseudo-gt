"""Print one complete forward pass with all important tensor shapes."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel
from src.planning.bicycle_model import controls_from_ego_future
from src.training.engine import count_parameters
from src.training.losses import rectified_flow_bridge


def main() -> None:
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    dataset = ToyDataset(size=4, split="train", config=data_cfg)
    ego, neighbors, map_lanes, _, ref_line, gt_future = next(
        iter(DataLoader(dataset, batch_size=2))
    )
    model = DIPPModel(data_config=data_cfg, model_config=model_cfg)

    print("\n=== 1. Raw inputs ===")
    print("ego       ", tuple(ego.shape), "[B,H,8]")
    print("neighbors ", tuple(neighbors.shape), "[B,N,H,8]")
    print("map_lanes ", tuple(map_lanes.shape), "[B,L,P,10]")
    print("ref_line  ", tuple(ref_line.shape), "[B,P,3]")
    print("gt_future ", tuple(gt_future.shape), "[B,1,T,4]")

    agent_map, agent_agent, tokens = model.encode_with_tokens(
        ego, neighbors, map_lanes
    )
    print("\n=== 2. Scene tokens ===")
    for name, value in tokens.items():
        print(f"{name:12s}", tuple(value.shape))
    print("agent_map  ", tuple(agent_map.shape))
    print("agent_agent", tuple(agent_agent.shape))

    anchors, logits = model.control_anchor_net(agent_map, agent_agent)
    print("\n=== 3. Anchor proposals ===")
    print("anchors     ", tuple(anchors.shape), "[B,A,T,2]")
    print("anchor_logits", tuple(logits.shape), "[B,A]")

    target_controls = controls_from_ego_future(
        ego, gt_future[:, 0], dt=data_cfg.dt, wheelbase=data_cfg.wheelbase
    )
    x0, target, t, x_t, target_velocity = rectified_flow_bridge(
        anchors, target_controls, noise_std=0.05, detach_anchor=False
    )
    predicted_velocity = model.flow_vector_field(
        x_t, t, agent_map, agent_agent
    )
    print("\n=== 4. Rectified Flow bridge ===")
    print("target_controls ", tuple(target_controls.shape), "[B,T,2]")
    print("x0              ", tuple(x0.shape))
    print("flow_time       ", tuple(t.shape), "[B,A]")
    print("x_t             ", tuple(x_t.shape))
    print("target_velocity ", tuple(target_velocity.shape))
    print("pred_velocity   ", tuple(predicted_velocity.shape))

    print("\n=== 5. Model size ===")
    print(count_parameters(model))
    print("\nRead docs/02_tensor_shapes.md while comparing this output.")


if __name__ == "__main__":
    main()
