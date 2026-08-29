"""Lesson 4: construct x0, x_t, x1 and the rectified-flow target velocity."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel
from src.planning.bicycle_model import controls_from_ego_future
from src.training.losses import rectified_flow_bridge
from src.visualization.plotting import plot_control_sequences


def main() -> None:
    torch.manual_seed(7)
    data_cfg = DataConfig()
    dataset = ToyDataset(size=2, split="train", config=data_cfg)
    ego, neighbors, map_lanes, _, _, gt_future = next(
        iter(DataLoader(dataset, batch_size=1))
    )
    model = DIPPModel(data_config=data_cfg, model_config=ModelConfig())
    _, _, anchors, _ = model.flow_matching_condition(ego, neighbors, map_lanes)
    target_controls = controls_from_ego_future(
        ego, gt_future[:, 0], dt=data_cfg.dt, wheelbase=data_cfg.wheelbase
    )

    x0, target, _, _, target_velocity = rectified_flow_bridge(
        anchors, target_controls, noise_std=0.05, detach_anchor=False
    )
    anchor_index = 0
    lines = [("x0: noisy anchor", x0[0, anchor_index])]
    for time_value in (0.25, 0.50, 0.75):
        x_t = (1.0 - time_value) * x0 + time_value * target
        lines.append((f"x_t, t={time_value:.2f}", x_t[0, anchor_index]))
    lines.append(("x1: demonstrated controls", target[0, anchor_index]))

    print("For a straight bridge x_t=(1-t)x0+t*x1:")
    print("  target velocity = x1 - x0")
    print("  target velocity mean absolute value =", target_velocity.detach().abs().mean().item())
    print("  the target velocity is constant along this chosen bridge.")

    output = Path("outputs/demo/04_rectified_flow_bridge.png")
    plot_control_sequences(lines, output, dt=data_cfg.dt, title="Rectified Flow bridge from anchor to demonstration")
    print("Saved:", output)


if __name__ == "__main__":
    main()
