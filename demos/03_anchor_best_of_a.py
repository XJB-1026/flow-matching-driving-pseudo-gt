"""Lesson 3: visualise how Best-of-A selects only the nearest anchor."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel
from src.planning.bicycle_model import controls_from_ego_future
from src.training.losses import best_of_a_anchor_loss
from src.visualization.plotting import plot_control_sequences


def main() -> None:
    data_cfg = DataConfig()
    dataset = ToyDataset(size=4, split="train", config=data_cfg)
    ego, neighbors, map_lanes, _, _, gt_future = next(
        iter(DataLoader(dataset, batch_size=1))
    )
    model = DIPPModel(data_config=data_cfg, model_config=ModelConfig())
    _, _, anchors, logits = model.flow_matching_condition(ego, neighbors, map_lanes)
    target = controls_from_ego_future(
        ego, gt_future[:, 0], dt=data_cfg.dt, wheelbase=data_cfg.wheelbase
    )

    expanded_target = target[:, None].expand_as(anchors)
    errors = F.smooth_l1_loss(anchors, expanded_target, reduction="none").mean(dim=(2, 3))
    total, regression, classification, best = best_of_a_anchor_loss(
        anchors, logits, target
    )

    print("Per-anchor errors:", errors[0].detach().tolist())
    print("Best anchor index:", int(best[0]))
    print("Regression loss:", regression.detach().item())
    print("Classification loss:", classification.detach().item())
    print("Total anchor loss:", total.detach().item())
    print("Key idea: only the closest anchor receives the direct regression target.")

    lines = [("GT controls", target[0])]
    for index in range(anchors.shape[1]):
        suffix = "  <-- best" if index == int(best[0]) else ""
        lines.append((f"anchor {index}{suffix}", anchors[0, index]))
    output = Path("outputs/demo/03_best_of_a_controls.png")
    plot_control_sequences(lines, output, dt=data_cfg.dt, title="Best-of-A anchor proposals")
    print("Saved:", output)


if __name__ == "__main__":
    main()
