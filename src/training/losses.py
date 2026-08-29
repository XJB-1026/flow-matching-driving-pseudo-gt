"""Loss construction for Best-of-A anchors and rectified Flow Matching."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from src.config import TrainConfig
from src.models.interaction import build_conflict_zones, predict_neighbor_futures
from src.planning.bicycle_model import bicycle_model
from src.planning.rules import (
    comfort_cost,
    dynamic_collision_and_conflict_cost,
    red_light_violation_loss,
)


@dataclass(slots=True)
class LossBreakdown:
    total: torch.Tensor
    anchor: torch.Tensor
    anchor_regression: torch.Tensor
    anchor_classification: torch.Tensor
    flow: torch.Tensor
    diversity: torch.Tensor
    comfort: torch.Tensor
    red_light: torch.Tensor
    collision: torch.Tensor
    conflict: torch.Tensor
    best_anchor: torch.Tensor
    target_controls: torch.Tensor
    x0: torch.Tensor
    x_t: torch.Tensor
    flow_time: torch.Tensor
    target_velocity: torch.Tensor
    predicted_velocity: torch.Tensor


def best_of_a_anchor_loss(
    anchors: torch.Tensor,
    anchor_logits: torch.Tensor,
    target_controls: torch.Tensor,
    *,
    classification_weight: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Regress only the closest anchor and train logits to identify it."""

    target = target_controls[:, None].expand_as(anchors)
    per_anchor_error = F.smooth_l1_loss(
        anchors, target, reduction="none"
    ).mean(dim=(2, 3))
    best_anchor = per_anchor_error.argmin(dim=1)
    regression = per_anchor_error.gather(1, best_anchor[:, None]).mean()
    classification = F.cross_entropy(anchor_logits, best_anchor)
    total = regression + classification_weight * classification
    return total, regression, classification, best_anchor


def anchor_diversity_loss(anchors: torch.Tensor, temperature: float = 0.25) -> torch.Tensor:
    """Penalise collapsed anchors while leaving distant anchors almost untouched."""

    batch_size, anchor_count = anchors.shape[:2]
    if anchor_count < 2:
        return anchors.new_zeros(())
    flat = anchors.flatten(start_dim=2)
    distances = torch.cdist(flat, flat).square()
    off_diagonal = ~torch.eye(anchor_count, device=anchors.device, dtype=torch.bool)
    penalties = torch.exp(-distances / temperature)
    return penalties[:, off_diagonal].mean()


def rectified_flow_bridge(
    anchors: torch.Tensor,
    target_controls: torch.Tensor,
    *,
    noise_std: float,
    detach_anchor: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample x0, t, x_t and the constant target velocity x1-x0."""

    bridge_anchor = anchors.detach() if detach_anchor else anchors
    x0 = bridge_anchor + noise_std * torch.randn_like(bridge_anchor)
    target = target_controls[:, None].expand_as(anchors)
    flow_time = torch.rand(anchors.shape[:2], device=anchors.device, dtype=anchors.dtype)
    time = flow_time[:, :, None, None]
    x_t = (1.0 - time) * x0 + time * target
    target_velocity = target - x0
    return x0, target, flow_time, x_t, target_velocity


def compute_training_losses(
    *,
    model,
    ego: torch.Tensor,
    neighbors: torch.Tensor,
    map_lanes: torch.Tensor,
    target_controls: torch.Tensor,
    train_config: TrainConfig,
) -> LossBreakdown:
    """Run the entire visible training objective in one inspectable function."""

    agent_map, agent_agent, anchors, anchor_logits = model.flow_matching_condition(
        ego, neighbors, map_lanes
    )
    anchor, anchor_reg, anchor_cls, best_anchor = best_of_a_anchor_loss(
        anchors,
        anchor_logits,
        target_controls,
        classification_weight=train_config.anchor_classification_weight,
    )

    x0, target, flow_time, x_t, target_velocity = rectified_flow_bridge(
        anchors,
        target_controls,
        noise_std=train_config.anchor_noise,
        detach_anchor=train_config.detach_anchor_for_flow,
    )
    predicted_velocity = model.flow_vector_field(
        x_t, flow_time, agent_map, agent_agent
    )
    flow = F.mse_loss(predicted_velocity, target_velocity)

    diversity = anchor_diversity_loss(anchors)
    comfort = comfort_cost(anchors, dt=model.data_config.dt).mean()

    # Safety is evaluated on Flow-refined proposals, not merely raw anchors.
    # The planner still performs a hard rule check at inference time, while the
    # following losses make unsafe modes costly during learning as well.
    batch_size, anchor_count, steps, _ = anchors.shape
    refined_controls = model.integrate_flow_controls(
        anchors,
        agent_map,
        agent_agent,
        steps=train_config.safety_flow_steps,
    )
    assert isinstance(refined_controls, torch.Tensor)
    initial = ego[:, None, -1, :8].expand(-1, anchor_count, -1).reshape(-1, 8)
    trajectories = bicycle_model(
        refined_controls.reshape(batch_size * anchor_count, steps, 2),
        initial,
        dt=model.data_config.dt,
        wheelbase=model.data_config.wheelbase,
    ).view(batch_size, anchor_count, steps, 4)
    red_light = map_lanes[:, 0, 0, 7] > 0.5
    stop_line = (
        map_lanes[:, 0, 0, 8] * model.data_config.reference_length
    )
    red = red_light_violation_loss(
        trajectories[..., 0],
        stop_line[:, None],
        red_light[:, None],
        squared=True,
    ).mean()
    prediction = predict_neighbor_futures(
        neighbors, steps, dt=model.data_config.dt
    )
    conflict_zones = build_conflict_zones(
        map_lanes,
        reference_length=model.data_config.reference_length,
        radius=train_config.safety_distance,
    )
    dynamic_risk = dynamic_collision_and_conflict_cost(
        trajectories[..., :2],
        prediction,
        conflict_zones,
        safety_radius=train_config.safety_distance,
    )
    if train_config.safety_selection_temperature <= 0.0:
        raise ValueError("safety_selection_temperature must be positive")
    # Penalise risk primarily on candidates the learned score head is likely to
    # select.  Applying the same hard safety loss to every anchor collapses
    # useful proceed/yield/creep/stop diversity into universal braking.
    selection_weight = torch.softmax(
        anchor_logits / train_config.safety_selection_temperature, dim=1
    )
    collision = (dynamic_risk.collision_cost * selection_weight).sum(dim=1).mean()
    conflict = (dynamic_risk.conflict_cost * selection_weight).sum(dim=1).mean()

    total = (
        anchor
        + train_config.flow_weight * flow
        + train_config.diversity_weight * diversity
        + train_config.comfort_weight * comfort
        + train_config.red_light_weight * red
        + train_config.collision_weight * collision
        + train_config.conflict_weight * conflict
    )
    return LossBreakdown(
        total=total,
        anchor=anchor,
        anchor_regression=anchor_reg,
        anchor_classification=anchor_cls,
        flow=flow,
        diversity=diversity,
        comfort=comfort,
        red_light=red,
        collision=collision,
        conflict=conflict,
        best_anchor=best_anchor,
        target_controls=target_controls,
        x0=x0,
        x_t=x_t,
        flow_time=flow_time,
        target_velocity=target_velocity,
        predicted_velocity=predicted_velocity,
    )
