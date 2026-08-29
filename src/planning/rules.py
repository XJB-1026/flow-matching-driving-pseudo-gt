"""Differentiable rule costs and feasibility checks.

These functions are deliberately independent from the neural network so they
can be unit-tested with hand-constructed safe and violating trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from src.models.interaction import (
    NeighborFuturePrediction,
    build_conflict_zones,
    predict_neighbor_futures,
)


@dataclass(slots=True)
class CandidateRuleMetrics:
    lane_deviation: torch.Tensor
    min_distance: torch.Tensor
    collision_cost: torch.Tensor
    conflict_cost: torch.Tensor
    max_conflict_overlap: torch.Tensor
    red_light_cost: torch.Tensor
    comfort_cost: torch.Tensor
    progress: torch.Tensor
    feasible: torch.Tensor
    timewise_min_distance: torch.Tensor
    timewise_conflict_overlap: torch.Tensor


@dataclass(slots=True)
class DynamicRiskMetrics:
    """Same-time distance and conflict-zone occupancy metrics."""

    min_distance: torch.Tensor
    collision_cost: torch.Tensor
    expected_collision_cost: torch.Tensor
    conflict_cost: torch.Tensor
    max_conflict_overlap: torch.Tensor
    feasible: torch.Tensor
    timewise_min_distance: torch.Tensor
    timewise_conflict_overlap: torch.Tensor


def red_light_violation_loss(
    predicted_x: torch.Tensor,
    stop_line_x: torch.Tensor,
    red_light: torch.Tensor,
    *,
    margin: float = 0.0,
    squared: bool = True,
) -> torch.Tensor:
    """Penalise only positions that cross the stop line during a red light.

    ``predicted_x`` may contain arbitrary leading dimensions, with time in the
    last dimension.  ``stop_line_x`` and ``red_light`` are broadcastable to the
    non-time dimensions.
    """

    violation = F.relu(predicted_x - stop_line_x[..., None] + margin)
    if squared:
        violation = violation.square()
    return violation * red_light[..., None].to(violation.dtype)


def safe_distance_loss(
    actual_distance: torch.Tensor,
    safe_distance: float | torch.Tensor,
    *,
    squared: bool = False,
) -> torch.Tensor:
    """Penalise only distances below the desired safety margin."""

    penalty = F.relu(torch.as_tensor(safe_distance, device=actual_distance.device) - actual_distance)
    return penalty.square() if squared else penalty


def comfort_cost(controls: torch.Tensor, *, dt: float = 0.1) -> torch.Tensor:
    """Return per-candidate comfort cost from acceleration, steering and jerk."""

    acceleration = controls[..., 0]
    steering = controls[..., 1]
    first_acceleration = acceleration[..., :1]
    jerk = torch.diff(acceleration, dim=-1, prepend=first_acceleration) / dt
    return (
        0.12 * acceleration.square().mean(dim=-1)
        + 0.08 * jerk.square().mean(dim=-1)
        + 0.05 * steering.square().mean(dim=-1)
    )


def min_distance_to_reference(
    trajectories: torch.Tensor, ref_line: torch.Tensor
) -> torch.Tensor:
    """Distance of every trajectory point to the closest reference-line point.

    Parameters
    ----------
    trajectories: ``[B,C,T,4]``
    ref_line: ``[B,P,3]``
    """

    points = trajectories[..., :2]
    reference = ref_line[:, None, None, :, :2]
    distances = torch.linalg.vector_norm(points[..., None, :] - reference, dim=-1)
    return distances.min(dim=-1).values


def dynamic_collision_and_conflict_cost(
    ego_candidates: torch.Tensor,
    prediction: NeighborFuturePrediction,
    conflict_zones: torch.Tensor,
    *,
    safety_radius: float = 2.2,
    occupancy_temperature: float = 0.25,
    hard_mode_probability: float = 0.05,
    conflict_overlap_threshold: float = 0.18,
) -> DynamicRiskMetrics:
    """Score collision and conflict-zone co-occupancy at matching times.

    ``ego_candidates[:, :, t]`` is compared only with
    ``prediction.trajectories[:, :, :, t]``.  Therefore two paths that cross
    geometrically at different arrival times stay safe, whereas two actors
    simultaneously occupying the explicit route conflict zone are rejected.
    """

    if ego_candidates.ndim != 4 or ego_candidates.shape[-1] != 2:
        raise ValueError("ego_candidates must be [B,C,T,2]")
    if prediction.trajectories.ndim != 5 or prediction.trajectories.shape[-1] != 2:
        raise ValueError("prediction.trajectories must be [B,N,M,T,2]")
    if prediction.trajectories.shape[0] != ego_candidates.shape[0]:
        raise ValueError("ego candidates and prediction must share batch size")
    if prediction.trajectories.shape[3] != ego_candidates.shape[2]:
        raise ValueError("ego candidates and prediction must share future length")
    if conflict_zones.ndim != 3 or conflict_zones.shape[-1] != 3:
        raise ValueError("conflict_zones must be [B,Z,3]")
    if conflict_zones.shape[0] != ego_candidates.shape[0]:
        raise ValueError("ego candidates and conflict zones must share batch size")

    # [B,C,N,M,T]; the T axis is intentionally shared, never cross-paired.
    pair_distance = torch.linalg.vector_norm(
        ego_candidates[:, :, None, None] - prediction.trajectories[:, None],
        dim=-1,
    )
    hard_modes = prediction.valid_modes & (
        prediction.mode_probabilities >= hard_mode_probability
    )
    valid_pair = hard_modes[:, None, :, :, None]
    masked_distance = pair_distance.masked_fill(~valid_pair, float("inf"))
    timewise_min_distance = masked_distance.amin(dim=(2, 3))
    min_distance = timewise_min_distance.amin(dim=-1)

    collision_by_mode = F.relu(safety_radius - pair_distance).square().amax(dim=-1)
    collision_cost = collision_by_mode.masked_fill(
        ~hard_modes[:, None], 0.0
    ).amax(dim=(2, 3))
    expected_collision_cost = (
        collision_by_mode * prediction.mode_probabilities[:, None]
    ).sum(dim=-1).amax(dim=2)

    centers = conflict_zones[..., :2]
    radii = conflict_zones[..., 2]
    ego_zone_distance = torch.linalg.vector_norm(
        ego_candidates[:, :, :, None, :] - centers[:, None, None, :, :], dim=-1
    )  # [B,C,T,Z]
    agent_zone_distance = torch.linalg.vector_norm(
        prediction.trajectories[:, :, :, :, None, :]
        - centers[:, None, None, None, :, :],
        dim=-1,
    )  # [B,N,M,T,Z]
    ego_occupancy = torch.sigmoid(
        (radii[:, None, None, :] - ego_zone_distance) / occupancy_temperature
    )
    agent_occupancy = torch.sigmoid(
        (radii[:, None, None, None, :] - agent_zone_distance)
        / occupancy_temperature
    )
    occupancy_overlap = (
        ego_occupancy[:, :, None, None] * agent_occupancy[:, None]
    )  # [B,C,N,M,T,Z]
    occupancy_overlap = occupancy_overlap.masked_fill(
        ~hard_modes[:, None, :, :, None, None], 0.0
    )
    timewise_conflict_overlap = occupancy_overlap.amax(dim=(2, 3, 5))
    max_conflict_overlap = timewise_conflict_overlap.amax(dim=-1)
    conflict_cost = max_conflict_overlap.square()

    feasible = (
        (min_distance >= safety_radius)
        & (max_conflict_overlap < conflict_overlap_threshold)
    )
    return DynamicRiskMetrics(
        min_distance=min_distance,
        collision_cost=collision_cost,
        expected_collision_cost=expected_collision_cost,
        conflict_cost=conflict_cost,
        max_conflict_overlap=max_conflict_overlap,
        feasible=feasible,
        timewise_min_distance=timewise_min_distance,
        timewise_conflict_overlap=timewise_conflict_overlap,
    )


def constant_velocity_neighbor_future(
    neighbors: torch.Tensor,
    future_steps: int,
    *,
    dt: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible view of mode 0 from the future hypotheses."""

    prediction = predict_neighbor_futures(
        neighbors, future_steps, dt=dt, mode_count=1
    )
    return prediction.trajectories[:, :, 0], prediction.valid_agents


def evaluate_candidate_rules(
    trajectories: torch.Tensor,
    controls: torch.Tensor,
    neighbors: torch.Tensor,
    map_lanes: torch.Tensor,
    ref_line: torch.Tensor,
    *,
    dt: float = 0.1,
    reference_length: float = 35.0,
    collision_distance: float = 2.2,
    lane_margin: float = 0.35,
    neighbor_prediction: NeighborFuturePrediction | None = None,
    conflict_zones: torch.Tensor | None = None,
) -> CandidateRuleMetrics:
    """Compute interpretable costs and a hard feasibility mask."""

    if trajectories.ndim != 4:
        raise ValueError("trajectories must be [B,C,T,4]")
    batch_size, candidate_count, future_steps, _ = trajectories.shape

    point_lane_distance = min_distance_to_reference(trajectories, ref_line)
    lane_deviation = point_lane_distance.max(dim=-1).values
    lane_width = map_lanes[:, 0, 0, 4]
    lane_limit = lane_width[:, None] / 2.0 + lane_margin

    prediction = (
        neighbor_prediction
        if neighbor_prediction is not None
        else predict_neighbor_futures(neighbors, future_steps, dt=dt)
    )
    zones = (
        conflict_zones
        if conflict_zones is not None
        else build_conflict_zones(
            map_lanes,
            reference_length=reference_length,
            radius=collision_distance,
        )
    )
    dynamic_risk = dynamic_collision_and_conflict_cost(
        trajectories[..., :2],
        prediction,
        zones,
        safety_radius=collision_distance,
    )
    min_distance = dynamic_risk.min_distance
    collision_cost = dynamic_risk.collision_cost
    conflict_cost = dynamic_risk.conflict_cost

    red_light = map_lanes[:, 0, 0, 7] > 0.5
    stop_line_x = map_lanes[:, 0, 0, 8] * reference_length
    red_loss_by_time = red_light_violation_loss(
        trajectories[..., 0],
        stop_line_x[:, None],
        red_light[:, None],
        squared=True,
    )
    red_light_cost = red_loss_by_time.max(dim=-1).values

    comfort = comfort_cost(controls, dt=dt)

    # Progress is approximated by the closest reference-line index reached.
    final_xy = trajectories[:, :, -1, :2]
    final_distances = torch.linalg.vector_norm(
        final_xy[:, :, None] - ref_line[:, None, :, :2], dim=-1
    )
    closest_index = final_distances.argmin(dim=-1)
    progress = closest_index.to(trajectories.dtype) / max(1, ref_line.shape[1] - 1)

    control_bounds_ok = (
        (controls[..., 0].abs() <= 5.0 + 1e-4).all(dim=-1)
        & (controls[..., 1].abs() <= 0.6 + 1e-4).all(dim=-1)
    )
    feasible = (
        (lane_deviation <= lane_limit)
        & dynamic_risk.feasible
        & (red_light_cost <= 1e-4)
        & control_bounds_ok
    )

    return CandidateRuleMetrics(
        lane_deviation=lane_deviation,
        min_distance=min_distance,
        collision_cost=collision_cost,
        conflict_cost=conflict_cost,
        max_conflict_overlap=dynamic_risk.max_conflict_overlap,
        red_light_cost=red_light_cost,
        comfort_cost=comfort,
        progress=progress,
        feasible=feasible,
        timewise_min_distance=dynamic_risk.timewise_min_distance,
        timewise_conflict_overlap=dynamic_risk.timewise_conflict_overlap,
    )
