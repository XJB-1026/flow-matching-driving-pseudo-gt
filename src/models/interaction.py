"""Kinematic interaction features and transparent future hypotheses.

The tutorial deliberately does *not* use the dataset's future-agent labels at
planning time.  Instead, it creates a small, explicit uncertainty envelope
from the observed state of each neighbouring agent.  This is not a learned
forecaster; it is a readable continue / brake / accelerate hypothesis set that
lets the planner reason about same-time occupancy of an intersection zone.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


INTERACTION_FEATURE_NAMES: tuple[str, ...] = (
    "rel_x",
    "rel_y",
    "rel_vx",
    "rel_vy",
    "distance",
    "closing_speed",
    "ttc",
    "ego_time_to_conflict",
    "agent_time_to_conflict",
    "conflict_time_gap",
    "route_conflict_distance",
    "simultaneous_conflict_occupancy",
    "agent_enters_conflict",
)
INTERACTION_FEATURE_DIM = len(INTERACTION_FEATURE_NAMES)

NEIGHBOR_MODE_NAMES: tuple[str, ...] = ("continue", "brake", "accelerate")


@dataclass(slots=True)
class NeighborFuturePrediction:
    """Small multimodal future envelope generated only from observations.

    ``trajectories`` has shape ``[B,N,M,T,2]``.  Mode 0 is exact
    constant-velocity extrapolation; subsequent modes express bounded braking
    and acceleration alternatives.  Invalid/padded agents have no valid mode.
    """

    trajectories: torch.Tensor
    mode_probabilities: torch.Tensor
    valid_agents: torch.Tensor
    valid_modes: torch.Tensor
    mode_names: tuple[str, ...]


def predict_neighbor_futures(
    neighbors: torch.Tensor,
    future_steps: int,
    *,
    dt: float = 0.1,
    mode_count: int = 3,
) -> NeighborFuturePrediction:
    """Create continue/brake/accelerate hypotheses from latest states.

    The mode probabilities are fixed priors, not confidence estimates.  They
    make the conservative safety rule inspectable while avoiding accidental use
    of ``neighbor_future`` (which is ground truth and must never enter the
    planner).
    """

    if neighbors.ndim != 4 or neighbors.shape[-1] < 5:
        raise ValueError("neighbors must be [B,N,H,>=5]")
    if future_steps <= 0:
        raise ValueError("future_steps must be positive")
    if not 1 <= mode_count <= len(NEIGHBOR_MODE_NAMES):
        raise ValueError(
            f"mode_count must be in [1,{len(NEIGHBOR_MODE_NAMES)}]"
        )

    latest = neighbors[:, :, -1]
    valid_agents = neighbors.abs().sum(dim=(2, 3)) > 1e-6
    position = latest[..., :2]
    velocity = latest[..., 3:5]
    speed = torch.linalg.vector_norm(velocity, dim=-1)

    # A stopped agent still has a usable heading.  Prefer velocity direction
    # when it exists, otherwise fall back to yaw from the observed state.
    yaw_direction = torch.stack(
        (torch.cos(latest[..., 2]), torch.sin(latest[..., 2])), dim=-1
    )
    velocity_direction = velocity / speed[..., None].clamp_min(1e-4)
    direction = torch.where(
        (speed > 1e-4)[..., None], velocity_direction, yaw_direction
    )

    accelerations = torch.tensor(
        (0.0, -1.8, 1.0), device=neighbors.device, dtype=neighbors.dtype
    )[:mode_count]
    times = (
        torch.arange(
            1, future_steps + 1, device=neighbors.device, dtype=neighbors.dtype
        )
        * dt
    )
    speed_by_mode = (
        speed[:, :, None, None]
        + accelerations[None, None, :, None] * times[None, None, None, :]
    ).clamp_min(0.0)
    # Integrating per-step speed keeps braking plausible.  For mode 0 this is
    # exactly the constant-velocity extrapolation x + v * t.
    travel = speed_by_mode.cumsum(dim=-1) * dt
    trajectories = (
        position[:, :, None, None, :]
        + direction[:, :, None, None, :] * travel[..., None]
    )
    trajectories = trajectories * valid_agents[:, :, None, None, None].to(
        trajectories.dtype
    )

    prior = torch.tensor(
        (0.55, 0.25, 0.20), device=neighbors.device, dtype=neighbors.dtype
    )[:mode_count]
    prior = prior / prior.sum()
    mode_probabilities = prior[None, None].expand(*valid_agents.shape, -1)
    mode_probabilities = mode_probabilities * valid_agents[:, :, None].to(
        mode_probabilities.dtype
    )
    valid_modes = valid_agents[:, :, None].expand(-1, -1, mode_count)

    return NeighborFuturePrediction(
        trajectories=trajectories,
        mode_probabilities=mode_probabilities,
        valid_agents=valid_agents,
        valid_modes=valid_modes,
        mode_names=NEIGHBOR_MODE_NAMES[:mode_count],
    )


def prediction_from_oracle_future(
    neighbor_future: torch.Tensor,
    neighbors: torch.Tensor,
) -> NeighborFuturePrediction:
    """Wrap dataset future labels for *evaluation only*, never planning."""

    if neighbor_future.ndim != 4 or neighbor_future.shape[-1] < 2:
        raise ValueError("neighbor_future must be [B,N,T,>=2]")
    if neighbors.shape[:2] != neighbor_future.shape[:2]:
        raise ValueError("neighbor_future and neighbors must share [B,N]")
    valid_agents = neighbors.abs().sum(dim=(2, 3)) > 1e-6
    trajectories = neighbor_future[..., :2].unsqueeze(2)
    valid_modes = valid_agents[:, :, None]
    mode_probabilities = valid_modes.to(trajectories.dtype)
    return NeighborFuturePrediction(
        trajectories=trajectories,
        mode_probabilities=mode_probabilities,
        valid_agents=valid_agents,
        valid_modes=valid_modes,
        mode_names=("oracle",),
    )


def build_conflict_zones(
    map_lanes: torch.Tensor,
    *,
    reference_length: float = 35.0,
    radius: float = 2.2,
) -> torch.Tensor:
    """Derive one compact intersection conflict zone from the ego-route map.

    The toy map stores a route stop-line coordinate at feature 8.  We snap that
    coordinate to the first (ego-route) polyline, producing ``[B,1,3]`` with
    ``x, y, radius``.  Real HD maps would provide multiple conflict polygons;
    keeping this approximation explicit makes the tutorial's boundary clear.
    """

    if map_lanes.ndim != 4 or map_lanes.shape[-1] < 9:
        raise ValueError("map_lanes must be [B,L,P,>=9]")
    route = map_lanes[:, 0, :, :2]
    stop_x = map_lanes[:, 0, 0, 8] * reference_length
    nearest = (route[..., 0] - stop_x[:, None]).abs().argmin(dim=1)
    center = route[torch.arange(route.shape[0], device=route.device), nearest]
    radius_tensor = torch.full_like(center[:, :1], radius)
    return torch.cat((center, radius_tensor), dim=-1).unsqueeze(1)


def _ego_route_future(
    ego: torch.Tensor,
    map_lanes: torch.Tensor,
    future_steps: int,
    *,
    dt: float,
) -> torch.Tensor:
    """Sample a nominal route-progress trajectory used only for risk features."""

    route = map_lanes[:, 0, :, :2]
    ego_position = ego[:, -1, :2]
    closest = torch.linalg.vector_norm(
        route - ego_position[:, None], dim=-1
    ).argmin(dim=1)
    segment_lengths = torch.linalg.vector_norm(
        route[:, 1:] - route[:, :-1], dim=-1
    )
    point_spacing = segment_lengths.mean(dim=1).clamp_min(1e-3)
    speed = torch.linalg.vector_norm(ego[:, -1, 3:5], dim=-1).clamp_min(0.25)
    times = (
        torch.arange(1, future_steps + 1, device=ego.device, dtype=ego.dtype)
        * dt
    )
    continuous_index = (
        closest[:, None].to(ego.dtype)
        + speed[:, None] * times / point_spacing[:, None]
    ).clamp(0.0, float(route.shape[1] - 1))
    lower = continuous_index.floor().long()
    upper = (lower + 1).clamp_max(route.shape[1] - 1)
    fraction = (continuous_index - lower.to(ego.dtype))[..., None]
    lower_points = torch.gather(route, 1, lower[..., None].expand(-1, -1, 2))
    upper_points = torch.gather(route, 1, upper[..., None].expand(-1, -1, 2))
    return lower_points + fraction * (upper_points - lower_points)


def build_interaction_features(
    ego: torch.Tensor,
    neighbors: torch.Tensor,
    map_lanes: torch.Tensor,
    *,
    future_steps: int,
    dt: float = 0.1,
    conflict_radius: float = 2.2,
) -> torch.Tensor:
    """Build current kinematics plus route-conflict timing features.

    Beyond TTC, each neighbour receives ego/agent ETA to the conflict zone,
    their time gap, closest same-time distance to the nominal ego route, and
    occupancy indicators.  All values come from history and map observations.
    """

    if ego.ndim != 3 or ego.shape[-1] < 5:
        raise ValueError(f"ego must be [B,H,>=5], got {tuple(ego.shape)}")
    if neighbors.ndim != 4 or neighbors.shape[-1] < 5:
        raise ValueError(
            f"neighbors must be [B,N,H,>=5], got {tuple(neighbors.shape)}"
        )
    if ego.shape[0] != neighbors.shape[0]:
        raise ValueError("ego and neighbors must share the batch dimension")

    ego_now = ego[:, -1]
    agent_now = neighbors[:, :, -1]
    rel_pos = agent_now[..., :2] - ego_now[:, None, :2]
    rel_vel = agent_now[..., 3:5] - ego_now[:, None, 3:5]
    distance = torch.linalg.vector_norm(rel_pos, dim=-1, keepdim=True)
    closing_speed = -(rel_pos * rel_vel).sum(dim=-1, keepdim=True) / distance.clamp_min(1e-3)
    ttc = torch.where(
        closing_speed > 0.05,
        distance / closing_speed.clamp_min(0.05),
        torch.full_like(distance, future_steps * dt + 1.0),
    )

    prediction = predict_neighbor_futures(neighbors, future_steps, dt=dt)
    zones = build_conflict_zones(map_lanes, radius=conflict_radius)
    centers = zones[..., :2]
    radii = zones[..., 2]
    ego_route = _ego_route_future(ego, map_lanes, future_steps, dt=dt)

    ego_zone_distance = torch.linalg.vector_norm(
        ego_route[:, :, None, :] - centers[:, None, :, :], dim=-1
    )  # [B,T,Z]
    ego_inside = ego_zone_distance <= radii[:, None, :]
    agent_zone_distance = torch.linalg.vector_norm(
        prediction.trajectories[:, :, :, :, None, :]
        - centers[:, None, None, None, :, :],
        dim=-1,
    )  # [B,N,M,T,Z]
    agent_inside = agent_zone_distance <= radii[:, None, None, None, :]

    times = (
        torch.arange(1, future_steps + 1, device=ego.device, dtype=ego.dtype)
        * dt
    )
    horizon = float(future_steps * dt)
    ego_entry_by_zone = torch.where(
        ego_inside,
        times[None, :, None],
        torch.full_like(ego_zone_distance, horizon + dt),
    ).amin(dim=1)
    ego_enters = ego_inside.any(dim=(1, 2))
    ego_eta = ego_entry_by_zone.amin(dim=1).masked_fill(~ego_enters, horizon)

    agent_entry_by_zone = torch.where(
        agent_inside,
        times[None, None, None, :, None],
        torch.full_like(agent_zone_distance, horizon + dt),
    ).amin(dim=3)
    agent_enters_by_mode = agent_inside.any(dim=(3, 4)) & prediction.valid_modes
    agent_eta_by_mode = agent_entry_by_zone.amin(dim=-1).masked_fill(
        ~agent_enters_by_mode, horizon
    )
    agent_enters = agent_enters_by_mode.any(dim=2)
    agent_eta = agent_eta_by_mode.amin(dim=2)
    time_gap = (agent_eta - ego_eta[:, None]).abs()

    route_distance = torch.linalg.vector_norm(
        prediction.trajectories - ego_route[:, None, None], dim=-1
    ).amin(dim=(2, 3)).unsqueeze(-1)
    same_time_occupancy = (
        agent_inside & ego_inside[:, None, None]
    ).any(dim=(2, 3, 4)).unsqueeze(-1).to(ego.dtype)

    valid = prediction.valid_agents[..., None].to(ego.dtype)
    conflict_features = torch.cat(
        (
            (ego_eta[:, None, None] / max(horizon, dt)).expand_as(distance),
            (agent_eta / max(horizon, dt)).unsqueeze(-1),
            (time_gap / max(horizon, dt)).unsqueeze(-1),
            route_distance,
            same_time_occupancy,
            agent_enters.unsqueeze(-1).to(ego.dtype),
        ),
        dim=-1,
    )
    features = torch.cat(
        (rel_pos, rel_vel, distance, closing_speed, ttc, conflict_features), dim=-1
    )
    return features * valid
