"""A deliberately simple differentiable bicycle model.

The uploaded reference script recovers steering with the small-angle relation

    yaw_delta = speed / wheelbase * steering * dt

so this implementation uses the same relation rather than ``tan(steering)``.
That makes the toy trajectory-to-control inversion internally consistent.
"""

from __future__ import annotations

import torch


def bicycle_model(
    controls: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    dt: float = 0.1,
    wheelbase: float = 3.089,
) -> torch.Tensor:
    """Roll out a control sequence into future vehicle states.

    Parameters
    ----------
    controls:
        Tensor ``[B, T, 2]``.  Last dimension is
        ``(longitudinal acceleration, steering)``.
    initial_state:
        Tensor ``[B, >=5]`` containing at least
        ``(x, y, yaw, vx, vy, ...)``.

    Returns
    -------
    torch.Tensor
        Tensor ``[B, T, 4]`` with ``(x, y, yaw, speed)``.
    """

    if controls.ndim != 3 or controls.shape[-1] != 2:
        raise ValueError(f"controls must have shape [B,T,2], got {tuple(controls.shape)}")
    if initial_state.ndim != 2 or initial_state.shape[-1] < 5:
        raise ValueError(
            f"initial_state must have shape [B,>=5], got {tuple(initial_state.shape)}"
        )
    if controls.shape[0] != initial_state.shape[0]:
        raise ValueError("controls and initial_state must have the same batch size")

    x = initial_state[:, 0]
    y = initial_state[:, 1]
    yaw = initial_state[:, 2]
    speed = torch.hypot(initial_state[:, 3], initial_state[:, 4])

    states: list[torch.Tensor] = []
    for step in range(controls.shape[1]):
        acceleration = controls[:, step, 0]
        steering = controls[:, step, 1]

        # Semi-implicit update: update speed first, then pose.
        speed = torch.clamp(speed + acceleration * dt, min=0.0)
        yaw = yaw + speed * steering / wheelbase * dt
        x = x + speed * torch.cos(yaw) * dt
        y = y + speed * torch.sin(yaw) * dt
        states.append(torch.stack((x, y, yaw, speed), dim=-1))

    return torch.stack(states, dim=1)


def controls_from_ego_future(
    ego_history: torch.Tensor,
    ego_future: torch.Tensor,
    *,
    dt: float = 0.1,
    wheelbase: float = 3.089,
    max_acceleration: float = 5.0,
    max_steering: float = 0.6,
) -> torch.Tensor:
    """Recover toy ``(acceleration, steering)`` labels from future states.

    This mirrors the visible implementation in the uploaded training script.
    Real-world datasets normally require calibrated control signals or a robust
    optimisation-based trajectory-to-control fitting procedure.
    """

    if ego_history.ndim != 3 or ego_future.ndim != 3:
        raise ValueError("ego_history and ego_future must both be rank-3 tensors")
    if ego_history.shape[0] != ego_future.shape[0]:
        raise ValueError("ego_history and ego_future batch sizes must match")
    if ego_history.shape[-1] < 5 or ego_future.shape[-1] < 4:
        raise ValueError("history needs >=5 features and future needs >=4 features")

    current = ego_history[:, -1]
    initial_speed = torch.hypot(current[:, 3], current[:, 4])
    previous_speed = torch.cat(
        [initial_speed[:, None], ego_future[:, :-1, 3]], dim=1
    )
    acceleration = (ego_future[:, :, 3] - previous_speed) / dt

    previous_yaw = torch.cat(
        [current[:, 2:3], ego_future[:, :-1, 2]], dim=1
    )
    yaw_delta = torch.atan2(
        torch.sin(ego_future[:, :, 2] - previous_yaw),
        torch.cos(ego_future[:, :, 2] - previous_yaw),
    )
    safe_speed = ego_future[:, :, 3].clamp_min(0.1)
    steering = yaw_delta * wheelbase / (safe_speed * dt)

    return torch.stack(
        (
            acceleration.clamp(-max_acceleration, max_acceleration),
            steering.clamp(-max_steering, max_steering),
        ),
        dim=-1,
    )
