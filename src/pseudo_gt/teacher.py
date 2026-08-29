"""Replaceable trajectory teachers and multi-candidate generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.planning.bicycle_model import bicycle_model
from src.pseudo_gt.contracts import TeacherCandidate, TeacherScene, TrajectoryTeacher
from src.pseudo_gt.geometry import wrap_angle


@dataclass(slots=True)
class KinematicSearchTeacher:
    """Fixture teacher that searches transparent longitudinal intent profiles.

    This is deliberately not presented as an expert policy.  It proposes
    proceed/yield/creep/stop controls using only current world-state and route
    geometry.  An independent validator using the held-out neighbour future
    decides whether any proposal may become pseudo-GT.
    """

    dt: float = 0.1
    wheelbase: float = 3.089
    max_acceleration: float = 5.0
    max_steering: float = 0.6
    max_jerk: float = 7.0
    name: str = "kinematic_search_fixture"
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        numeric_configuration = {
            "dt": self.dt,
            "wheelbase": self.wheelbase,
            "max_acceleration": self.max_acceleration,
            "max_steering": self.max_steering,
            "max_jerk": self.max_jerk,
        }
        invalid = [
            name
            for name, value in numeric_configuration.items()
            if not np.isfinite(value) or value <= 0.0
        ]
        if invalid:
            raise ValueError(f"teacher dynamics configuration must be positive: {invalid}")

    def configuration(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "wheelbase": self.wheelbase,
            "max_acceleration": self.max_acceleration,
            "max_steering": self.max_steering,
            "max_jerk": self.max_jerk,
            "uses_rule_ego_baseline": False,
            "uses_oracle_neighbor_future": False,
            "intentions": ["proceed", "yield", "creep", "stop"],
        }

    def generate(
        self,
        scene: TeacherScene,
        *,
        count: int,
        seed: int,
    ) -> list[TeacherCandidate]:
        if count <= 0:
            raise ValueError("count must be positive")
        if scene.ego_history.ndim != 2 or scene.ego_history.shape[-1] < 5:
            raise ValueError("ego_history must be [H,>=5]")
        if scene.reference_line.ndim != 2 or scene.reference_line.shape[-1] < 3:
            raise ValueError("reference_line must be [P,>=3]")

        future_steps = self._future_steps(scene)
        modes = ("proceed", "yield", "creep", "stop")
        candidates: list[TeacherCandidate] = []
        for candidate_index in range(count):
            candidate_seed = seed + 7_919 * candidate_index
            rng = np.random.default_rng(candidate_seed)
            mode = modes[candidate_index % len(modes)]
            acceleration = self._longitudinal_profile(
                mode,
                initial_speed=float(
                    np.hypot(scene.ego_history[-1, 3], scene.ego_history[-1, 4])
                ),
                future_steps=future_steps,
                rng=rng,
            )
            controls = self._route_following_controls(
                acceleration,
                scene.ego_history[-1],
                scene.reference_line,
                rng=rng,
            )
            initial = torch.from_numpy(scene.ego_history[-1:, :8]).float()
            trajectory = bicycle_model(
                torch.from_numpy(controls[None]).float(),
                initial,
                dt=self.dt,
                wheelbase=self.wheelbase,
            )[0].cpu().numpy()
            candidates.append(
                TeacherCandidate(
                    candidate_id=f"{scene.scene_id}:candidate:{candidate_index:03d}",
                    mode=mode,
                    seed=candidate_seed,
                    controls=controls,
                    trajectory=trajectory.astype(np.float32),
                    future_assumption="observed_world_state_only",
                    proposal_prior=1.0 / count,
                )
            )
        return candidates

    @staticmethod
    def _future_steps(scene: TeacherScene) -> int:
        if scene.future_steps <= 0:
            raise ValueError("scene future_steps must be positive")
        return int(scene.future_steps)

    def _longitudinal_profile(
        self,
        mode: str,
        *,
        initial_speed: float,
        future_steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        horizon = future_steps * self.dt
        acceleration = np.zeros(future_steps, dtype=np.float32)
        if mode == "proceed":
            acceleration[:] = rng.uniform(-0.12, 0.35)
            active_steps = future_steps
        elif mode == "yield":
            target_speed = rng.uniform(1.0, min(2.2, max(1.1, initial_speed)))
            duration = rng.uniform(0.55, 0.78) * horizon
            active_steps = min(future_steps, max(1, int(np.ceil(duration / self.dt))))
            acceleration[:active_steps] = (target_speed - initial_speed) / duration
        elif mode == "creep":
            target_speed = rng.uniform(0.55, 1.15)
            duration = rng.uniform(0.45, 0.68) * horizon
            active_steps = min(future_steps, max(1, int(np.ceil(duration / self.dt))))
            acceleration[:active_steps] = (target_speed - initial_speed) / duration
        elif mode == "stop":
            duration = rng.uniform(0.62, 0.82) * horizon
            active_steps = min(future_steps, max(1, int(np.ceil(duration / self.dt))))
            acceleration[:active_steps] = -initial_speed / max(duration, self.dt)
        else:
            raise ValueError(f"unknown teacher mode: {mode}")

        phase = rng.uniform(0.0, np.pi)
        smooth_variation = 0.025 * np.sin(
            np.arange(future_steps, dtype=np.float32) * self.dt * 0.7 + phase
        )
        acceleration[:active_steps] += smooth_variation[:active_steps]
        desired = np.clip(
            acceleration, -self.max_acceleration, self.max_acceleration
        )
        smoothed = np.zeros_like(desired)
        previous = 0.0
        max_delta = self.max_jerk * self.dt
        for step, value in enumerate(desired):
            previous += float(np.clip(value - previous, -max_delta, max_delta))
            smoothed[step] = previous
        return smoothed.astype(np.float32)

    def _route_following_controls(
        self,
        acceleration: np.ndarray,
        initial_state: np.ndarray,
        reference_line: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        x, y, yaw = map(float, initial_state[:3])
        speed = float(np.hypot(initial_state[3], initial_state[4]))
        controls = np.zeros((len(acceleration), 2), dtype=np.float32)
        steering_bias = float(rng.normal(0.0, 0.004))

        for step, longitudinal_acceleration in enumerate(acceleration):
            speed = max(0.0, speed + float(longitudinal_acceleration) * self.dt)
            distances = np.linalg.norm(
                reference_line[:, :2] - np.array((x, y), dtype=np.float32), axis=1
            )
            nearest = int(np.argmin(distances))
            lookahead = min(len(reference_line) - 1, nearest + 2)
            desired_yaw = float(reference_line[lookahead, 2])
            yaw_error = float(wrap_angle(desired_yaw - yaw))
            desired_yaw_step = float(np.clip(yaw_error, -0.055, 0.055))
            steering = desired_yaw_step * self.wheelbase / (
                max(speed, 0.25) * self.dt
            )
            steering = float(
                np.clip(
                    steering + steering_bias,
                    -0.92 * self.max_steering,
                    0.92 * self.max_steering,
                )
            )
            controls[step] = (longitudinal_acceleration, steering)
            yaw += speed * steering / self.wheelbase * self.dt
            x += speed * np.cos(yaw) * self.dt
            y += speed * np.sin(yaw) * self.dt
        return controls


@dataclass(slots=True)
class CandidateGenerator:
    """Generate K candidates with deterministic per-scene seed diversity."""

    teacher: TrajectoryTeacher
    candidate_count: int = 8
    base_seed: int = 17

    def __post_init__(self) -> None:
        if self.candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        if not isinstance(self.teacher, TrajectoryTeacher):
            raise TypeError("teacher must implement the TrajectoryTeacher protocol")

    def generate(self, scene: TeacherScene, *, source_index: int) -> list[TeacherCandidate]:
        generation_seed = self.base_seed + 1_009 * int(source_index)
        candidates = self.teacher.generate(
            scene,
            count=self.candidate_count,
            seed=generation_seed,
        )
        if len(candidates) != self.candidate_count:
            raise RuntimeError(
                f"teacher returned {len(candidates)} candidates, expected {self.candidate_count}"
            )
        identifiers = {candidate.candidate_id for candidate in candidates}
        if len(identifiers) != len(candidates):
            raise RuntimeError("teacher candidate identifiers must be unique")
        return candidates
