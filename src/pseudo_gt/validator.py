"""Independent pseudo-GT quality validation with non-compensable hard gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import torch

from src.models.interaction import build_conflict_zones, prediction_from_oracle_future
from src.planning.bicycle_model import bicycle_model
from src.planning.rules import evaluate_candidate_rules
from src.pseudo_gt.contracts import AdaptedScenario, TeacherCandidate, ValidatedCandidate
from src.pseudo_gt.geometry import wrap_angle


@dataclass(frozen=True, slots=True)
class RewardAndConstraintSpec:
    """Versioned acceptance thresholds and soft quality weights.

    Hard conditions are evaluated as a logical conjunction.  The soft score is
    computed separately and can never turn a hard failure into an accepted
    candidate.
    """

    version: str = "quality_constraints.v1"
    min_clearance_m: float = 2.2
    lane_margin_m: float = 0.35
    max_acceleration_mps2: float = 5.0
    max_steering_rad: float = 0.6
    max_curvature_inv_m: float = 0.30
    max_lateral_acceleration_mps2: float = 4.5
    max_jerk_mps3: float = 8.0
    max_rollout_position_error_m: float = 0.05
    max_rollout_yaw_error_rad: float = 0.02
    max_rollout_speed_error_mps: float = 0.10
    conflict_overlap_threshold: float = 0.18
    min_quality_score: float = 0.20
    progress_weight: float = 0.30
    clearance_weight: float = 0.25
    lane_weight: float = 0.15
    comfort_weight: float = 0.15
    energy_weight: float = 0.10
    smoothness_weight: float = 0.05

    def __post_init__(self) -> None:
        positive_fields = {
            "min_clearance_m": self.min_clearance_m,
            "max_acceleration_mps2": self.max_acceleration_mps2,
            "max_steering_rad": self.max_steering_rad,
            "max_curvature_inv_m": self.max_curvature_inv_m,
            "max_lateral_acceleration_mps2": self.max_lateral_acceleration_mps2,
            "max_jerk_mps3": self.max_jerk_mps3,
            "conflict_overlap_threshold": self.conflict_overlap_threshold,
            "max_rollout_position_error_m": self.max_rollout_position_error_m,
            "max_rollout_yaw_error_rad": self.max_rollout_yaw_error_rad,
            "max_rollout_speed_error_mps": self.max_rollout_speed_error_mps,
        }
        invalid = [
            name
            for name, value in positive_fields.items()
            if not np.isfinite(value) or value <= 0.0
        ]
        if invalid:
            raise ValueError(f"constraint thresholds must be positive: {invalid}")
        if not np.isfinite(self.lane_margin_m) or self.lane_margin_m < 0.0:
            raise ValueError("lane_margin_m must be non-negative")
        if not np.isfinite(self.min_quality_score) or not (
            0.0 <= self.min_quality_score <= 1.0
        ):
            raise ValueError("min_quality_score must be in [0,1]")
        weights = (
            self.progress_weight,
            self.clearance_weight,
            self.lane_weight,
            self.comfort_weight,
            self.energy_weight,
            self.smoothness_weight,
        )
        if (
            any(not np.isfinite(weight) or weight < 0.0 for weight in weights)
            or sum(weights) <= 0.0
        ):
            raise ValueError("soft quality weights must be non-negative with positive sum")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HARD_CONSTRAINT_KEYS = (
    "collision_free",
    "initial_state_collision_free",
    "conflict_free",
    "inside_drivable_corridor",
    "red_light_compliant",
    "control_bounds",
    "curvature_feasible",
    "jerk_feasible",
    "rollover_proxy_safe",
    "dynamics_rollout_consistent",
)


def hard_constraints_from_metrics(
    spec: RewardAndConstraintSpec | Mapping[str, Any],
    metrics: Mapping[str, float],
) -> dict[str, bool]:
    """Reconstruct the canonical v1 hard gate from persisted metrics."""

    def threshold(name: str) -> float:
        value = getattr(spec, name) if isinstance(spec, RewardAndConstraintSpec) else spec[name]
        return float(value)

    required_metrics = {
        "min_clearance_m",
        "initial_min_clearance_m",
        "lane_deviation_m",
        "lane_limit_m",
        "collision_cost",
        "max_conflict_overlap",
        "red_light_cost",
        "rollout_position_error_m",
        "rollout_yaw_error_rad",
        "rollout_speed_error_mps",
        "max_abs_acceleration_mps2",
        "max_abs_steering_rad",
        "max_abs_jerk_mps3",
        "max_abs_curvature_inv_m",
        "max_lateral_acceleration_mps2",
    }
    missing = required_metrics.difference(metrics)
    if missing:
        raise ValueError(f"validation metrics missing hard-gate fields: {sorted(missing)}")
    values = {name: float(metrics[name]) for name in required_metrics}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("hard-gate metrics must be finite")

    return {
        "collision_free": values["min_clearance_m"]
        >= threshold("min_clearance_m")
        and values["collision_cost"] <= 1e-8,
        "initial_state_collision_free": values["initial_min_clearance_m"]
        >= threshold("min_clearance_m"),
        "conflict_free": values["max_conflict_overlap"]
        < threshold("conflict_overlap_threshold"),
        "inside_drivable_corridor": values["lane_deviation_m"]
        <= values["lane_limit_m"],
        "red_light_compliant": values["red_light_cost"] <= 1e-4,
        "control_bounds": values["max_abs_acceleration_mps2"]
        <= threshold("max_acceleration_mps2") + 1e-5
        and values["max_abs_steering_rad"]
        <= threshold("max_steering_rad") + 1e-5,
        "curvature_feasible": values["max_abs_curvature_inv_m"]
        <= threshold("max_curvature_inv_m"),
        "jerk_feasible": values["max_abs_jerk_mps3"]
        <= threshold("max_jerk_mps3"),
        "rollover_proxy_safe": values["max_lateral_acceleration_mps2"]
        <= threshold("max_lateral_acceleration_mps2"),
        "dynamics_rollout_consistent": values["rollout_position_error_m"]
        <= threshold("max_rollout_position_error_m")
        and values["rollout_yaw_error_rad"]
        <= threshold("max_rollout_yaw_error_rad")
        and values["rollout_speed_error_mps"]
        <= threshold("max_rollout_speed_error_mps"),
    }


class PseudoGTValidator:
    """Validate candidates using metrics that are not the teacher objective."""

    name = "independent_oracle_future_validator"
    version = "1.0.0"

    def __init__(
        self,
        *,
        spec: RewardAndConstraintSpec | None = None,
        dt: float = 0.1,
        reference_length: float = 35.0,
        wheelbase: float = 3.089,
    ) -> None:
        self.spec = spec or RewardAndConstraintSpec()
        self.dt = float(dt)
        self.reference_length = float(reference_length)
        self.wheelbase = float(wheelbase)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if not np.isfinite(self.reference_length) or self.reference_length <= 0.0:
            raise ValueError("reference_length must be positive")
        if not np.isfinite(self.wheelbase) or self.wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive")

    def configuration(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "dt": self.dt,
            "reference_length": self.reference_length,
            "wheelbase": self.wheelbase,
            "constraint_spec": self.spec.to_dict(),
            "future_source": "teacher_only_fixed_oracle_neighbor_future",
            "uses_teacher_proposal_prior": False,
        }

    def validate(
        self,
        scenario: AdaptedScenario,
        candidates: list[TeacherCandidate],
    ) -> list[ValidatedCandidate]:
        if not candidates:
            return []
        future_steps = scenario.neighbor_future.shape[1]
        for candidate in candidates:
            if candidate.controls.shape != (future_steps, 2):
                raise ValueError(
                    f"candidate controls must be [{future_steps},2], got "
                    f"{candidate.controls.shape}"
                )
            if candidate.trajectory.shape != (future_steps, 4):
                raise ValueError(
                    f"candidate trajectory must be [{future_steps},4], got "
                    f"{candidate.trajectory.shape}"
                )
            if not np.isfinite(candidate.controls).all() or not np.isfinite(
                candidate.trajectory
            ).all():
                raise ValueError("candidate controls and trajectory must be finite")

        controls = torch.from_numpy(np.stack([item.controls for item in candidates]))
        trajectories = torch.from_numpy(
            np.stack([item.trajectory for item in candidates])
        )
        controls = controls.float().unsqueeze(0)
        trajectories = trajectories.float().unsqueeze(0)
        neighbors = torch.from_numpy(scenario.neighbors_history).float().unsqueeze(0)
        map_lanes = torch.from_numpy(scenario.map_lanes).float().unsqueeze(0)
        reference_line = torch.from_numpy(scenario.reference_line).float().unsqueeze(0)
        oracle_future = torch.from_numpy(scenario.neighbor_future).float().unsqueeze(0)
        oracle_prediction = prediction_from_oracle_future(oracle_future, neighbors)
        conflict_zones = build_conflict_zones(
            map_lanes,
            reference_length=self.reference_length,
            radius=self.spec.min_clearance_m,
        )
        rule_metrics = evaluate_candidate_rules(
            trajectories,
            controls,
            neighbors,
            map_lanes,
            reference_line,
            dt=self.dt,
            reference_length=self.reference_length,
            collision_distance=self.spec.min_clearance_m,
            lane_margin=self.spec.lane_margin_m,
            neighbor_prediction=oracle_prediction,
            conflict_zones=conflict_zones,
        )
        initial_state = torch.from_numpy(scenario.ego_history[-1:, :8]).float()
        reconstructed = bicycle_model(
            controls[0],
            initial_state.expand(len(candidates), -1),
            dt=self.dt,
            wheelbase=self.wheelbase,
        ).cpu().numpy()

        results: list[ValidatedCandidate] = []
        lane_width = float(scenario.map_lanes[0, 0, 4])
        lane_limit = lane_width / 2.0 + self.spec.lane_margin_m
        initial_min_clearance = self._initial_min_clearance(scenario)
        for index, candidate in enumerate(candidates):
            trajectory = candidate.trajectory
            controls_np = candidate.controls
            derived = self._derived_metrics(scenario, trajectory, controls_np)
            rollout_position_error = float(
                np.linalg.norm(reconstructed[index, :, :2] - trajectory[:, :2], axis=-1).max()
            )
            rollout_yaw_error = float(
                np.abs(
                    wrap_angle(reconstructed[index, :, 2] - trajectory[:, 2])
                ).max()
            )
            rollout_speed_error = float(
                np.abs(reconstructed[index, :, 3] - trajectory[:, 3]).max()
            )
            min_distance = self._finite_metric(
                float(rule_metrics.min_distance[0, index]), fallback=1_000_000.0
            )
            lane_deviation = float(rule_metrics.lane_deviation[0, index])
            collision_cost = float(rule_metrics.collision_cost[0, index])
            conflict_overlap = float(rule_metrics.max_conflict_overlap[0, index])
            red_light_cost = float(rule_metrics.red_light_cost[0, index])
            comfort = float(rule_metrics.comfort_cost[0, index])
            progress = float(rule_metrics.progress[0, index])

            metrics = {
                "min_clearance_m": min_distance,
                "initial_min_clearance_m": initial_min_clearance,
                "lane_deviation_m": lane_deviation,
                "lane_limit_m": lane_limit,
                "collision_cost": collision_cost,
                "max_conflict_overlap": conflict_overlap,
                "red_light_cost": red_light_cost,
                "comfort_cost": comfort,
                "progress": progress,
                "rollout_position_error_m": rollout_position_error,
                "rollout_yaw_error_rad": rollout_yaw_error,
                "rollout_speed_error_mps": rollout_speed_error,
                **derived,
            }
            hard_constraints = hard_constraints_from_metrics(self.spec, metrics)
            hard_feasible = all(hard_constraints.values())
            quality_score = self._soft_quality(
                metrics,
                lane_limit=lane_limit,
                has_valid_neighbors=bool(
                    np.any(np.abs(scenario.neighbors_history) > 1e-6)
                ),
            )
            rejection_reasons = [
                name for name, passed in hard_constraints.items() if not passed
            ]
            if quality_score < self.spec.min_quality_score:
                rejection_reasons.append("quality_below_threshold")
            accepted = hard_feasible and quality_score >= self.spec.min_quality_score
            results.append(
                ValidatedCandidate(
                    candidate=candidate,
                    accepted=accepted,
                    hard_feasible=hard_feasible,
                    hard_constraints=hard_constraints,
                    metrics=metrics,
                    quality_score=quality_score,
                    rejection_reasons=tuple(rejection_reasons),
                )
            )
        return results

    def uncertainty(self, validated: list[ValidatedCandidate]) -> dict[str, float]:
        accepted = [item for item in validated if item.accepted]
        if not validated:
            return {
                "accepted_fraction": 0.0,
                "trajectory_disagreement_m": 0.0,
                "endpoint_std_m": 0.0,
                "quality_entropy": 0.0,
                "top_quality_margin": 0.0,
            }
        if not accepted:
            return {
                "accepted_fraction": 0.0,
                "trajectory_disagreement_m": 0.0,
                "endpoint_std_m": 0.0,
                "quality_entropy": 0.0,
                "top_quality_margin": 0.0,
            }

        trajectories = np.stack([item.candidate.trajectory[:, :2] for item in accepted])
        endpoint_std = float(np.linalg.norm(trajectories[:, -1].std(axis=0)))
        if len(accepted) > 1:
            pairwise: list[float] = []
            for left in range(len(accepted)):
                for right in range(left + 1, len(accepted)):
                    pairwise.append(
                        float(
                            np.linalg.norm(
                                trajectories[left] - trajectories[right], axis=-1
                            ).mean()
                        )
                    )
            disagreement = float(np.mean(pairwise))
        else:
            disagreement = 0.0

        qualities = np.asarray(
            [item.quality_score for item in accepted], dtype=np.float64
        )
        shifted = qualities - qualities.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        entropy = (
            float(
                -(probabilities * np.log(probabilities + 1e-12)).sum()
                / np.log(len(probabilities))
            )
            if len(probabilities) > 1
            else 0.0
        )
        sorted_quality = np.sort(qualities)[::-1]
        margin = (
            float(sorted_quality[0] - sorted_quality[1])
            if len(sorted_quality) > 1
            else 0.0
        )
        return {
            "accepted_fraction": len(accepted) / len(validated),
            "trajectory_disagreement_m": disagreement,
            "endpoint_std_m": endpoint_std,
            "quality_entropy": entropy,
            "top_quality_margin": margin,
        }

    def _derived_metrics(
        self,
        scenario: AdaptedScenario,
        trajectory: np.ndarray,
        controls: np.ndarray,
    ) -> dict[str, float]:
        initial = scenario.ego_history[-1]
        points = np.concatenate((initial[None, :2], trajectory[:, :2]), axis=0)
        yaw = np.concatenate((initial[None, 2], trajectory[:, 2]), axis=0)
        distances = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        yaw_delta = wrap_angle(np.diff(yaw))
        curvature = np.where(
            distances > 0.03,
            np.abs(yaw_delta) / np.maximum(distances, 0.03),
            0.0,
        )
        lateral_acceleration = trajectory[:, 3] ** 2 * curvature
        acceleration = controls[:, 0]
        ego_yaw = float(initial[2])
        current_longitudinal_acceleration = float(
            initial[5] * np.cos(ego_yaw) + initial[6] * np.sin(ego_yaw)
        )
        jerk = np.diff(
            np.concatenate(
                (
                    np.asarray([current_longitudinal_acceleration]),
                    acceleration,
                )
            )
        ) / self.dt
        energy = np.mean(np.abs(acceleration) * trajectory[:, 3])
        return {
            "max_abs_acceleration_mps2": float(np.max(np.abs(acceleration))),
            "max_abs_steering_rad": float(np.max(np.abs(controls[:, 1]))),
            "max_abs_jerk_mps3": float(np.max(np.abs(jerk))),
            "max_abs_curvature_inv_m": float(np.max(np.abs(curvature))),
            "max_lateral_acceleration_mps2": float(
                np.max(np.abs(lateral_acceleration))
            ),
            "energy_proxy": float(energy),
            "terminal_speed_mps": float(trajectory[-1, 3]),
        }

    @staticmethod
    def _initial_min_clearance(scenario: AdaptedScenario) -> float:
        valid = np.abs(scenario.neighbors_history).sum(axis=(1, 2)) > 1e-6
        if not np.any(valid):
            return 1_000_000.0
        ego_xy = scenario.ego_history[-1, :2]
        neighbor_xy = scenario.neighbors_history[valid, -1, :2]
        return float(np.linalg.norm(neighbor_xy - ego_xy[None], axis=-1).min())

    def _soft_quality(
        self,
        metrics: dict[str, float],
        *,
        lane_limit: float,
        has_valid_neighbors: bool,
    ) -> float:
        clearance_score = (
            float(
                np.clip(
                    (metrics["min_clearance_m"] - self.spec.min_clearance_m)
                    / max(self.spec.min_clearance_m * 2.0, 1e-6),
                    0.0,
                    1.0,
                )
            )
            if has_valid_neighbors
            else 1.0
        )
        lane_score = float(
            np.clip(1.0 - metrics["lane_deviation_m"] / max(lane_limit, 1e-6), 0.0, 1.0)
        )
        comfort_score = float(np.exp(-metrics["comfort_cost"]))
        energy_score = float(np.exp(-metrics["energy_proxy"] / 10.0))
        smoothness_score = float(
            np.exp(-metrics["max_abs_jerk_mps3"] / max(self.spec.max_jerk_mps3, 1e-6))
        )
        score = (
            self.spec.progress_weight * np.clip(metrics["progress"], 0.0, 1.0)
            + self.spec.clearance_weight * clearance_score
            + self.spec.lane_weight * lane_score
            + self.spec.comfort_weight * comfort_score
            + self.spec.energy_weight * energy_score
            + self.spec.smoothness_weight * smoothness_score
        )
        weight_sum = (
            self.spec.progress_weight
            + self.spec.clearance_weight
            + self.spec.lane_weight
            + self.spec.comfort_weight
            + self.spec.energy_weight
            + self.spec.smoothness_weight
        )
        return float(np.clip(score / max(weight_sum, 1e-8), 0.0, 1.0))

    @staticmethod
    def _finite_metric(value: float, *, fallback: float) -> float:
        return value if np.isfinite(value) else fallback
