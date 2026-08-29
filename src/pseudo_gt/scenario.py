"""Scenario adaptation and counterfactual eligibility checks."""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

import numpy as np

from src.data.toy_dataset import ToyDataset
from src.pseudo_gt.contracts import AdaptedScenario, EligibilityDecision, FeatureContract


TOY_COORDINATE_FRAME = {
    "name": "scene_local_ego_at_current_time",
    "units": {"position": "m", "yaw": "rad", "time": "s"},
    "axes": "x_forward_y_left_yaw_counterclockwise",
    "origin": "current_ego_rear_axle",
    "source_transform": "identity_already_local",
}

RAW_SENSOR_MODALITIES = frozenset(
    {
        "camera",
        "camera_rgb",
        "lidar",
        "lidar_point_cloud",
        "raw_sensor",
        "ego_centric_sensor_frames",
    }
)
KNOWN_OBSERVATION_MODALITIES = RAW_SENSOR_MODALITIES | {
    "vector_world_state",
    "reprojectable_bev",
}


def observation_capability_errors(
    *,
    modality: str,
    sensor_frames_present: bool,
    sensor_reconstruction_available: bool,
    occupancy_available: bool,
    occupancy_frame: str,
    occupancy_reprojection_available: bool,
) -> tuple[str, ...]:
    """Return conservative capability errors for the current sidecar.

    The repository can materialize only vector/world-state observations.  The
    boolean reconstruction fields document future integration points; they do
    not stand in for a renderer, an OCC payload, or transform lineage.
    """

    errors: list[str] = []
    if modality not in KNOWN_OBSERVATION_MODALITIES:
        errors.append("unsupported_observation_modality")

    is_raw_sensor = modality in RAW_SENSOR_MODALITIES or sensor_frames_present
    if is_raw_sensor and not sensor_reconstruction_available:
        errors.append("sensor_observation_cannot_be_reconstructed_for_new_ego_pose")
    if is_raw_sensor:
        errors.append("raw_sensor_reconstruction_not_implemented")

    if not occupancy_available:
        if occupancy_frame != "none":
            errors.append("occupancy_frame_must_be_none_when_unavailable")
        if occupancy_reprojection_available:
            errors.append("occupancy_reprojection_cannot_exist_without_occupancy")
    else:
        supported_occupancy_frames = {
            "world",
            "map",
            "scene_local",
            "ego",
            "ego_centric",
            "vehicle_local",
        }
        if occupancy_frame not in supported_occupancy_frames:
            errors.append("occupancy_frame_is_invalid")
        if (
            occupancy_frame in {"ego", "ego_centric", "vehicle_local"}
            and not occupancy_reprojection_available
        ):
            errors.append("local_occupancy_requires_reprojection")
        errors.append("occupancy_reprojection_and_validation_not_implemented")

    if modality == "reprojectable_bev":
        if not occupancy_available:
            errors.append("reprojectable_bev_requires_occupancy_payload")
        if not occupancy_reprojection_available:
            errors.append("reprojectable_bev_requires_reprojection")
        errors.append("reprojectable_bev_materialization_not_implemented")

    return tuple(dict.fromkeys(errors))


class ToyScenarioAdapter:
    """Adapt the repository's six-array sample into an explicit world state.

    The toy data is already expressed in a common scene-local frame whose
    origin and heading equal the current ego pose.  There is no raster OCC or
    raw sensor stream in this repository; recording those absences prevents a
    downstream user from mistaking this adapter for a sensor reconstruction
    pipeline.
    """

    def __init__(self, dataset: ToyDataset) -> None:
        self.dataset = dataset
        self.feature_contract = FeatureContract()

    def adapt(self, index: int) -> AdaptedScenario:
        (
            ego,
            neighbors,
            map_lanes,
            neighbor_future,
            reference_line,
            rule_baseline,
        ) = self.dataset[index]
        self._assert_scene_local_alignment(ego, map_lanes, reference_line)
        description = asdict(self.dataset.describe(index))
        scene_id = f"toy:{self.dataset.split}:{self.dataset.seed}:{index}"
        return AdaptedScenario(
            scene_id=scene_id,
            source_index=index,
            source_seed=self.dataset.seed,
            split=self.dataset.split,
            data_config=asdict(self.dataset.config),
            ego_history=ego,
            neighbors_history=neighbors,
            map_lanes=map_lanes,
            neighbor_future=neighbor_future,
            reference_line=reference_line,
            rule_baseline_ego_future=rule_baseline[0],
            scenario_description=description,
            coordinate_frame={
                **TOY_COORDINATE_FRAME,
                "units": dict(TOY_COORDINATE_FRAME["units"]),
            },
            feature_contract=self.feature_contract,
            observation_modality="vector_world_state",
            sensor_frames_present=False,
            sensor_reconstruction_available=False,
            occupancy_available=False,
            occupancy_frame="none",
            occupancy_reprojection_available=False,
            reactive_agents_available=False,
        )

    @staticmethod
    def _assert_scene_local_alignment(
        ego: np.ndarray,
        map_lanes: np.ndarray,
        reference_line: np.ndarray,
    ) -> None:
        ego_pose = ego[-1, :3]
        if not np.allclose(ego_pose, 0.0, atol=1e-4):
            raise ValueError(
                "ToyScenarioAdapter expects current ego pose at the local origin"
            )
        if not np.allclose(reference_line[0, :2], ego_pose[:2], atol=1e-4):
            raise ValueError("reference line and ego history use different frames")
        if not np.allclose(map_lanes[0, 0, :2], reference_line[0, :2], atol=1e-4):
            raise ValueError("map route and reference line use different frames")
        if map_lanes.shape[-1] > 6 and not np.allclose(map_lanes[..., 6], 0.0):
            raise ValueError("reserved future-behaviour map feature must remain zero")


class CounterfactualEligibilityChecker:
    """Gate unsafe ego counterfactuals before a teacher is invoked."""

    def __init__(
        self,
        *,
        high_interaction_policy: Literal["reject", "allow_with_flag"] = "reject",
    ) -> None:
        if high_interaction_policy not in {"reject", "allow_with_flag"}:
            raise ValueError(
                "high_interaction_policy must be reject or allow_with_flag"
            )
        self.high_interaction_policy = high_interaction_policy

    def check(self, scenario: AdaptedScenario) -> EligibilityDecision:
        interaction_level = self.interaction_level(scenario)
        simulation_mode = "fixed_log_replay_nonreactive"
        reasons: list[str] = []

        # A boolean cannot substitute for candidate-conditioned agent rollout.
        # This repository has no ReactiveRolloutProvider/reset-step environment,
        # so it must not claim reactive closed-loop validation.
        if scenario.reactive_agents_available:
            return EligibilityDecision(
                eligible=False,
                interaction_level=interaction_level,
                simulation_mode="reactive_rollout_provider_unavailable",
                degraded=True,
                reasons=("reactive_rollout_provider_not_implemented",),
            )

        capability_errors = observation_capability_errors(
            modality=scenario.observation_modality,
            sensor_frames_present=scenario.sensor_frames_present,
            sensor_reconstruction_available=(
                scenario.sensor_reconstruction_available
            ),
            occupancy_available=scenario.occupancy_available,
            occupancy_frame=scenario.occupancy_frame,
            occupancy_reprojection_available=(
                scenario.occupancy_reprojection_available
            ),
        )
        if capability_errors:
            reasons.extend(capability_errors)
            return EligibilityDecision(
                eligible=False,
                interaction_level=interaction_level,
                simulation_mode=simulation_mode,
                degraded=True,
                reasons=tuple(reasons),
            )

        if interaction_level == "high":
            reasons.append("high_interaction_requires_reactive_agents")
            if self.high_interaction_policy == "reject":
                return EligibilityDecision(
                    eligible=False,
                    interaction_level=interaction_level,
                    simulation_mode=simulation_mode,
                    degraded=True,
                    reasons=tuple(reasons),
                )
            reasons.append("counterfactual_validity_is_limited")
            return EligibilityDecision(
                eligible=True,
                interaction_level=interaction_level,
                simulation_mode=simulation_mode,
                degraded=True,
                reasons=tuple(reasons),
            )

        reasons.append("nonreactive_log_replay")
        if interaction_level == "medium":
            reasons.append("medium_interaction_accepted_with_counterfactual_flag")
        return EligibilityDecision(
            eligible=True,
            interaction_level=interaction_level,
            simulation_mode=simulation_mode,
            degraded=interaction_level != "low",
            reasons=tuple(reasons),
        )

    @staticmethod
    def interaction_level(scenario: AdaptedScenario) -> str:
        description = scenario.scenario_description
        if bool(description.get("crossing_agent")) or bool(
            description.get("slow_lead_vehicle")
        ):
            return "high"
        if bool(description.get("lateral_vehicle")):
            return "medium"
        return "low"
