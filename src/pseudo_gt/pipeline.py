"""End-to-end pseudo-GT generation and relabel-request collection."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

import numpy as np
import torch

from src.data.toy_dataset import ToyDataset
from src.planning.bicycle_model import controls_from_ego_future
from src.pseudo_gt.contracts import (
    PSEUDO_GT_SCHEMA_VERSION,
    RELABEL_REQUEST_SCHEMA_VERSION,
    AdaptedScenario,
    EligibilityDecision,
    TeacherCandidate,
    ValidatedCandidate,
)
from src.pseudo_gt.io import (
    PseudoGTDatasetWriter,
    configuration_fingerprint,
    candidate_content_fingerprint,
    record_content_fingerprint,
    scenario_fingerprint,
    student_feature_fingerprint,
)
from src.pseudo_gt.scenario import (
    CounterfactualEligibilityChecker,
    ToyScenarioAdapter,
    observation_capability_errors,
)
from src.pseudo_gt.teacher import CandidateGenerator
from src.pseudo_gt.validator import PseudoGTValidator


@dataclass(slots=True)
class GenerationSummary:
    total_scenes: int = 0
    accepted_scenes: int = 0
    eligibility_rejections: int = 0
    validation_rejections: int = 0
    generated_candidates: int = 0
    accepted_candidates: int = 0
    trainable_scenes: int = 0
    trainable_candidates: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class PseudoGTGenerationPipeline:
    """Orchestrate adaptation, gating, generation, validation, and writing."""

    def __init__(
        self,
        *,
        candidate_generator: CandidateGenerator,
        eligibility_checker: CounterfactualEligibilityChecker,
        validator: PseudoGTValidator,
    ) -> None:
        self.candidate_generator = candidate_generator
        self.eligibility_checker = eligibility_checker
        self.validator = validator

    def run(
        self,
        dataset: ToyDataset,
        writer: PseudoGTDatasetWriter,
        *,
        indices: Iterable[int] | None = None,
        parent_relabel_request_id: str | None = None,
    ) -> GenerationSummary:
        self._assert_dataset_configuration(dataset)
        adapter = ToyScenarioAdapter(dataset)
        summary = GenerationSummary()
        selected_indices = range(len(dataset)) if indices is None else indices
        for index in selected_indices:
            scenario = adapter.adapt(int(index))
            eligibility = self.eligibility_checker.check(scenario)
            summary.total_scenes += 1

            validated: list[ValidatedCandidate] = []
            if eligibility.eligible:
                # teacher_scene() masks rule_baseline_ego_future by type.
                candidates = self.candidate_generator.generate(
                    scenario.teacher_scene(), source_index=scenario.source_index
                )
                summary.generated_candidates += len(candidates)
                validated = self.validator.validate(scenario, candidates)
            else:
                summary.eligibility_rejections += 1

            accepted_count = sum(item.accepted for item in validated)
            summary.accepted_candidates += accepted_count
            if accepted_count:
                summary.accepted_scenes += 1
                if not eligibility.degraded:
                    summary.trainable_scenes += 1
                    summary.trainable_candidates += accepted_count
            elif eligibility.eligible:
                summary.validation_rejections += 1

            record = self._build_record(
                dataset,
                scenario,
                eligibility,
                validated,
                parent_relabel_request_id=parent_relabel_request_id,
            )
            writer.write(record)
        return summary

    def _assert_dataset_configuration(self, dataset: ToyDataset) -> None:
        expected = {
            "dt": float(dataset.config.dt),
            "reference_length": float(dataset.config.reference_length),
            "wheelbase": float(dataset.config.wheelbase),
        }
        actual = {
            "dt": self.validator.dt,
            "reference_length": self.validator.reference_length,
            "wheelbase": self.validator.wheelbase,
        }
        mismatched = [
            key
            for key in expected
            if not math.isclose(
                actual[key], expected[key], rel_tol=1e-9, abs_tol=1e-12
            )
        ]
        teacher_configuration = self.candidate_generator.teacher.configuration()
        for key in ("dt", "wheelbase"):
            if key in teacher_configuration and not math.isclose(
                float(teacher_configuration[key]),
                expected[key],
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                mismatched.append(f"teacher.{key}")
        if mismatched:
            raise ValueError(
                "teacher/validator configuration does not match source DataConfig: "
                + ", ".join(mismatched)
            )

    def _build_record(
        self,
        dataset: ToyDataset,
        scenario: AdaptedScenario,
        eligibility: EligibilityDecision,
        validated: list[ValidatedCandidate],
        *,
        parent_relabel_request_id: str | None,
    ) -> dict[str, Any]:
        accepted = [item for item in validated if item.accepted]
        selected = (
            max(accepted, key=lambda item: item.quality_score) if accepted else None
        )
        baseline = self._validate_rule_baseline(scenario)
        teacher = self.candidate_generator.teacher
        teacher_configuration = teacher.configuration()
        validator_configuration = self.validator.configuration()
        candidate_records = [self._validated_candidate_record(item) for item in validated]
        failure_reasons: list[str] = []
        if not eligibility.eligible:
            failure_reasons.extend(eligibility.reasons)
        elif not accepted:
            failure_reasons.append("no_candidate_passed_independent_validation")
            failure_reasons.extend(
                sorted(
                    {
                        reason
                        for item in validated
                        for reason in item.rejection_reasons
                    }
                )
            )

        record = {
            "schema_version": PSEUDO_GT_SCHEMA_VERSION,
            "record_type": "pseudo_gt",
            "record_status": "accepted" if selected is not None else "rejected",
            "scene_id": scenario.scene_id,
            "source": {
                "dataset_type": "ToyDataset",
                "split": scenario.split,
                "seed": scenario.source_seed,
                "index": scenario.source_index,
                "data_config": asdict(dataset.config),
                "scenario_fingerprint": scenario_fingerprint(scenario),
                "student_feature_fingerprint": student_feature_fingerprint(scenario),
            },
            "coordinate_frame": scenario.coordinate_frame,
            "observation": {
                "modality": scenario.observation_modality,
                "student_visible_features": list(
                    scenario.feature_contract.student_visible
                ),
                "online_context_features": list(
                    scenario.feature_contract.online_context
                ),
                "teacher_only_features": list(scenario.feature_contract.teacher_only),
                "sensor_frames_present": scenario.sensor_frames_present,
                "sensor_reconstruction_available": (
                    scenario.sensor_reconstruction_available
                ),
                "occupancy_available": scenario.occupancy_available,
                "occupancy_frame": scenario.occupancy_frame,
                "occupancy_reprojection_available": (
                    scenario.occupancy_reprojection_available
                ),
            },
            "simulation": {
                "mode": eligibility.simulation_mode,
                "reactive_agents_available": scenario.reactive_agents_available,
                "interaction_level": eligibility.interaction_level,
                "counterfactual_valid": eligibility.eligible
                and not eligibility.degraded,
                "degraded": eligibility.degraded,
                "eligibility_reasons": list(eligibility.reasons),
            },
            "teacher": {
                "name": teacher.name,
                "version": teacher.version,
                "configuration": teacher_configuration,
                "configuration_hash": configuration_fingerprint(
                    teacher_configuration
                ),
                "candidate_count": self.candidate_generator.candidate_count,
                "base_seed": self.candidate_generator.base_seed,
            },
            "validator": {
                "name": self.validator.name,
                "version": self.validator.version,
                "constraint_spec": self.validator.spec.to_dict(),
                "constraint_spec_hash": configuration_fingerprint(
                    self.validator.spec.to_dict()
                ),
                "uses_teacher_proposal_prior": False,
                "future_source": "teacher_only_fixed_oracle_neighbor_future",
                "configuration": validator_configuration,
                "configuration_hash": configuration_fingerprint(
                    validator_configuration
                ),
            },
            "rule_baseline": {
                "role": "baseline_not_expert",
                "used_as_student_supervision": False,
                "trajectory": baseline.candidate.trajectory.tolist(),
                "controls": baseline.candidate.controls.tolist(),
                "quality_score": baseline.quality_score,
                "hard_feasible": baseline.hard_feasible,
                "hard_constraints": baseline.hard_constraints,
                "metrics": baseline.metrics,
                "rejection_reasons": list(baseline.rejection_reasons),
            },
            "candidates": candidate_records,
            "accepted_candidate_ids": [
                item.candidate.candidate_id for item in accepted
            ],
            "selected_candidate_id": (
                selected.candidate.candidate_id if selected is not None else None
            ),
            "uncertainty": self.validator.uncertainty(validated),
            "failure_reasons": failure_reasons,
            "lineage": {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_kind": "synthetic_world_state_fixture",
                "parent_relabel_request_id": parent_relabel_request_id,
                "rule_baseline_masked_from_teacher": True,
            },
        }
        record["record_content_hash"] = record_content_fingerprint(record)
        return record

    def _validate_rule_baseline(
        self, scenario: AdaptedScenario
    ) -> ValidatedCandidate:
        ego = torch.from_numpy(scenario.ego_history).float().unsqueeze(0)
        future = torch.from_numpy(scenario.rule_baseline_ego_future).float().unsqueeze(0)
        controls = controls_from_ego_future(
            ego,
            future,
            dt=self.validator.dt,
            wheelbase=self.validator.wheelbase,
            max_acceleration=self.validator.spec.max_acceleration_mps2,
            max_steering=self.validator.spec.max_steering_rad,
        )[0].cpu().numpy()
        baseline = TeacherCandidate(
            candidate_id=f"{scenario.scene_id}:rule_baseline",
            mode=str(scenario.scenario_description.get("behavior_id", "unknown")),
            seed=scenario.source_seed + scenario.source_index,
            controls=controls,
            trajectory=scenario.rule_baseline_ego_future,
            future_assumption="dataset_rule_demonstrator_diagnostic_only",
            proposal_prior=None,
        )
        return self.validator.validate(scenario, [baseline])[0]

    @staticmethod
    def _validated_candidate_record(item: ValidatedCandidate) -> dict[str, Any]:
        candidate = item.candidate
        record = {
            "candidate_id": candidate.candidate_id,
            "mode": candidate.mode,
            "seed": candidate.seed,
            "future_assumption": candidate.future_assumption,
            "proposal_prior": candidate.proposal_prior,
            "trajectory": candidate.trajectory.tolist(),
            "controls": candidate.controls.tolist(),
            "quality_score": item.quality_score,
            "accepted": item.accepted,
            "hard_feasible": item.hard_feasible,
            "hard_constraints": item.hard_constraints,
            "metrics": item.metrics,
            "rejection_reasons": list(item.rejection_reasons),
        }
        record["content_hash"] = candidate_content_fingerprint(record)
        return record


class ClosedLoopRelabelingHook:
    """Persist student failure states for later teacher relabeling.

    The repository has no environment loop to call this hook automatically.
    This class is therefore an integration boundary, not a claim that closed
    loop collection already exists.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not overwrite:
            raise FileExistsError(
                f"relabel request file already exists: {self.path}"
            )
        self.path.write_text("", encoding="utf-8")

    def record_failure(
        self,
        scenario: AdaptedScenario,
        *,
        student_trajectory: np.ndarray,
        failure_reasons: list[str],
        metrics: dict[str, float],
        simulation_mode: str,
        checkpoint_id: str,
    ) -> str:
        if not failure_reasons:
            raise ValueError("failure_reasons must not be empty")
        if any(not isinstance(reason, str) or not reason.strip() for reason in failure_reasons):
            raise ValueError("failure_reasons must contain non-empty strings")
        if not checkpoint_id.strip():
            raise ValueError("checkpoint_id must not be empty")
        allowed_simulation_modes = {
            "fixed_log_replay_nonreactive",
            "reactive_multi_agent_closed_loop",
        }
        if simulation_mode not in allowed_simulation_modes:
            raise ValueError(f"unsupported simulation_mode: {simulation_mode!r}")
        if simulation_mode == "reactive_multi_agent_closed_loop":
            raise ValueError(
                "cannot claim reactive multi-agent closed loop: candidate-conditioned "
                "rollout provider integration is not implemented"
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
        if "sensor_observation_cannot_be_reconstructed_for_new_ego_pose" in capability_errors:
            raise ValueError(
                "cannot collect a relabel state with stale raw sensor frames"
            )
        if capability_errors:
            raise ValueError(
                "cannot collect inconsistent observations: "
                + ", ".join(capability_errors)
            )
        student_trajectory = np.asarray(student_trajectory, dtype=np.float32)
        expected_shape = (scenario.neighbor_future.shape[1], 4)
        if student_trajectory.shape != expected_shape:
            raise ValueError(
                f"student_trajectory must have shape {expected_shape}"
            )
        if not np.isfinite(student_trajectory).all() or not all(
            np.isfinite(value) for value in metrics.values()
        ):
            raise ValueError("relabel trajectory and metrics must be finite")
        request_id = str(uuid4())
        record = {
            "schema_version": RELABEL_REQUEST_SCHEMA_VERSION,
            "record_type": "student_failure_relabel_request",
            "request_id": request_id,
            "scene_id": scenario.scene_id,
            "source": {
                "split": scenario.split,
                "seed": scenario.source_seed,
                "index": scenario.source_index,
                "data_config": scenario.data_config,
                "scenario_fingerprint": scenario_fingerprint(scenario),
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "simulation_mode": simulation_mode,
            "checkpoint_id": checkpoint_id,
            "failure_reasons": failure_reasons,
            "metrics": metrics,
            "coordinate_frame": scenario.coordinate_frame,
            "observation": {
                "modality": scenario.observation_modality,
                "sensor_reconstruction_available": (
                    scenario.sensor_reconstruction_available
                ),
                "occupancy_available": scenario.occupancy_available,
                "occupancy_frame": scenario.occupancy_frame,
                "occupancy_reprojection_available": (
                    scenario.occupancy_reprojection_available
                ),
            },
            "feature_contract": {
                "student_visible": list(scenario.feature_contract.student_visible),
                "online_context": list(scenario.feature_contract.online_context),
                "teacher_only": list(scenario.feature_contract.teacher_only),
            },
            "world_state": {
                "ego_history": scenario.ego_history.tolist(),
                "neighbors_history": scenario.neighbors_history.tolist(),
                "map_lanes": scenario.map_lanes.tolist(),
                "reference_line": scenario.reference_line.tolist(),
                "neighbor_future": scenario.neighbor_future.tolist(),
                "scenario_description": scenario.scenario_description,
            },
            "student_trajectory": student_trajectory.tolist(),
            "student_feature_fingerprint": student_feature_fingerprint(scenario),
        }
        record["record_content_hash"] = record_content_fingerprint(record)
        PseudoGTDatasetWriter._assert_finite_numbers(record)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            file.write("\n")
        return request_id
