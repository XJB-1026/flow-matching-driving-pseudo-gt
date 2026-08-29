"""Versioned pseudo-GT JSONL persistence and six-tuple student adaptation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from torch.utils.data import Dataset

from src.data.toy_dataset import ToyDataset
from src.pseudo_gt.contracts import (
    PSEUDO_GT_SCHEMA_VERSION,
    AdaptedScenario,
    FeatureContract,
    TeacherCandidate,
)
from src.pseudo_gt.scenario import (
    TOY_COORDINATE_FRAME,
    CounterfactualEligibilityChecker,
    ToyScenarioAdapter,
    observation_capability_errors,
)
from src.pseudo_gt.validator import (
    HARD_CONSTRAINT_KEYS,
    PseudoGTValidator,
    RewardAndConstraintSpec,
    hard_constraints_from_metrics,
)


def fingerprint_arrays(named_arrays: dict[str, np.ndarray]) -> str:
    """Hash array names, shapes, dtypes, and bytes for lineage checks."""

    digest = hashlib.sha256()
    for name in sorted(named_arrays):
        array = np.ascontiguousarray(named_arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def student_feature_fingerprint(scenario: AdaptedScenario) -> str:
    return fingerprint_arrays(
        {
            "ego_history": scenario.ego_history,
            "neighbors_history": scenario.neighbors_history,
            "map_lanes": scenario.map_lanes,
        }
    )


def scenario_fingerprint(scenario: AdaptedScenario) -> str:
    return fingerprint_arrays(
        {
            "ego_history": scenario.ego_history,
            "neighbors_history": scenario.neighbors_history,
            "map_lanes": scenario.map_lanes,
            "reference_line": scenario.reference_line,
            "neighbor_future": scenario.neighbor_future,
        }
    )


def configuration_fingerprint(configuration: dict[str, Any]) -> str:
    encoded = json.dumps(
        configuration, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def candidate_content_fingerprint(candidate: dict[str, Any]) -> str:
    """Bind candidate metadata, controls, and trajectory against tampering."""

    arrays_hash = fingerprint_arrays(
        {
            "controls": np.asarray(candidate.get("controls"), dtype=np.float32),
            "trajectory": np.asarray(candidate.get("trajectory"), dtype=np.float32),
        }
    )
    metadata = {
        "candidate_id": candidate.get("candidate_id"),
        "mode": candidate.get("mode"),
        "seed": candidate.get("seed"),
        "future_assumption": candidate.get("future_assumption"),
        "proposal_prior": candidate.get("proposal_prior"),
        "quality_score": candidate.get("quality_score"),
        "accepted": candidate.get("accepted"),
        "hard_feasible": candidate.get("hard_feasible"),
        "hard_constraints": candidate.get("hard_constraints"),
        "metrics": candidate.get("metrics"),
        "rejection_reasons": candidate.get("rejection_reasons"),
    }
    digest = hashlib.sha256()
    digest.update(arrays_hash.encode("ascii"))
    digest.update(
        json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    )
    return digest.hexdigest()


def record_content_fingerprint(record: dict[str, Any]) -> str:
    """Hash all record fields except the hash itself."""

    payload = {
        key: value for key, value in record.items() if key != "record_content_hash"
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_source_key(record: dict[str, Any]) -> tuple[str, str, int, int]:
    try:
        source = record["source"]
        return (
            str(source["dataset_type"]),
            str(source["split"]),
            int(source["seed"]),
            int(source["index"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("record source identity is incomplete") from error


class PseudoGTDatasetWriter:
    """Write validated records while enforcing sensor and schema guards."""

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
                f"pseudo-GT manifest already exists: {self.path}; pass overwrite=True"
            )
        self.path.write_text("", encoding="utf-8")
        self.records_written = 0
        self._source_keys: set[tuple[str, str, int, int]] = set()

    def write(self, record: dict[str, Any]) -> None:
        self._validate_record(record)
        source_key = record_source_key(record)
        if source_key in self._source_keys:
            raise ValueError(f"duplicate pseudo-GT source record: {source_key}")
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
        self.records_written += 1
        self._source_keys.add(source_key)

    @staticmethod
    def _validate_record(record: dict[str, Any]) -> None:
        if record.get("schema_version") != PSEUDO_GT_SCHEMA_VERSION:
            raise ValueError(
                f"record schema_version must be {PSEUDO_GT_SCHEMA_VERSION}"
            )
        if record.get("record_type") != "pseudo_gt":
            raise ValueError("record_type must be pseudo_gt")
        PseudoGTDatasetWriter._assert_finite_numbers(record)
        observation = record.get("observation", {})
        capability_errors = observation_capability_errors(
            modality=str(observation.get("modality", "")),
            sensor_frames_present=bool(
                observation.get("sensor_frames_present", False)
            ),
            sensor_reconstruction_available=bool(
                observation.get("sensor_reconstruction_available", False)
            ),
            occupancy_available=bool(
                observation.get("occupancy_available", False)
            ),
            occupancy_frame=str(observation.get("occupancy_frame", "")),
            occupancy_reprojection_available=bool(
                observation.get("occupancy_reprojection_available", False)
            ),
        )
        if "sensor_observation_cannot_be_reconstructed_for_new_ego_pose" in capability_errors:
            raise ValueError(
                "cannot write a new ego trajectory beside unreconstructed sensor frames"
            )
        if capability_errors:
            raise ValueError(
                "observation capability mismatch: " + ", ".join(capability_errors)
            )
        feature_contract = FeatureContract()
        teacher_only = set(observation.get("teacher_only_features", ()))
        leaked = teacher_only.intersection(
            observation.get("student_visible_features", ())
        )
        if leaked:
            raise ValueError(f"teacher-only features marked student-visible: {leaked}")
        if set(observation.get("student_visible_features", ())) != set(
            feature_contract.student_visible
        ):
            raise ValueError("student-visible feature contract mismatch")
        if set(observation.get("online_context_features", ())) != set(
            feature_contract.online_context
        ):
            raise ValueError("online-context feature contract mismatch")
        if set(observation.get("teacher_only_features", ())) != set(
            feature_contract.teacher_only
        ):
            raise ValueError("teacher-only feature contract mismatch")
        feature_contract.assert_student_keys(
            observation.get("student_visible_features", ())
        )
        teacher = record.get("teacher", {})
        if not isinstance(teacher.get("name"), str) or not teacher.get("name"):
            raise ValueError("teacher name must not be empty")
        if not isinstance(teacher.get("version"), str) or not teacher.get("version"):
            raise ValueError("teacher version must not be empty")
        if teacher.get("configuration_hash") != configuration_fingerprint(
            teacher.get("configuration", {})
        ):
            raise ValueError("teacher configuration hash mismatch")
        validator = record.get("validator", {})
        if not isinstance(validator.get("name"), str) or not validator.get("name"):
            raise ValueError("validator name must not be empty")
        if not isinstance(validator.get("version"), str) or not validator.get("version"):
            raise ValueError("validator version must not be empty")
        if validator.get("constraint_spec_hash") != configuration_fingerprint(
            validator.get("constraint_spec", {})
        ):
            raise ValueError("validator constraint spec hash mismatch")
        if validator.get("configuration_hash") != configuration_fingerprint(
            validator.get("configuration", {})
        ):
            raise ValueError("validator configuration hash mismatch")
        try:
            constraint_spec = RewardAndConstraintSpec(
                **validator.get("constraint_spec", {})
            )
        except (TypeError, ValueError) as error:
            raise ValueError("invalid validator constraint spec") from error
        source_data_config = record.get("source", {}).get("data_config", {})
        validator_configuration = validator.get("configuration", {})
        if validator_configuration.get("name") != validator.get("name") or (
            validator_configuration.get("version") != validator.get("version")
        ):
            raise ValueError("validator identity does not match its configuration")
        if validator_configuration.get("constraint_spec") != constraint_spec.to_dict():
            raise ValueError("validator constraint spec is not bound to its configuration")
        for key in ("dt", "reference_length", "wheelbase"):
            try:
                source_value = float(source_data_config[key])
                validator_value = float(validator_configuration[key])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"source/validator configuration is missing {key}"
                ) from error
            if not math.isclose(
                source_value,
                validator_value,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"validator {key} does not match source DataConfig"
                )
        teacher_configuration = teacher.get("configuration", {})
        for key in ("dt", "wheelbase"):
            if key not in teacher_configuration:
                continue
            try:
                teacher_value = float(teacher_configuration[key])
                source_value = float(source_data_config[key])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"teacher/source configuration is invalid for {key}"
                ) from error
            if not math.isclose(
                teacher_value,
                source_value,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(f"teacher {key} does not match source DataConfig")

        simulation = record.get("simulation", {})
        simulation_mode = simulation.get("mode")
        interaction_level = simulation.get("interaction_level")
        degraded = bool(simulation.get("degraded", False))
        counterfactual_valid = bool(
            simulation.get("counterfactual_valid", False)
        )
        reactive_agents = bool(
            simulation.get("reactive_agents_available", False)
        )
        if interaction_level not in {"low", "medium", "high"}:
            raise ValueError("simulation interaction_level is invalid")
        if simulation_mode == "reactive_multi_agent_closed_loop":
            raise ValueError(
                "reactive closed-loop records require an unimplemented rollout provider"
            )
        if simulation_mode == "reactive_rollout_provider_unavailable":
            if (
                record.get("record_status") != "rejected"
                or not reactive_agents
                or not degraded
                or counterfactual_valid
            ):
                raise ValueError("unsupported reactive record must remain rejected")
        elif simulation_mode == "fixed_log_replay_nonreactive":
            if reactive_agents:
                raise ValueError("fixed log replay cannot claim reactive agents")
            if degraded and counterfactual_valid:
                raise ValueError("degraded replay cannot be counterfactually valid")
            if not degraded and (
                interaction_level != "low" or not counterfactual_valid
            ):
                raise ValueError(
                    "only low-interaction fixed replay can be non-degraded"
                )
            if (
                record.get("record_status") == "accepted"
                and interaction_level == "low"
                and degraded
            ):
                raise ValueError("accepted low-interaction replay cannot be degraded")
        else:
            raise ValueError(f"unsupported simulation mode: {simulation_mode!r}")

        candidates = record.get("candidates", [])
        try:
            future_steps = int(record["source"]["data_config"]["future_steps"])
            min_quality = constraint_spec.min_quality_score
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("record is missing source/validator shape metadata") from error
        if future_steps <= 0:
            raise ValueError("source future_steps must be positive")
        candidate_id_list = [item.get("candidate_id") for item in candidates]
        if any(not isinstance(item, str) or not item for item in candidate_id_list):
            raise ValueError("every candidate must have a non-empty string ID")
        if len(candidate_id_list) != len(set(candidate_id_list)):
            raise ValueError("candidate IDs must be unique")
        candidate_ids = set(candidate_id_list)
        accepted_id_list = record.get("accepted_candidate_ids", [])
        if len(accepted_id_list) != len(set(accepted_id_list)):
            raise ValueError("accepted candidate IDs must be unique")
        accepted_ids = set(accepted_id_list)
        if not accepted_ids.issubset(candidate_ids):
            raise ValueError("accepted candidate IDs must exist in candidates")
        for item in candidates:
            trajectory = np.asarray(item.get("trajectory"), dtype=np.float32)
            controls = np.asarray(item.get("controls"), dtype=np.float32)
            if not np.isfinite(trajectory).all() or not np.isfinite(controls).all():
                raise ValueError("candidate arrays must remain finite as float32")
            if trajectory.shape != (future_steps, 4):
                raise ValueError(
                    f"candidate trajectory must be [{future_steps},4]"
                )
            if controls.shape != (future_steps, 2):
                raise ValueError(f"candidate controls must be [{future_steps},2]")
            quality = float(item.get("quality_score"))
            if not 0.0 <= quality <= 1.0:
                raise ValueError("candidate quality_score must be in [0,1]")
            if item.get("content_hash") != candidate_content_fingerprint(item):
                raise ValueError(
                    f"candidate content hash mismatch: {item.get('candidate_id')}"
                )
            marked_accepted = bool(item.get("accepted", False))
            listed_accepted = item["candidate_id"] in accepted_ids
            if marked_accepted != listed_accepted:
                raise ValueError(
                    "candidate accepted flag must match accepted_candidate_ids"
                )
            hard_constraints = item.get("hard_constraints", {})
            if set(hard_constraints) != set(HARD_CONSTRAINT_KEYS):
                raise ValueError("candidate hard constraints must use the canonical v1 keys")
            expected_hard = hard_constraints_from_metrics(
                constraint_spec, item.get("metrics", {})
            )
            if {
                key: bool(value) for key, value in hard_constraints.items()
            } != expected_hard:
                raise ValueError("candidate hard constraints do not match metrics")
            expected_hard_feasible = all(expected_hard.values())
            if bool(item.get("hard_feasible", False)) != expected_hard_feasible:
                raise ValueError("candidate hard_feasible does not match hard constraints")
            expected_accepted = expected_hard_feasible and quality >= min_quality
            if marked_accepted != expected_accepted:
                raise ValueError(
                    "candidate accepted flag does not match hard gate and quality threshold"
                )

        baseline = record.get("rule_baseline", {})
        if baseline.get("role") != "baseline_not_expert" or bool(
            baseline.get("used_as_student_supervision", True)
        ):
            raise ValueError("rule ego trajectory must remain a diagnostic baseline")
        baseline_hard = baseline.get("hard_constraints", {})
        if set(baseline_hard) != set(HARD_CONSTRAINT_KEYS):
            raise ValueError("baseline hard constraints must use the canonical v1 keys")
        expected_baseline_hard = hard_constraints_from_metrics(
            constraint_spec, baseline.get("metrics", {})
        )
        if {
            key: bool(value) for key, value in baseline_hard.items()
        } != expected_baseline_hard:
            raise ValueError("baseline hard constraints do not match metrics")
        if bool(baseline.get("hard_feasible", False)) != all(
            expected_baseline_hard.values()
        ):
            raise ValueError("baseline hard_feasible does not match hard constraints")
        selected_id = record.get("selected_candidate_id")
        if selected_id is not None and selected_id not in accepted_ids:
            raise ValueError("selected candidate must be independently accepted")
        if selected_id is not None:
            selected_quality = next(
                float(item["quality_score"])
                for item in candidates
                if item["candidate_id"] == selected_id
            )
            best_quality = max(
                float(item["quality_score"])
                for item in candidates
                if item["candidate_id"] in accepted_ids
            )
            if not math.isclose(
                selected_quality, best_quality, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError("selected candidate must have highest accepted quality")
        status = record.get("record_status")
        if status == "accepted" and selected_id is None:
            raise ValueError("accepted record must select an accepted candidate")
        if status == "rejected" and (selected_id is not None or accepted_ids):
            raise ValueError("rejected record cannot expose accepted candidates")
        if status not in {"accepted", "rejected"}:
            raise ValueError("record_status must be accepted or rejected")
        if record.get("record_content_hash") != record_content_fingerprint(record):
            raise ValueError("record content hash mismatch")

    @staticmethod
    def _assert_finite_numbers(value: Any, *, path: str = "record") -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                PseudoGTDatasetWriter._assert_finite_numbers(
                    nested, path=f"{path}.{key}"
                )
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                PseudoGTDatasetWriter._assert_finite_numbers(
                    nested, path=f"{path}[{index}]"
                )
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite numeric value at {path}")


def _parse_pseudo_gt_bytes(data: bytes) -> list[dict[str, Any]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("pseudo-GT manifest must be UTF-8") from error
    records: list[dict[str, Any]] = []
    source_keys: set[tuple[str, str, int, int]] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid pseudo-GT JSON on line {line_number}"
            ) from error
        if record.get("schema_version") != PSEUDO_GT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported pseudo-GT schema on line {line_number}: "
                f"{record.get('schema_version')!r}"
            )
        PseudoGTDatasetWriter._validate_record(record)
        source_key = record_source_key(record)
        if source_key in source_keys:
            raise ValueError(
                f"duplicate pseudo-GT source record on line {line_number}: "
                f"{source_key}"
            )
        source_keys.add(source_key)
        records.append(record)
    return records


def read_pseudo_gt_records(path: str | Path) -> list[dict[str, Any]]:
    return _parse_pseudo_gt_bytes(Path(path).read_bytes())


class PseudoGTStudentDataset(Dataset):
    """Replace only the sixth ToyDataset field with a validated pseudo-GT.

    The default ``best_quality`` policy preserves the existing single-target
    imitation-learning interface.  ``all_accepted`` expands each scene into
    multiple six-tuples.  ``quality_weighted`` deterministically samples one
    accepted mode per scene in proportion to its quality; this is a data-level
    policy and is not claimed to be an unreduced loss weight.
    """

    def __init__(
        self,
        base_dataset: ToyDataset,
        manifest_path: str | Path,
        *,
        selection_mode: Literal[
            "best_quality", "all_accepted", "quality_weighted"
        ] = "best_quality",
        min_quality: float = 0.0,
        selection_seed: int = 0,
        allow_degraded: bool = False,
    ) -> None:
        if selection_mode not in {
            "best_quality",
            "all_accepted",
            "quality_weighted",
        }:
            raise ValueError("unsupported pseudo-GT selection_mode")
        if not 0.0 <= min_quality <= 1.0:
            raise ValueError("min_quality must be in [0,1]")
        self.base_dataset = base_dataset
        self.manifest_path = Path(manifest_path)
        self.selection_mode = selection_mode
        self.min_quality = float(min_quality)
        self.selection_seed = int(selection_seed)
        self.allow_degraded = bool(allow_degraded)
        self.feature_contract = FeatureContract()
        self._entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
        manifest_bytes = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        scenario_adapter = ToyScenarioAdapter(base_dataset)
        eligibility_checker = CounterfactualEligibilityChecker()

        for record in _parse_pseudo_gt_bytes(manifest_bytes):
            if record.get("record_status") != "accepted":
                continue
            source = record["source"]
            if source.get("dataset_type") != "ToyDataset":
                raise ValueError("this adapter currently supports ToyDataset only")
            if source.get("split") != base_dataset.split:
                raise ValueError("manifest split does not match base dataset")
            if int(source.get("seed")) != base_dataset.seed:
                raise ValueError("manifest seed does not match base dataset")
            if source.get("data_config") != asdict(base_dataset.config):
                raise ValueError("manifest DataConfig does not match base dataset")
            coordinate_frame = record.get("coordinate_frame", {})
            if coordinate_frame != TOY_COORDINATE_FRAME:
                raise ValueError("manifest coordinate frame is incompatible")
            source_index = int(source["index"])
            if not 0 <= source_index < len(base_dataset):
                raise ValueError(f"manifest source index out of range: {source_index}")
            scenario = scenario_adapter.adapt(source_index)
            if student_feature_fingerprint(scenario) != source.get(
                "student_feature_fingerprint"
            ):
                raise ValueError(
                    f"student feature fingerprint mismatch for source index {source_index}"
                )
            if scenario_fingerprint(scenario) != source.get("scenario_fingerprint"):
                raise ValueError(
                    f"scenario fingerprint mismatch for source index {source_index}"
                )

            simulation = record.get("simulation", {})
            expected_interaction = eligibility_checker.interaction_level(scenario)
            if simulation.get("interaction_level") != expected_interaction:
                raise ValueError(
                    "manifest interaction level does not match the source scenario"
                )
            if bool(simulation.get("reactive_agents_available", False)) != bool(
                scenario.reactive_agents_available
            ):
                raise ValueError(
                    "manifest reactive-agent capability does not match source scenario"
                )

            observation = record["observation"]
            expected_observation = {
                "modality": scenario.observation_modality,
                "sensor_frames_present": scenario.sensor_frames_present,
                "sensor_reconstruction_available": (
                    scenario.sensor_reconstruction_available
                ),
                "occupancy_available": scenario.occupancy_available,
                "occupancy_frame": scenario.occupancy_frame,
                "occupancy_reprojection_available": (
                    scenario.occupancy_reprojection_available
                ),
            }
            if any(
                observation.get(key) != value
                for key, value in expected_observation.items()
            ):
                raise ValueError(
                    "manifest observation capabilities do not match source scenario"
                )
            self.feature_contract.assert_student_keys(
                observation.get("student_visible_features", ())
            )
            if (
                bool(simulation.get("degraded", False))
                or not bool(simulation.get("counterfactual_valid", False))
            ) and not self.allow_degraded:
                continue
            self._revalidate_candidates(record, scenario)
            accepted_ids = set(record.get("accepted_candidate_ids", []))
            candidates = [
                item
                for item in record.get("candidates", [])
                if item.get("candidate_id") in accepted_ids
                and float(item.get("quality_score", 0.0)) >= self.min_quality
            ]
            if not candidates:
                continue
            if selection_mode == "all_accepted":
                selected = sorted(candidates, key=lambda item: item["candidate_id"])
            elif selection_mode == "quality_weighted":
                qualities = np.asarray(
                    [max(float(item["quality_score"]), 1e-8) for item in candidates],
                    dtype=np.float64,
                )
                probabilities = qualities / qualities.sum()
                rng = np.random.default_rng(
                    self.selection_seed + 10_007 * source_index
                )
                selected = [candidates[int(rng.choice(len(candidates), p=probabilities))]]
            else:
                selected = [
                    max(candidates, key=lambda item: float(item["quality_score"]))
                ]
            self._entries.extend((record, item) for item in selected)

        if not self._entries:
            raise ValueError("pseudo-GT manifest contains no usable accepted candidates")

    @staticmethod
    def _revalidate_candidates(
        record: dict[str, Any], scenario: AdaptedScenario
    ) -> None:
        validator_record = record["validator"]
        if (
            validator_record.get("name") != PseudoGTValidator.name
            or validator_record.get("version") != PseudoGTValidator.version
        ):
            raise ValueError("manifest validator implementation is unsupported")
        configuration = validator_record["configuration"]
        validator = PseudoGTValidator(
            spec=RewardAndConstraintSpec(**validator_record["constraint_spec"]),
            dt=float(configuration["dt"]),
            reference_length=float(configuration["reference_length"]),
            wheelbase=float(configuration["wheelbase"]),
        )
        stored_candidates = record.get("candidates", [])
        candidates = [
            TeacherCandidate(
                candidate_id=item["candidate_id"],
                mode=item["mode"],
                seed=int(item["seed"]),
                controls=np.asarray(item["controls"], dtype=np.float32),
                trajectory=np.asarray(item["trajectory"], dtype=np.float32),
                future_assumption=item["future_assumption"],
                proposal_prior=(
                    None
                    if item.get("proposal_prior") is None
                    else float(item["proposal_prior"])
                ),
            )
            for item in stored_candidates
        ]
        recomputed = validator.validate(scenario, candidates)
        for stored, actual in zip(stored_candidates, recomputed):
            if bool(stored["accepted"]) != actual.accepted:
                raise ValueError("candidate acceptance failed source revalidation")
            if bool(stored["hard_feasible"]) != actual.hard_feasible:
                raise ValueError("candidate hard feasibility failed source revalidation")
            if stored["hard_constraints"] != actual.hard_constraints:
                raise ValueError("candidate hard constraints failed source revalidation")
            if not math.isclose(
                float(stored["quality_score"]),
                actual.quality_score,
                rel_tol=1e-6,
                abs_tol=1e-6,
            ):
                raise ValueError("candidate quality failed source revalidation")
            stored_metrics = stored.get("metrics", {})
            if set(stored_metrics) != set(actual.metrics) or any(
                not math.isclose(
                    float(stored_metrics[key]),
                    float(actual.metrics[key]),
                    rel_tol=1e-5,
                    abs_tol=1e-6,
                )
                for key in actual.metrics
            ):
                raise ValueError("candidate metrics failed source revalidation")
            if tuple(stored.get("rejection_reasons", ())) != actual.rejection_reasons:
                raise ValueError("candidate rejection reasons failed source revalidation")

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> tuple[np.ndarray, ...]:
        record, candidate = self._entries[index]
        source_index = int(record["source"]["index"])
        base_item = self.base_dataset[source_index]
        actual_fingerprint = fingerprint_arrays(
            {
                "ego_history": base_item[0],
                "neighbors_history": base_item[1],
                "map_lanes": base_item[2],
            }
        )
        expected_fingerprint = record["source"]["student_feature_fingerprint"]
        if actual_fingerprint != expected_fingerprint:
            raise ValueError(
                f"student feature fingerprint mismatch for source index {source_index}"
            )
        actual_scenario_fingerprint = fingerprint_arrays(
            {
                "ego_history": base_item[0],
                "neighbors_history": base_item[1],
                "map_lanes": base_item[2],
                "reference_line": base_item[4],
                "neighbor_future": base_item[3],
            }
        )
        if actual_scenario_fingerprint != record["source"]["scenario_fingerprint"]:
            raise ValueError(
                f"scenario fingerprint mismatch for source index {source_index}"
            )
        if base_item[2].shape[-1] > 6 and not np.allclose(base_item[2][..., 6], 0.0):
            raise ValueError("future-derived map feature 6 must not reach the student")
        trajectory = np.asarray(candidate["trajectory"], dtype=np.float32)
        expected_shape = (self.base_dataset.config.future_steps, 4)
        if trajectory.shape != expected_shape:
            raise ValueError(
                f"pseudo-GT trajectory must have shape {expected_shape}, got {trajectory.shape}"
            )
        # The original rule baseline in base_item[5] is intentionally discarded.
        return (*base_item[:5], trajectory[None])

    def describe(self, index: int):
        record, _ = self._entries[index]
        return self.base_dataset.describe(int(record["source"]["index"]))

    def source_index(self, index: int) -> int:
        record, _ = self._entries[index]
        return int(record["source"]["index"])

    def quality_for_index(self, index: int) -> float:
        _, candidate = self._entries[index]
        return float(candidate["quality_score"])

    def data_lineage(self) -> dict[str, Any]:
        records = [record for record, _ in self._entries]
        return {
            "kind": "pseudo_gt",
            "schema_version": PSEUDO_GT_SCHEMA_VERSION,
            "manifest_path": str(self.manifest_path.resolve()),
            "manifest_sha256": self.manifest_sha256,
            "selection_mode": self.selection_mode,
            "selection_seed": self.selection_seed,
            "min_quality": self.min_quality,
            "allow_degraded": self.allow_degraded,
            "training_entries": len(self._entries),
            "unique_scenes": len({record["scene_id"] for record in records}),
            "teacher_configuration_hashes": sorted(
                {record["teacher"]["configuration_hash"] for record in records}
            ),
            "validator_configuration_hashes": sorted(
                {record["validator"]["configuration_hash"] for record in records}
            ),
        }
