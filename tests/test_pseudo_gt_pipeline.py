from __future__ import annotations

import copy
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel
from src.planning.bicycle_model import bicycle_model
from src.pseudo_gt.contracts import PSEUDO_GT_SCHEMA_VERSION, TeacherCandidate
from src.pseudo_gt.geometry import local_to_world, world_to_local
from src.pseudo_gt.io import (
    PseudoGTDatasetWriter,
    PseudoGTStudentDataset,
    candidate_content_fingerprint,
    configuration_fingerprint,
    read_pseudo_gt_records,
    record_content_fingerprint,
)
from src.pseudo_gt.pipeline import ClosedLoopRelabelingHook, PseudoGTGenerationPipeline
from src.pseudo_gt.scenario import CounterfactualEligibilityChecker, ToyScenarioAdapter
from src.pseudo_gt.student import StudentTrainingAdapter
from src.pseudo_gt.teacher import CandidateGenerator, KinematicSearchTeacher
from src.pseudo_gt.validator import PseudoGTValidator, RewardAndConstraintSpec
from src.training.engine import _checkpoint_selection_key, save_checkpoint
from train import build_parser


def _pipeline(
    config: DataConfig,
    *,
    candidate_count: int = 8,
) -> PseudoGTGenerationPipeline:
    return PseudoGTGenerationPipeline(
        candidate_generator=CandidateGenerator(
            teacher=KinematicSearchTeacher(
                dt=config.dt,
                wheelbase=config.wheelbase,
            ),
            candidate_count=candidate_count,
            base_seed=31,
        ),
        eligibility_checker=CounterfactualEligibilityChecker(),
        validator=PseudoGTValidator(
            spec=RewardAndConstraintSpec(min_quality_score=0.0),
            dt=config.dt,
            reference_length=config.reference_length,
            wheelbase=config.wheelbase,
        ),
    )


def _index_with_interaction(dataset: ToyDataset, level: str) -> int:
    adapter = ToyScenarioAdapter(dataset)
    checker = CounterfactualEligibilityChecker()
    return next(
        index
        for index in range(len(dataset))
        if checker.check(adapter.adapt(index)).interaction_level == level
    )


def test_end_to_end_manifest_replaces_rule_baseline_without_changing_tuple(
    tmp_path,
) -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    path = tmp_path / "pseudo_gt.jsonl"
    pipeline = _pipeline(config)
    summary = pipeline.run(
        dataset,
        PseudoGTDatasetWriter(path),
        indices=[source_index],
    )
    assert summary.accepted_scenes == 1

    record = read_pseudo_gt_records(path)[0]
    assert record["schema_version"] == PSEUDO_GT_SCHEMA_VERSION
    assert record["record_status"] == "accepted"
    assert record["rule_baseline"]["role"] == "baseline_not_expert"
    assert record["rule_baseline"]["used_as_student_supervision"] is False
    assert record["lineage"]["rule_baseline_masked_from_teacher"] is True
    assert len(record["candidates"]) == 8
    assert record["selected_candidate_id"] in record["accepted_candidate_ids"]
    assert record["simulation"]["mode"] == "fixed_log_replay_nonreactive"
    assert record["observation"]["occupancy_available"] is False

    pseudo_dataset = PseudoGTStudentDataset(dataset, path)
    lineage = pseudo_dataset.data_lineage()
    assert lineage["schema_version"] == PSEUDO_GT_SCHEMA_VERSION
    assert len(lineage["manifest_sha256"]) == 64
    assert lineage["training_entries"] == 1
    pseudo_sample = pseudo_dataset[0]
    source_sample = dataset[source_index]
    assert len(pseudo_sample) == 6
    for pseudo_value, source_value in zip(pseudo_sample[:5], source_sample[:5]):
        assert np.array_equal(pseudo_value, source_value)
    assert pseudo_sample[5].shape == source_sample[5].shape
    assert not np.array_equal(pseudo_sample[5], source_sample[5])

    batch = list(next(iter(DataLoader(pseudo_dataset, batch_size=1))))
    batch[3] = torch.full_like(batch[3], float("nan"))
    student_batch = StudentTrainingAdapter.unpack(batch)
    assert student_batch.ego.shape == (1, config.history_steps, config.state_dim)
    assert not hasattr(student_batch, "neighbor_future")
    assert torch.isfinite(student_batch.target_future).all()


def test_high_interaction_fixed_replay_is_rejected_before_teacher(tmp_path) -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "high")
    path = tmp_path / "rejected.jsonl"
    summary = _pipeline(config).run(
        dataset,
        PseudoGTDatasetWriter(path),
        indices=[source_index],
    )
    record = read_pseudo_gt_records(path)[0]
    assert summary.eligibility_rejections == 1
    assert summary.generated_candidates == 0
    assert record["record_status"] == "rejected"
    assert record["simulation"]["counterfactual_valid"] is False
    assert "high_interaction_requires_reactive_agents" in record["failure_reasons"]


def test_hard_collision_cannot_be_offset_by_soft_quality() -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    scenario = ToyScenarioAdapter(dataset).adapt(source_index)
    generator = CandidateGenerator(
        teacher=KinematicSearchTeacher(dt=config.dt, wheelbase=config.wheelbase),
        candidate_count=1,
    )
    candidate = generator.generate(
        scenario.teacher_scene(), source_index=source_index
    )[0]

    neighbors = scenario.neighbors_history.copy()
    neighbors[0, :, 0] = candidate.trajectory[0, 0]
    neighbors[0, :, 1] = candidate.trajectory[0, 1]
    neighbors[0, :, 3] = 0.1
    oracle_future = scenario.neighbor_future.copy()
    oracle_future[0] = candidate.trajectory
    forced_collision = replace(
        scenario,
        neighbors_history=neighbors,
        neighbor_future=oracle_future,
    )
    result = PseudoGTValidator(
        spec=RewardAndConstraintSpec(min_quality_score=0.0),
        dt=config.dt,
        reference_length=config.reference_length,
        wheelbase=config.wheelbase,
    ).validate(forced_collision, [candidate])[0]
    assert result.quality_score > 0.0
    assert result.hard_constraints["collision_free"] is False
    assert result.hard_feasible is False
    assert result.accepted is False


def test_writer_blocks_future_leak_and_stale_sensor_pairing(tmp_path) -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    valid_path = tmp_path / "valid.jsonl"
    _pipeline(config).run(
        dataset,
        PseudoGTDatasetWriter(valid_path),
        indices=[source_index],
    )
    record = read_pseudo_gt_records(valid_path)[0]

    leaked = copy.deepcopy(record)
    leaked["observation"]["student_visible_features"].append("neighbor_future")
    with pytest.raises(ValueError, match="teacher-only"):
        PseudoGTDatasetWriter(tmp_path / "leaked.jsonl").write(leaked)

    stale_sensor = copy.deepcopy(record)
    stale_sensor["observation"]["modality"] = "camera"
    stale_sensor["observation"]["sensor_frames_present"] = True
    stale_sensor["observation"]["sensor_reconstruction_available"] = False
    with pytest.raises(ValueError, match="unreconstructed sensor"):
        PseudoGTDatasetWriter(tmp_path / "sensor.jsonl").write(stale_sensor)

    reconstructed_but_unsupported = copy.deepcopy(record)
    reconstructed_but_unsupported["observation"]["modality"] = "camera_rgb"
    reconstructed_but_unsupported["observation"][
        "sensor_reconstruction_available"
    ] = True
    with pytest.raises(ValueError, match="raw_sensor_reconstruction_not_implemented"):
        PseudoGTDatasetWriter(tmp_path / "sensor_rebuilt.jsonl").write(
            reconstructed_but_unsupported
        )

    bev_without_payload = copy.deepcopy(record)
    bev_without_payload["observation"]["modality"] = "reprojectable_bev"
    with pytest.raises(ValueError, match="reprojectable_bev_requires_occupancy"):
        PseudoGTDatasetWriter(tmp_path / "bev.jsonl").write(bev_without_payload)

    unsupported_occupancy = copy.deepcopy(record)
    unsupported_occupancy["observation"]["occupancy_available"] = True
    unsupported_occupancy["observation"]["occupancy_frame"] = "vehicle_local"
    with pytest.raises(ValueError, match="local_occupancy_requires_reprojection"):
        PseudoGTDatasetWriter(tmp_path / "occupancy.jsonl").write(
            unsupported_occupancy
        )

    duplicate = copy.deepcopy(record)
    duplicate["candidates"][1]["candidate_id"] = duplicate["candidates"][0][
        "candidate_id"
    ]
    with pytest.raises(ValueError, match="IDs must be unique"):
        PseudoGTDatasetWriter(tmp_path / "duplicate.jsonl").write(duplicate)

    non_finite = copy.deepcopy(record)
    non_finite["candidates"][0]["quality_score"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        PseudoGTDatasetWriter(tmp_path / "nan.jsonl").write(non_finite)

    tampered = copy.deepcopy(record)
    tampered["candidates"][0]["trajectory"][0][0] += 1000.0
    with pytest.raises(ValueError, match="candidate content hash"):
        PseudoGTDatasetWriter(tmp_path / "tampered.jsonl").write(tampered)

    rehashed_trajectory = copy.deepcopy(record)
    rehashed_trajectory["candidates"][0]["trajectory"][0][0] += 0.1
    rehashed_trajectory["candidates"][0]["content_hash"] = (
        candidate_content_fingerprint(rehashed_trajectory["candidates"][0])
    )
    rehashed_trajectory["record_content_hash"] = record_content_fingerprint(
        rehashed_trajectory
    )
    rehashed_path = tmp_path / "rehashed_trajectory.jsonl"
    PseudoGTDatasetWriter(rehashed_path).write(rehashed_trajectory)
    with pytest.raises(ValueError, match="source revalidation"):
        PseudoGTStudentDataset(dataset, rehashed_path)

    invalid_accept = copy.deepcopy(record)
    accepted_id = invalid_accept["accepted_candidate_ids"][0]
    accepted_candidate = next(
        item
        for item in invalid_accept["candidates"]
        if item["candidate_id"] == accepted_id
    )
    accepted_candidate["hard_feasible"] = False
    first_constraint = next(iter(accepted_candidate["hard_constraints"]))
    accepted_candidate["hard_constraints"][first_constraint] = False
    accepted_candidate["content_hash"] = candidate_content_fingerprint(
        accepted_candidate
    )
    invalid_accept["record_content_hash"] = record_content_fingerprint(
        invalid_accept
    )
    with pytest.raises(ValueError, match="do not match metrics"):
        PseudoGTDatasetWriter(tmp_path / "invalid_accept.jsonl").write(
            invalid_accept
        )

    fabricated = copy.deepcopy(record)
    forged_candidate = next(
        item for item in fabricated["candidates"] if item["accepted"]
    )
    forged_candidate["hard_constraints"] = {"fabricated_pass": True}
    forged_candidate["content_hash"] = candidate_content_fingerprint(
        forged_candidate
    )
    fabricated["record_content_hash"] = record_content_fingerprint(fabricated)
    with pytest.raises(ValueError, match="canonical v1 keys"):
        PseudoGTDatasetWriter(tmp_path / "fabricated.jsonl").write(fabricated)

    fake_reactive = copy.deepcopy(record)
    fake_reactive["simulation"]["mode"] = "reactive_multi_agent_closed_loop"
    fake_reactive["record_content_hash"] = record_content_fingerprint(fake_reactive)
    with pytest.raises(ValueError, match="unimplemented rollout provider"):
        PseudoGTDatasetWriter(tmp_path / "fake_reactive.jsonl").write(
            fake_reactive
        )

    misbound_validator = copy.deepcopy(record)
    misbound_validator["validator"]["configuration"][
        "reference_length"
    ] = 100.0
    misbound_validator["validator"]["configuration_hash"] = (
        configuration_fingerprint(
            misbound_validator["validator"]["configuration"]
        )
    )
    misbound_validator["record_content_hash"] = record_content_fingerprint(
        misbound_validator
    )
    with pytest.raises(ValueError, match="does not match source DataConfig"):
        PseudoGTDatasetWriter(tmp_path / "misbound_validator.jsonl").write(
            misbound_validator
        )


def test_coordinate_round_trip_and_relabel_hook(tmp_path) -> None:
    points = np.array(((2.0, -1.0), (8.5, 3.2)), dtype=np.float64)
    origin = np.array((13.0, -4.0), dtype=np.float64)
    local = world_to_local(points, origin_xy=origin, origin_yaw=0.73)
    recovered = local_to_world(local, origin_xy=origin, origin_yaw=0.73)
    assert np.allclose(recovered, points, atol=1e-9)

    dataset = ToyDataset(size=32, seed=7, split="train")
    source_index = _index_with_interaction(dataset, "low")
    scenario = ToyScenarioAdapter(dataset).adapt(source_index)
    hook_path = tmp_path / "relabel_requests.jsonl"
    hook = ClosedLoopRelabelingHook(hook_path)
    request_id = hook.record_failure(
        scenario,
        student_trajectory=scenario.rule_baseline_ego_future,
        failure_reasons=["student_off_route"],
        metrics={"lane_deviation_m": 3.0},
        simulation_mode="fixed_log_replay_nonreactive",
        checkpoint_id="fixture-checkpoint",
    )
    request = json.loads(hook_path.read_text(encoding="utf-8"))
    assert request["request_id"] == request_id
    assert request["schema_version"] == "relabel_request.v1"
    assert request["failure_reasons"] == ["student_off_route"]

    stale_sensor = replace(scenario, observation_modality="camera_rgb")
    with pytest.raises(ValueError, match="stale raw sensor"):
        hook.record_failure(
            stale_sensor,
            student_trajectory=scenario.rule_baseline_ego_future,
            failure_reasons=["student_off_route"],
            metrics={"lane_deviation_m": 3.0},
            simulation_mode="fixed_log_replay_nonreactive",
            checkpoint_id="fixture-checkpoint",
        )
    with pytest.raises(ValueError, match="cannot claim reactive"):
        hook.record_failure(
            scenario,
            student_trajectory=scenario.rule_baseline_ego_future,
            failure_reasons=["student_off_route"],
            metrics={"lane_deviation_m": 3.0},
            simulation_mode="reactive_multi_agent_closed_loop",
            checkpoint_id="fixture-checkpoint",
        )
    invalid_trajectory = scenario.rule_baseline_ego_future.copy()
    invalid_trajectory[0, 0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        hook.record_failure(
            scenario,
            student_trajectory=invalid_trajectory,
            failure_reasons=["student_off_route"],
            metrics={"lane_deviation_m": 3.0},
            simulation_mode="fixed_log_replay_nonreactive",
            checkpoint_id="fixture-checkpoint",
        )


def test_pseudo_gt_feature_flag_is_off_by_default() -> None:
    assert TrainConfig().pseudo_gt_manifest is None
    assert TrainConfig().pseudo_gt_allow_degraded is False
    args = build_parser().parse_args([])
    assert args.pseudo_gt_manifest is None
    assert args.pseudo_gt_selection == "best_quality"
    assert args.pseudo_gt_allow_degraded is False


def test_degraded_records_require_explicit_student_opt_in(tmp_path) -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "medium")
    degraded_path = tmp_path / "degraded.jsonl"
    summary = _pipeline(config).run(
        dataset,
        PseudoGTDatasetWriter(degraded_path),
        indices=[source_index],
    )
    assert summary.accepted_scenes == 1
    record = read_pseudo_gt_records(degraded_path)[0]
    assert record["simulation"]["degraded"] is True
    assert record["simulation"]["counterfactual_valid"] is False

    with pytest.raises(ValueError, match="no usable"):
        PseudoGTStudentDataset(dataset, degraded_path)
    assert len(
        PseudoGTStudentDataset(dataset, degraded_path, allow_degraded=True)
    ) == 1

    disguised = copy.deepcopy(record)
    disguised["simulation"]["interaction_level"] = "low"
    disguised["simulation"]["degraded"] = False
    disguised["simulation"]["counterfactual_valid"] = True
    disguised["record_content_hash"] = record_content_fingerprint(disguised)
    disguised_path = tmp_path / "disguised.jsonl"
    PseudoGTDatasetWriter(disguised_path).write(disguised)
    with pytest.raises(ValueError, match="interaction level does not match"):
        PseudoGTStudentDataset(dataset, disguised_path)


def test_student_selection_policies_preserve_multimodal_candidates(tmp_path) -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    path = tmp_path / "multimodal.jsonl"
    _pipeline(config).run(
        dataset,
        PseudoGTDatasetWriter(path),
        indices=[source_index],
    )
    record = read_pseudo_gt_records(path)[0]
    accepted_count = len(record["accepted_candidate_ids"])

    best = PseudoGTStudentDataset(dataset, path, selection_mode="best_quality")
    all_modes = PseudoGTStudentDataset(dataset, path, selection_mode="all_accepted")
    weighted_left = PseudoGTStudentDataset(
        dataset,
        path,
        selection_mode="quality_weighted",
        selection_seed=123,
    )
    weighted_right = PseudoGTStudentDataset(
        dataset,
        path,
        selection_mode="quality_weighted",
        selection_seed=123,
    )
    assert len(best) == 1
    assert len(all_modes) == accepted_count
    assert len(weighted_left) == 1
    assert np.array_equal(weighted_left[0][5], weighted_right[0][5])


def test_pseudo_checkpoint_selection_does_not_use_rule_baseline_ade() -> None:
    unsafe_low_ade = {
        "final_ade": 0.0,
        "oracle_selected_unsafe_rate": 1.0,
        "emergency_stop_rate": 0.0,
        "mean_selected_progress": 0.5,
        "mean_collision_cost": 0.0,
        "mean_conflict_cost": 0.0,
        "mean_red_light_cost": 0.0,
        "flow_selected": 1.0,
    }
    safe_high_ade = {**unsafe_low_ade, "final_ade": 99.0, "oracle_selected_unsafe_rate": 0.0}
    assert _checkpoint_selection_key(
        safe_high_ade, pseudo_gt_enabled=True
    ) < _checkpoint_selection_key(unsafe_low_ade, pseudo_gt_enabled=True)
    assert _checkpoint_selection_key(
        unsafe_low_ade, pseudo_gt_enabled=False
    ) < _checkpoint_selection_key(safe_high_ade, pseudo_gt_enabled=False)


def test_excessive_jerk_is_a_hard_failure() -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    scenario = ToyScenarioAdapter(dataset).adapt(source_index)
    controls = np.zeros((config.future_steps, 2), dtype=np.float32)
    controls[:, 0] = np.where(np.arange(config.future_steps) % 2 == 0, 5.0, -5.0)
    trajectory = bicycle_model(
        torch.from_numpy(controls[None]),
        torch.from_numpy(scenario.ego_history[-1:, :8]),
        dt=config.dt,
        wheelbase=config.wheelbase,
    )[0].numpy()
    candidate = TeacherCandidate(
        candidate_id="high-jerk",
        mode="stress",
        seed=1,
        controls=controls,
        trajectory=trajectory,
        future_assumption="stress_test",
    )
    result = PseudoGTValidator(
        spec=RewardAndConstraintSpec(min_quality_score=0.0),
        dt=config.dt,
        reference_length=config.reference_length,
        wheelbase=config.wheelbase,
    ).validate(scenario, [candidate])[0]
    assert result.metrics["max_abs_jerk_mps3"] > 8.0
    assert result.hard_constraints["jerk_feasible"] is False
    assert result.accepted is False


def test_reactive_flag_without_rollout_provider_is_rejected() -> None:
    dataset = ToyDataset(size=32, seed=7, split="train")
    source_index = _index_with_interaction(dataset, "high")
    scenario = replace(
        ToyScenarioAdapter(dataset).adapt(source_index),
        reactive_agents_available=True,
    )
    decision = CounterfactualEligibilityChecker().check(scenario)
    assert decision.eligible is False
    assert decision.degraded is True
    assert decision.simulation_mode == "reactive_rollout_provider_unavailable"
    assert "reactive_rollout_provider_not_implemented" in decision.reasons


def test_non_default_wheelbase_is_bound_into_teacher_and_validator(tmp_path) -> None:
    config = DataConfig(wheelbase=4.1)
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    path = tmp_path / "wheelbase.jsonl"
    summary = _pipeline(config).run(
        dataset,
        PseudoGTDatasetWriter(path),
        indices=[source_index],
    )
    assert summary.trainable_scenes == 1
    record = read_pseudo_gt_records(path)[0]
    assert record["teacher"]["configuration"]["wheelbase"] == 4.1
    assert record["validator"]["configuration"]["wheelbase"] == 4.1


def test_pipeline_rejects_misbound_validator_geometry(tmp_path) -> None:
    config = DataConfig()
    dataset = ToyDataset(size=32, seed=7, split="train", config=config)
    source_index = _index_with_interaction(dataset, "low")
    pipeline = PseudoGTGenerationPipeline(
        candidate_generator=CandidateGenerator(
            teacher=KinematicSearchTeacher(
                dt=config.dt,
                wheelbase=config.wheelbase,
            ),
            candidate_count=4,
        ),
        eligibility_checker=CounterfactualEligibilityChecker(),
        validator=PseudoGTValidator(
            spec=RewardAndConstraintSpec(min_quality_score=0.0),
            dt=config.dt,
            reference_length=100.0,
            wheelbase=config.wheelbase,
        ),
    )
    with pytest.raises(ValueError, match="does not match source DataConfig"):
        pipeline.run(
            dataset,
            PseudoGTDatasetWriter(tmp_path / "misbound.jsonl"),
            indices=[source_index],
        )


def test_default_checkpoint_does_not_add_pseudo_lineage(tmp_path) -> None:
    data_config = DataConfig()
    model_config = ModelConfig()
    train_config = TrainConfig()
    model = DIPPModel(data_config=data_config, model_config=model_config)
    legacy_path = tmp_path / "legacy.pt"
    save_checkpoint(
        legacy_path,
        model=model,
        data_config=data_config,
        model_config=model_config,
        train_config=train_config,
        epoch=0,
        metrics={},
    )
    legacy_payload = torch.load(
        legacy_path, map_location="cpu", weights_only=True
    )
    assert "data_lineage" not in legacy_payload
    assert not any(
        key.startswith("pseudo_gt_") for key in legacy_payload["train_config"]
    )

    pseudo_path = tmp_path / "pseudo.pt"
    save_checkpoint(
        pseudo_path,
        model=model,
        data_config=data_config,
        model_config=model_config,
        train_config=replace(train_config, pseudo_gt_manifest="fixture.jsonl"),
        epoch=0,
        metrics={},
        data_lineage={"kind": "pseudo_gt", "manifest_sha256": "abc"},
    )
    pseudo_payload = torch.load(pseudo_path, map_location="cpu", weights_only=True)
    assert pseudo_payload["data_lineage"]["manifest_sha256"] == "abc"
    assert "pseudo_gt_manifest" in pseudo_payload["train_config"]


def test_non_finite_teacher_and_validator_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="teacher dynamics"):
        KinematicSearchTeacher(dt=float("nan"))
    with pytest.raises(ValueError, match="constraint thresholds"):
        RewardAndConstraintSpec(max_jerk_mps3=float("inf"))
    with pytest.raises(ValueError, match="dt must be positive"):
        PseudoGTValidator(dt=float("nan"))
