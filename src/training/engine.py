"""Training and evaluation loops for the educational project."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.toy_dataset import ToyDataset
from src.models.anchor_net import CONTROL_BEHAVIOR_NAMES
from src.models.dipp_model import DIPPModel
from src.models.interaction import (
    build_conflict_zones,
    prediction_from_oracle_future,
    predict_neighbor_futures,
)
from src.planning.bicycle_model import bicycle_model, controls_from_ego_future
from src.planning.flow_candidate_planner import FlowCandidatePlanner
from src.planning.rules import dynamic_collision_and_conflict_cost
from src.pseudo_gt.io import PseudoGTStudentDataset
from src.pseudo_gt.student import StudentTrainingAdapter
from src.training.losses import LossBreakdown, compute_training_losses
from src.visualization.plotting import (
    plot_candidates,
    plot_intersection_decision,
    plot_training_curves,
)


ARCHITECTURE_VERSION = "intersection_conflict_v2"
_PSEUDO_GT_TRAIN_FIELDS = {
    "pseudo_gt_manifest",
    "pseudo_gt_selection",
    "pseudo_gt_min_quality",
    "pseudo_gt_allow_degraded",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def _serialized_train_config(train_config: TrainConfig) -> dict[str, Any]:
    """Preserve the legacy checkpoint/config shape while the feature is off."""

    payload = asdict(train_config)
    if train_config.pseudo_gt_manifest is None:
        for key in _PSEUDO_GT_TRAIN_FIELDS:
            payload.pop(key)
    return payload


def train_one_epoch(
    model: DIPPModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    train_config: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals = {
        "loss": 0.0,
        "anchor_loss": 0.0,
        "anchor_regression": 0.0,
        "anchor_classification": 0.0,
        "flow_loss": 0.0,
        "diversity_loss": 0.0,
        "comfort_loss": 0.0,
        "red_light_loss": 0.0,
        "collision_loss": 0.0,
        "conflict_loss": 0.0,
    }
    batch_count = 0

    for raw_batch in loader:
        student_batch = StudentTrainingAdapter.unpack(raw_batch)
        ego = student_batch.ego.to(device)
        neighbors = student_batch.neighbors.to(device)
        map_lanes = student_batch.map_lanes.to(device)
        gt_future = student_batch.target_future.to(device)
        target_controls = controls_from_ego_future(
            ego,
            gt_future,
            dt=model.data_config.dt,
            wheelbase=model.data_config.wheelbase,
            max_acceleration=model.model_config.max_acceleration,
            max_steering=model.model_config.max_steering,
        )
        breakdown = compute_training_losses(
            model=model,
            ego=ego,
            neighbors=neighbors,
            map_lanes=map_lanes,
            target_controls=target_controls,
            train_config=train_config,
        )

        optimizer.zero_grad(set_to_none=True)
        breakdown.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        optimizer.step()

        totals["loss"] += breakdown.total.item()
        totals["anchor_loss"] += breakdown.anchor.item()
        totals["anchor_regression"] += breakdown.anchor_regression.item()
        totals["anchor_classification"] += breakdown.anchor_classification.item()
        totals["flow_loss"] += breakdown.flow.item()
        totals["diversity_loss"] += breakdown.diversity.item()
        totals["comfort_loss"] += breakdown.comfort.item()
        totals["red_light_loss"] += breakdown.red_light.item()
        totals["collision_loss"] += breakdown.collision.item()
        totals["conflict_loss"] += breakdown.conflict.item()
        batch_count += 1

    if batch_count == 0:
        raise RuntimeError("training loader produced no batches")
    return {key: value / batch_count for key, value in totals.items()}


@torch.no_grad()
def evaluate_model(
    model: DIPPModel,
    dataset: ToyDataset,
    train_config: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    loader = DataLoader(
        dataset,
        batch_size=train_config.eval_batch_size,
        shuffle=False,
    )
    model.eval()
    total_samples = 0
    total_min_ade = 0.0
    total_final_ade = 0.0
    total_feasible = 0.0
    total_candidates = 0
    total_flow_selected = 0.0
    total_collision_cost = 0.0
    total_conflict_cost = 0.0
    total_red_cost = 0.0
    total_oracle_collision = 0.0
    total_emergency_stop = 0.0
    total_selected_progress = 0.0

    planner = FlowCandidatePlanner(
        flow_steps=train_config.sample_steps,
        top_k=train_config.top_k,
        planner_iters=train_config.planner_iters,
        resamples_per_anchor=train_config.resamples_per_anchor,
        safety_distance=train_config.safety_distance,
    )

    for ego, neighbors, map_lanes, neighbor_future, ref_line, gt_future in loader:
        ego = ego.to(device)
        neighbors = neighbors.to(device)
        map_lanes = map_lanes.to(device)
        ref_line = ref_line.to(device)
        gt = gt_future[:, 0].to(device)
        neighbor_future = neighbor_future.to(device)

        candidate_controls = model.sample_flow_controls(
            ego,
            neighbors,
            map_lanes,
            flow_steps=train_config.sample_steps,
        )
        assert isinstance(candidate_controls, torch.Tensor)
        batch_size, anchor_count, future_steps, _ = candidate_controls.shape
        initial = ego[:, None, -1, :8].expand(
            -1, anchor_count, -1
        ).reshape(batch_size * anchor_count, -1)
        candidate_trajectories = bicycle_model(
            candidate_controls.reshape(batch_size * anchor_count, future_steps, 2),
            initial,
            dt=model.data_config.dt,
            wheelbase=model.data_config.wheelbase,
        ).view(batch_size, anchor_count, future_steps, 4)
        candidate_ade = torch.linalg.vector_norm(
            candidate_trajectories[..., :2] - gt[:, None, :, :2], dim=-1
        ).mean(dim=-1)
        min_ade = candidate_ade.min(dim=1).values

        result = model.plan_with_flow_matching(
            ego, neighbors, map_lanes, ref_line, planner
        )
        final_ade = torch.linalg.vector_norm(
            result.trajectory[..., :2] - gt[..., :2], dim=-1
        ).mean(dim=-1)
        final_reference_distance = torch.linalg.vector_norm(
            result.trajectory[:, -1, None, :2] - ref_line[:, :, :2], dim=-1
        )
        selected_progress = final_reference_distance.argmin(dim=-1).to(
            result.trajectory.dtype
        ) / max(1, ref_line.shape[1] - 1)

        total_samples += batch_size
        total_min_ade += min_ade.sum().item()
        total_final_ade += final_ade.sum().item()
        total_selected_progress += selected_progress.sum().item()
        total_feasible += result.candidate_feasible.float().sum().item()
        total_candidates += result.candidate_feasible.numel()
        total_flow_selected += sum(value == "flow" for value in result.fallback_type)
        total_collision_cost += result.rule_metrics.collision_cost.mean(dim=1).sum().item()
        total_conflict_cost += result.rule_metrics.conflict_cost.mean(dim=1).sum().item()
        total_red_cost += result.rule_metrics.red_light_cost.mean(dim=1).sum().item()
        total_emergency_stop += sum(
            value == "emergency_stop" for value in result.fallback_type
        )

        # Dataset future is an *oracle evaluator only*.  It is never passed to
        # model or planner, and shows whether the selected trajectory is safe
        # under the known synthetic future rather than just our conservative
        # hypothesis envelope.
        oracle_prediction = prediction_from_oracle_future(neighbor_future, neighbors)
        oracle_zones = build_conflict_zones(
            map_lanes,
            reference_length=model.data_config.reference_length,
            radius=train_config.safety_distance,
        )
        oracle_risk = dynamic_collision_and_conflict_cost(
            result.trajectory[:, None, :, :2],
            oracle_prediction,
            oracle_zones,
            safety_radius=train_config.safety_distance,
        )
        total_oracle_collision += (~oracle_risk.feasible[:, 0]).sum().item()

    metrics = {
        "min_candidate_ade": total_min_ade / total_samples,
        "final_ade": total_final_ade / total_samples,
        "flow_feasible_rate": total_feasible / max(1, total_candidates),
        "flow_selected": total_flow_selected / total_samples,
        "emergency_stop_rate": total_emergency_stop / total_samples,
        "mean_collision_cost": total_collision_cost / total_samples,
        "mean_conflict_cost": total_conflict_cost / total_samples,
        "mean_red_light_cost": total_red_cost / total_samples,
        "oracle_selected_unsafe_rate": total_oracle_collision / total_samples,
    }
    if train_config.pseudo_gt_manifest is not None:
        metrics["mean_selected_progress"] = total_selected_progress / total_samples
    return metrics


@torch.no_grad()
def visualise_fixed_sample(
    model: DIPPModel,
    dataset: ToyDataset,
    train_config: TrainConfig,
    device: torch.device,
    output_path: str | Path,
) -> None:
    # A crossing case is the most informative fixed illustration of the new
    # same-time conflict logic.  Fall back to the first sample for tiny sets.
    sample_index = next(
        (index for index in range(len(dataset)) if dataset.describe(index).crossing_agent),
        0,
    )
    sample = dataset[sample_index]
    ego, neighbors, map_lanes, _, ref_line, gt_future = sample
    ego_t = torch.from_numpy(ego).unsqueeze(0).to(device)
    neighbors_t = torch.from_numpy(neighbors).unsqueeze(0).to(device)
    map_lanes_t = torch.from_numpy(map_lanes).unsqueeze(0).to(device)
    ref_line_t = torch.from_numpy(ref_line).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(gt_future[:, :, :4]).to(device)

    planner = FlowCandidatePlanner(
        flow_steps=train_config.sample_steps,
        top_k=train_config.top_k,
        planner_iters=train_config.planner_iters,
        resamples_per_anchor=train_config.resamples_per_anchor,
        safety_distance=train_config.safety_distance,
    )
    result = model.plan_with_flow_matching(
        ego_t, neighbors_t, map_lanes_t, ref_line_t, planner
    )
    plot_candidates(
        ref_line=ref_line_t,
        gt=gt_t,
        candidate_trajectories=result.candidate_trajectories,
        selected=result.trajectory,
        neighbors=neighbors_t,
        feasible=result.candidate_feasible,
        scores=result.candidate_scores,
        output_path=output_path,
    )
    _, _, tokens = model.encode_with_tokens(ego_t, neighbors_t, map_lanes_t)
    prediction = predict_neighbor_futures(
        neighbors_t, model.data_config.future_steps, dt=model.data_config.dt
    )
    conflict_zones = build_conflict_zones(
        map_lanes_t,
        reference_length=model.data_config.reference_length,
        radius=train_config.safety_distance,
    )
    behavior_ids = result.candidate_behavior_ids[0].detach().cpu().tolist()
    behavior_names = [CONTROL_BEHAVIOR_NAMES[index] for index in behavior_ids]
    output_path = Path(output_path)
    plot_intersection_decision(
        ref_line=ref_line_t,
        gt=gt_t,
        candidate_trajectories=result.candidate_trajectories,
        selected=result.trajectory,
        neighbors=neighbors_t,
        neighbor_prediction=prediction.trajectories,
        conflict_zones=conflict_zones,
        feasible=result.candidate_feasible,
        scores=result.candidate_scores,
        behavior_names=behavior_names,
        selected_behavior=result.selected_behavior[0],
        attention_weights=tokens["attention_weights"],
        timewise_min_distance=result.rule_metrics.timewise_min_distance,
        output_path=output_path.with_name(f"{output_path.stem}_intersection.png"),
        title=(
            "Intersection decision: "
            f"{dataset.describe(sample_index).behavior_name} demonstration"
        ),
    )


def save_checkpoint(
    path: str | Path,
    *,
    model: DIPPModel,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    epoch: int,
    metrics: dict[str, float],
    data_lineage: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "architecture_version": ARCHITECTURE_VERSION,
        "model_state": model.state_dict(),
        "data_config": asdict(data_config),
        "model_config": asdict(model_config),
        "train_config": _serialized_train_config(train_config),
        "epoch": epoch,
        "metrics": metrics,
    }
    if data_lineage is not None:
        payload["data_lineage"] = data_lineage
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[DIPPModel, DataConfig, ModelConfig, TrainConfig, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    data_config = DataConfig(**checkpoint["data_config"])
    model_config = ModelConfig(**checkpoint["model_config"])
    train_config = TrainConfig(**checkpoint["train_config"])
    model = DIPPModel(data_config=data_config, model_config=model_config).to(device)
    try:
        model.load_state_dict(checkpoint["model_state"])
    except RuntimeError as error:
        version = checkpoint.get("architecture_version", "legacy/unknown")
        raise RuntimeError(
            "Checkpoint is incompatible with the current intersection-conflict "
            f"architecture (checkpoint version: {version}). Retrain it with the "
            "current source; strict loading intentionally prevents silently "
            "using an untrained safety/attention branch."
        ) from error
    return model, data_config, model_config, train_config, checkpoint


def train_project(
    *,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    visualize_every: int = 1,
) -> tuple[DIPPModel, list[dict[str, float]]]:
    set_seed(train_config.seed)
    device = torch.device(train_config.device)
    base_train_set = ToyDataset(
        size=train_config.train_size,
        seed=train_config.seed,
        split="train",
        config=data_config,
    )
    train_set = (
        PseudoGTStudentDataset(
            base_train_set,
            train_config.pseudo_gt_manifest,
            selection_mode=train_config.pseudo_gt_selection,
            min_quality=train_config.pseudo_gt_min_quality,
            selection_seed=train_config.seed,
            allow_degraded=train_config.pseudo_gt_allow_degraded,
        )
        if train_config.pseudo_gt_manifest is not None
        else base_train_set
    )
    val_set = ToyDataset(
        size=train_config.val_size,
        seed=train_config.seed,
        split="val",
        config=data_config,
    )
    data_lineage = (
        train_set.data_lineage()
        if isinstance(train_set, PseudoGTStudentDataset)
        else None
    )
    loader = DataLoader(
        train_set,
        batch_size=train_config.batch_size,
        shuffle=True,
    )
    model = DIPPModel(
        data_config=data_config,
        model_config=model_config,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_payload: dict[str, Any] = {
        "data": asdict(data_config),
        "model": asdict(model_config),
        "train": _serialized_train_config(train_config),
    }
    if data_lineage is not None:
        config_payload["data_lineage"] = data_lineage
    (output_dir / "config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    history: list[dict[str, float]] = []
    best_selection_key: tuple[float, ...] | None = None
    for epoch in range(1, train_config.epochs + 1):
        train_metrics = train_one_epoch(
            model, loader, optimizer, train_config, device
        )
        validation_metrics = evaluate_model(
            model, val_set, train_config, device
        )
        row = {"epoch": float(epoch), **train_metrics, **validation_metrics}
        history.append(row)
        print(
            f"epoch={epoch:02d} "
            f"loss={row['loss']:.4f} "
            f"anchor={row['anchor_loss']:.4f} "
            f"flow={row['flow_loss']:.4f} "
            f"minADE={row['min_candidate_ade']:.3f} "
            f"finalADE={row['final_ade']:.3f} "
            f"feasible={row['flow_feasible_rate']:.1%} "
            f"flow_selected={row['flow_selected']:.1%}"
        )

        if visualize_every > 0 and epoch % visualize_every == 0:
            visualise_fixed_sample(
                model,
                val_set,
                train_config,
                device,
                output_dir / f"validation_epoch_{epoch:03d}.png",
            )

        save_checkpoint(
            output_dir / "checkpoints" / "last.pt",
            model=model,
            data_config=data_config,
            model_config=model_config,
            train_config=train_config,
            epoch=epoch,
            metrics=row,
            data_lineage=data_lineage,
        )
        selection_key = _checkpoint_selection_key(
            validation_metrics,
            pseudo_gt_enabled=train_config.pseudo_gt_manifest is not None,
        )
        if best_selection_key is None or selection_key < best_selection_key:
            best_selection_key = selection_key
            save_checkpoint(
                output_dir / "checkpoints" / "best.pt",
                model=model,
                data_config=data_config,
                model_config=model_config,
                train_config=train_config,
                epoch=epoch,
                metrics=row,
                data_lineage=data_lineage,
            )

    _write_metrics_csv(history, output_dir / "metrics.csv")
    plot_training_curves(history, output_dir / "training_curves.png")
    return model, history


def _checkpoint_selection_key(
    metrics: dict[str, float],
    *,
    pseudo_gt_enabled: bool,
) -> tuple[float, ...]:
    """Use rule-baseline ADE only for the unchanged legacy training path.

    In pseudo-GT mode the original rule ego trajectory remains a diagnostic,
    not a model-selection oracle.  Lexicographic safety/fallback costs prevent
    a soft improvement from offsetting a worse hard-unsafe rate.
    """

    if not pseudo_gt_enabled:
        return (metrics["final_ade"],)
    return (
        metrics["oracle_selected_unsafe_rate"],
        metrics["emergency_stop_rate"],
        -metrics["mean_selected_progress"],
        metrics["mean_collision_cost"],
        metrics["mean_conflict_cost"],
        metrics["mean_red_light_cost"],
        -metrics["flow_selected"],
    )


def _write_metrics_csv(history: list[dict[str, float]], path: Path) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
