"""Candidate generation, rule scoring, Top-K selection and fallback planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from src.models.anchor_net import CONTROL_BEHAVIOR_NAMES
from src.models.interaction import build_conflict_zones, predict_neighbor_futures
from src.planning.bicycle_model import bicycle_model
from src.planning.rules import CandidateRuleMetrics, evaluate_candidate_rules

if TYPE_CHECKING:
    from src.models.dipp_model import DIPPModel


@dataclass(slots=True)
class PlannerResult:
    trajectory: torch.Tensor
    candidate_controls: torch.Tensor
    candidate_trajectories: torch.Tensor
    candidate_scores: torch.Tensor
    candidate_feasible: torch.Tensor
    candidate_behavior_ids: torch.Tensor
    selected_behavior: list[str]
    fallback_type: list[str]
    rule_metrics: CandidateRuleMetrics


class FlowCandidatePlanner:
    """A transparent educational planner around the learned Flow generator.

    The exact planner imported by the uploaded script was not provided.  This
    class therefore reconstructs the *visible interface* with explicit,
    inspectable rules: anchor Top-K, optional local resampling, Flow integration,
    lane/collision/red-light checks, comfort scoring, and emergency-stop fallback.
    """

    def __init__(
        self,
        *,
        flow_steps: int = 8,
        top_k: int = 4,
        planner_iters: int = 1,
        resamples_per_anchor: int = 2,
        resample_noise: float = 0.035,
        safety_distance: float = 2.2,
    ) -> None:
        if flow_steps <= 0:
            raise ValueError("flow_steps must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if planner_iters <= 0:
            raise ValueError("planner_iters must be positive")
        if resamples_per_anchor <= 0:
            raise ValueError("resamples_per_anchor must be positive")
        if safety_distance <= 0.0:
            raise ValueError("safety_distance must be positive")
        self.flow_steps = int(flow_steps)
        self.top_k = int(top_k)
        self.planner_iters = int(planner_iters)
        self.resamples_per_anchor = int(resamples_per_anchor)
        self.resample_noise = float(resample_noise)
        self.safety_distance = float(safety_distance)

    @torch.no_grad()
    def plan(
        self,
        model: "DIPPModel",
        ego: torch.Tensor,
        neighbors: torch.Tensor,
        map_lanes: torch.Tensor,
        ref_line: torch.Tensor,
    ) -> PlannerResult:
        model.eval()
        agent_map, agent_agent, anchors, anchor_logits = model.flow_matching_condition(
            ego, neighbors, map_lanes
        )
        batch_size, anchor_count, future_steps, _ = anchors.shape
        top_k = min(self.top_k, anchor_count)
        top_logits, top_indices = torch.topk(anchor_logits, k=top_k, dim=1)
        selected = _gather_candidates(anchors, top_indices)
        selected_behavior_ids = top_indices % len(CONTROL_BEHAVIOR_NAMES)

        # Duplicate each promising anchor and add small local perturbations.
        pool = selected[:, :, None].expand(
            -1, -1, self.resamples_per_anchor, -1, -1
        ).reshape(batch_size, top_k * self.resamples_per_anchor, future_steps, 2)
        pool_logits = top_logits[:, :, None].expand(
            -1, -1, self.resamples_per_anchor
        ).reshape(batch_size, -1)
        pool_behavior_ids = selected_behavior_ids[:, :, None].expand(
            -1, -1, self.resamples_per_anchor
        ).reshape(batch_size, -1)
        if self.resamples_per_anchor > 1:
            noise = torch.randn_like(pool) * self.resample_noise
            # Keep the first copy of each anchor deterministic.
            noise = noise.view(batch_size, top_k, self.resamples_per_anchor, future_steps, 2)
            noise[:, :, 0] = 0.0
            pool = pool + noise.reshape_as(pool)

        final_metrics: CandidateRuleMetrics | None = None
        final_scores: torch.Tensor | None = None
        final_trajectories: torch.Tensor | None = None
        neighbor_prediction = predict_neighbor_futures(
            neighbors, future_steps, dt=model.data_config.dt
        )
        conflict_zones = build_conflict_zones(
            map_lanes,
            reference_length=model.data_config.reference_length,
            radius=self.safety_distance,
        )

        for iteration in range(self.planner_iters):
            if iteration == 0:
                start_time = 0.0
            else:
                # Resampled controls are already closer to target-like regions,
                # so continue from a later Flow time rather than restarting at 0.
                start_time = min(0.85, 0.55 + 0.15 * (iteration - 1))
            refined = model.integrate_flow_controls(
                pool,
                agent_map,
                agent_agent,
                steps=self.flow_steps,
                start_time=start_time,
            )
            flat_controls = refined.reshape(-1, future_steps, 2)
            initial = ego[:, None, -1, :8].expand(
                -1, refined.shape[1], -1
            ).reshape(-1, 8)
            trajectories = bicycle_model(
                flat_controls,
                initial,
                dt=model.data_config.dt,
                wheelbase=model.data_config.wheelbase,
            ).view(batch_size, refined.shape[1], future_steps, 4)
            metrics = evaluate_candidate_rules(
                trajectories,
                refined,
                neighbors,
                map_lanes,
                ref_line,
                dt=model.data_config.dt,
                reference_length=model.data_config.reference_length,
                collision_distance=self.safety_distance,
                neighbor_prediction=neighbor_prediction,
                conflict_zones=conflict_zones,
            )
            log_prior = torch.log_softmax(pool_logits, dim=1)
            scores = (
                2.0 * metrics.lane_deviation
                + 25.0 * metrics.collision_cost
                + 20.0 * metrics.conflict_cost
                + 30.0 * metrics.red_light_cost
                + 0.35 * metrics.comfort_cost
                - 1.0 * metrics.progress
                - 0.15 * log_prior
            )

            final_metrics = metrics
            final_scores = scores
            final_trajectories = trajectories
            pool = refined

            if iteration + 1 < self.planner_iters:
                keep = min(top_k, scores.shape[1])
                keep_indices = torch.topk(scores, k=keep, dim=1, largest=False).indices
                kept_controls = _gather_candidates(refined, keep_indices)
                kept_logits = torch.gather(pool_logits, 1, keep_indices)
                kept_behavior_ids = torch.gather(pool_behavior_ids, 1, keep_indices)
                pool = kept_controls[:, :, None].expand(
                    -1, -1, self.resamples_per_anchor, -1, -1
                ).reshape(batch_size, keep * self.resamples_per_anchor, future_steps, 2)
                pool_logits = kept_logits[:, :, None].expand(
                    -1, -1, self.resamples_per_anchor
                ).reshape(batch_size, -1)
                pool_behavior_ids = kept_behavior_ids[:, :, None].expand(
                    -1, -1, self.resamples_per_anchor
                ).reshape(batch_size, -1)
                noise_scale = self.resample_noise * (0.5 ** (iteration + 1))
                pool = pool + noise_scale * torch.randn_like(pool)

        assert final_metrics is not None
        assert final_scores is not None
        assert final_trajectories is not None

        feasible_scores = final_scores.masked_fill(
            ~final_metrics.feasible, float("inf")
        )
        has_feasible = final_metrics.feasible.any(dim=1)
        best_feasible_index = feasible_scores.argmin(dim=1)
        selected_trajectory = final_trajectories[
            torch.arange(batch_size, device=ego.device), best_feasible_index
        ]

        fallback_types = ["flow" if bool(flag) else "emergency_stop" for flag in has_feasible]
        selected_behavior_ids = pool_behavior_ids[
            torch.arange(batch_size, device=ego.device), best_feasible_index
        ]
        selected_behavior = [
            CONTROL_BEHAVIOR_NAMES[int(behavior_id)] if bool(has_flow) else "emergency_stop"
            for behavior_id, has_flow in zip(
                selected_behavior_ids.detach().cpu(), has_feasible.detach().cpu()
            )
        ]
        if not bool(has_feasible.all()):
            fallback_controls = _emergency_stop_controls(
                ego, future_steps, dt=model.data_config.dt
            )
            fallback_trajectory = bicycle_model(
                fallback_controls,
                ego[:, -1, :8],
                dt=model.data_config.dt,
                wheelbase=model.data_config.wheelbase,
            )
            selected_trajectory = torch.where(
                has_feasible[:, None, None], selected_trajectory, fallback_trajectory
            )

        return PlannerResult(
            trajectory=selected_trajectory,
            candidate_controls=pool,
            candidate_trajectories=final_trajectories,
            candidate_scores=final_scores,
            candidate_feasible=final_metrics.feasible,
            candidate_behavior_ids=pool_behavior_ids,
            selected_behavior=selected_behavior,
            fallback_type=fallback_types,
            rule_metrics=final_metrics,
        )


def _gather_candidates(candidates: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather candidate dimension 1 for tensors shaped [B,C,...]."""

    expand_shape = list(indices.shape) + [1] * (candidates.ndim - 2)
    expanded_indices = indices.view(*expand_shape).expand(
        *indices.shape, *candidates.shape[2:]
    )
    return torch.gather(candidates, dim=1, index=expanded_indices)


def _emergency_stop_controls(
    ego: torch.Tensor, future_steps: int, *, dt: float
) -> torch.Tensor:
    current_speed = torch.hypot(ego[:, -1, 3], ego[:, -1, 4])
    braking_time = max(dt, future_steps * dt * 0.75)
    deceleration = (-current_speed / braking_time).clamp(min=-4.0, max=-0.5)
    controls = torch.zeros(
        ego.shape[0], future_steps, 2, device=ego.device, dtype=ego.dtype
    )
    controls[..., 0] = deceleration[:, None]
    return controls
