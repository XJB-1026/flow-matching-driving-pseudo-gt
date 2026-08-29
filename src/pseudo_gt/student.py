"""Explicit feature boundary between dataset sidecars and the student model."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.pseudo_gt.contracts import FeatureContract


@dataclass(frozen=True, slots=True)
class StudentTrainingBatch:
    """Only tensors permitted to reach imitation-learning supervision."""

    ego: torch.Tensor
    neighbors: torch.Tensor
    map_lanes: torch.Tensor
    target_future: torch.Tensor


class StudentTrainingAdapter:
    """Unpack the legacy six-tuple without exposing privileged future state."""

    feature_contract = FeatureContract()

    @classmethod
    def unpack(cls, batch: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> StudentTrainingBatch:
        if len(batch) != 6:
            raise ValueError("student training expects the legacy six-tuple dataset interface")
        (
            ego,
            neighbors,
            map_lanes,
            _teacher_only_neighbor_future,
            _online_reference_line,
            target_future,
        ) = batch
        cls.feature_contract.assert_student_keys(
            ("ego_history", "neighbors_history", "map_lanes")
        )
        if ego.ndim != 3 or ego.shape[-1] < 8:
            raise ValueError("ego history must have shape [B,H,>=8]")
        if neighbors.ndim != 4 or neighbors.shape[-1] < 8:
            raise ValueError("neighbor history must have shape [B,N,H,>=8]")
        if map_lanes.ndim != 4 or map_lanes.shape[-1] < 7:
            raise ValueError("map lanes must have shape [B,L,P,>=7]")
        if (
            target_future.ndim != 4
            or target_future.shape[1] != 1
            or target_future.shape[-1] != 4
        ):
            raise ValueError(
                "current student loss supports exactly one [T,4] target mode; "
                "use all_accepted dataset expansion for multiple pseudo trajectories"
            )
        if not (
            ego.shape[0]
            == neighbors.shape[0]
            == map_lanes.shape[0]
            == target_future.shape[0]
        ):
            raise ValueError("student tensors must share batch size")
        if not all(
            torch.isfinite(tensor).all()
            for tensor in (ego, neighbors, map_lanes, target_future)
        ):
            raise ValueError("student-visible features and target must be finite")
        if map_lanes.shape[-1] > 6 and not torch.allclose(
            map_lanes[..., 6], torch.zeros_like(map_lanes[..., 6])
        ):
            raise ValueError("future-derived map feature 6 cannot reach the student")
        return StudentTrainingBatch(
            ego=ego,
            neighbors=neighbors,
            map_lanes=map_lanes,
            target_future=target_future[:, 0],
        )
