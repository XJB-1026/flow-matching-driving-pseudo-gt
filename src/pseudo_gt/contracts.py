"""Typed contracts shared by the pseudo-GT pipeline.

The contracts intentionally distinguish student-visible observations from
teacher-only evaluator state and from the rule-generated ego baseline.  A
teacher never receives the baseline through :class:`TeacherScene`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


PSEUDO_GT_SCHEMA_VERSION = "pseudo_gt.v1"
RELABEL_REQUEST_SCHEMA_VERSION = "relabel_request.v1"


@dataclass(frozen=True, slots=True)
class FeatureContract:
    """Declare feature visibility and enforce the deployment-time boundary."""

    student_visible: tuple[str, ...] = (
        "ego_history",
        "neighbors_history",
        "map_lanes",
    )
    online_context: tuple[str, ...] = ("reference_line",)
    teacher_only: tuple[str, ...] = (
        "neighbor_future",
        "rule_baseline_ego_future",
        "scenario_description",
    )

    def assert_student_keys(self, keys: set[str] | tuple[str, ...] | list[str]) -> None:
        visible = set(keys)
        leaked = visible.intersection(self.teacher_only)
        if leaked:
            names = ", ".join(sorted(leaked))
            raise ValueError(f"teacher-only features leaked to the student: {names}")
        unexpected = visible.difference(self.student_visible)
        if unexpected:
            names = ", ".join(sorted(unexpected))
            raise ValueError(f"undeclared student-visible features: {names}")


@dataclass(frozen=True, slots=True)
class TeacherScene:
    """World-state view available to a trajectory teacher.

    Oracle neighbour future and the rule ego baseline are both omitted by
    construction.  The independent validator receives the full adapted scene
    through a separate interface.
    """

    scene_id: str
    ego_history: np.ndarray
    neighbors_history: np.ndarray
    map_lanes: np.ndarray
    reference_line: np.ndarray
    future_steps: int
    coordinate_frame: dict[str, Any]
    observation_modality: str


@dataclass(frozen=True, slots=True)
class AdaptedScenario:
    """A source sample separated into student, online, and diagnostic fields."""

    scene_id: str
    source_index: int
    source_seed: int
    split: str
    data_config: dict[str, Any]
    ego_history: np.ndarray
    neighbors_history: np.ndarray
    map_lanes: np.ndarray
    neighbor_future: np.ndarray
    reference_line: np.ndarray
    rule_baseline_ego_future: np.ndarray
    scenario_description: dict[str, Any]
    coordinate_frame: dict[str, Any]
    feature_contract: FeatureContract = field(default_factory=FeatureContract)
    observation_modality: str = "vector_world_state"
    sensor_frames_present: bool = False
    sensor_reconstruction_available: bool = False
    occupancy_available: bool = False
    occupancy_frame: str = "none"
    occupancy_reprojection_available: bool = False
    reactive_agents_available: bool = False

    def teacher_scene(self) -> TeacherScene:
        """Return a view that masks the rule-generated ego trajectory."""

        return TeacherScene(
            scene_id=self.scene_id,
            ego_history=self.ego_history,
            neighbors_history=self.neighbors_history,
            map_lanes=self.map_lanes,
            reference_line=self.reference_line,
            future_steps=int(self.neighbor_future.shape[1]),
            coordinate_frame=self.coordinate_frame,
            observation_modality=self.observation_modality,
        )

    def student_feature_keys(self) -> tuple[str, ...]:
        keys = ("ego_history", "neighbors_history", "map_lanes")
        self.feature_contract.assert_student_keys(keys)
        return keys


@dataclass(frozen=True, slots=True)
class EligibilityDecision:
    """Counterfactual-validity decision made before candidate generation."""

    eligible: bool
    interaction_level: str
    simulation_mode: str
    degraded: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TeacherCandidate:
    """One proposed pseudo-label trajectory and its reproducibility metadata."""

    candidate_id: str
    mode: str
    seed: int
    controls: np.ndarray
    trajectory: np.ndarray
    future_assumption: str
    proposal_prior: float | None = None


@dataclass(frozen=True, slots=True)
class ValidatedCandidate:
    """Independent validation result for one teacher candidate."""

    candidate: TeacherCandidate
    accepted: bool
    hard_feasible: bool
    hard_constraints: dict[str, bool]
    metrics: dict[str, float]
    quality_score: float
    rejection_reasons: tuple[str, ...]


@runtime_checkable
class TrajectoryTeacher(Protocol):
    """Replaceable teacher interface; SAC would be one possible adapter."""

    name: str
    version: str

    def configuration(self) -> dict[str, Any]:
        """Return all knobs needed to reproduce generated candidates."""

    def generate(
        self,
        scene: TeacherScene,
        *,
        count: int,
        seed: int,
    ) -> list[TeacherCandidate]:
        """Generate multiple proposals without reading the rule ego baseline."""
