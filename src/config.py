"""Central configuration for the educational Flow Matching project.

The project deliberately keeps dimensions small so every tensor can be printed,
visualised, and trained on CPU.  The defaults are not production values.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Literal


@dataclass(slots=True)
class DataConfig:
    """Geometry and tensor dimensions used by the synthetic driving dataset."""

    history_steps: int = 8
    future_steps: int = 30
    num_neighbors: int = 3
    state_dim: int = 8
    # The toy intersection exposes an ego route, a crossing corridor, and an
    # adjacent lane.  Keeping these as separate polylines makes lane-token
    # attention meaningful instead of attending to a single pooled map token.
    map_lanes: int = 3
    map_points: int = 80
    # Feature 6 is deliberately reserved and zeroed before map encoding: it
    # used to contain a future-derived behaviour label in an earlier tutorial
    # version.  Feature 9 is an observation-derived lane-role code.
    map_feature_dim: int = 10
    dt: float = 0.1
    wheelbase: float = 3.089
    lane_width: float = 3.6
    reference_length: float = 35.0


@dataclass(slots=True)
class ModelConfig:
    """Small network dimensions chosen for fast CPU experiments."""

    hidden_dim: int = 64
    flow_anchors: int = 4
    interaction_heads: int = 4
    transformer_heads: int = 4
    transformer_layers: int = 2
    dropout: float = 0.0
    max_acceleration: float = 5.0
    max_steering: float = 0.6


@dataclass(slots=True)
class TrainConfig:
    """Training hyperparameters for the minimal reproducible experiment."""

    seed: int = 7
    train_size: int = 256
    val_size: int = 64
    batch_size: int = 16
    eval_batch_size: int = 32
    epochs: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    anchor_noise: float = 0.05
    detach_anchor_for_flow: bool = False
    flow_weight: float = 1.0
    anchor_classification_weight: float = 0.1
    diversity_weight: float = 0.02
    comfort_weight: float = 0.0
    red_light_weight: float = 0.0
    # Train safety on Flow-refined trajectories, while the planner retains a
    # hard rule check as a last line of defence.
    collision_weight: float = 0.25
    conflict_weight: float = 0.20
    safety_flow_steps: int = 4
    safety_distance: float = 2.2
    safety_selection_temperature: float = 0.7
    grad_clip: float = 5.0
    sample_steps: int = 8
    # Four default anchors correspond to proceed / yield / creep / stop.
    # Keeping all four through the first planning stage preserves coverage.
    top_k: int = 4
    planner_iters: int = 1
    resamples_per_anchor: int = 2
    device: str = "cpu"
    output_dir: str = "outputs/flow_toy"
    # Optional sidecar manifest.  ``None`` preserves the original ToyDataset
    # rule-demonstration training path byte-for-byte at the dataset interface.
    pseudo_gt_manifest: str | None = None
    pseudo_gt_selection: Literal[
        "best_quality", "all_accepted", "quality_weighted"
    ] = "best_quality"
    pseudo_gt_min_quality: float = 0.0
    pseudo_gt_allow_degraded: bool = False


@dataclass(slots=True)
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": asdict(self.data),
            "model": asdict(self.model),
            "train": asdict(self.train),
        }
