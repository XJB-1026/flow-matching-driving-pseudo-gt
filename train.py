"""Command-line entry point for training the complete educational project."""

from __future__ import annotations

import argparse

from src.config import DataConfig, ModelConfig, TrainConfig
from src.training.engine import count_parameters, train_project


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the toy Anchor + Flow Matching autonomous-driving model."
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-size", type=int, default=256)
    parser.add_argument("--val-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--interaction-heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--anchor-noise", type=float, default=0.05)
    parser.add_argument("--flow-weight", type=float, default=1.0)
    parser.add_argument("--diversity-weight", type=float, default=0.0)
    parser.add_argument("--comfort-weight", type=float, default=0.0)
    parser.add_argument("--red-light-weight", type=float, default=0.0)
    parser.add_argument("--collision-weight", type=float, default=0.25)
    parser.add_argument("--conflict-weight", type=float, default=0.20)
    parser.add_argument("--safety-flow-steps", type=int, default=4)
    parser.add_argument("--safety-distance", type=float, default=2.2)
    parser.add_argument("--safety-selection-temperature", type=float, default=0.7)
    parser.add_argument("--detach-anchor-for-flow", action="store_true")
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--planner-iters", type=int, default=1)
    parser.add_argument("--resamples-per-anchor", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="outputs/flow_toy")
    parser.add_argument("--visualize-every", type=int, default=1)
    parser.add_argument(
        "--pseudo-gt-manifest",
        default=None,
        help="Versioned JSONL pseudo-GT sidecar. Omit to keep original training.",
    )
    parser.add_argument(
        "--pseudo-gt-selection",
        choices=("best_quality", "all_accepted", "quality_weighted"),
        default="best_quality",
    )
    parser.add_argument("--pseudo-gt-min-quality", type=float, default=0.0)
    parser.add_argument(
        "--pseudo-gt-allow-degraded",
        action="store_true",
        help=(
            "Explicitly allow counterfactually degraded fixed-replay labels. "
            "Off by default."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0.0 <= args.pseudo_gt_min_quality <= 1.0:
        raise ValueError("--pseudo-gt-min-quality must be in [0,1]")
    data_config = DataConfig()
    model_config = ModelConfig(
        hidden_dim=args.hidden_dim,
        flow_anchors=args.anchors,
        interaction_heads=args.interaction_heads,
    )
    train_config = TrainConfig(
        seed=args.seed,
        train_size=args.train_size,
        val_size=args.val_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        anchor_noise=args.anchor_noise,
        detach_anchor_for_flow=args.detach_anchor_for_flow,
        flow_weight=args.flow_weight,
        diversity_weight=args.diversity_weight,
        comfort_weight=args.comfort_weight,
        red_light_weight=args.red_light_weight,
        collision_weight=args.collision_weight,
        conflict_weight=args.conflict_weight,
        safety_flow_steps=args.safety_flow_steps,
        safety_distance=args.safety_distance,
        safety_selection_temperature=args.safety_selection_temperature,
        sample_steps=args.sample_steps,
        top_k=args.top_k,
        planner_iters=args.planner_iters,
        resamples_per_anchor=args.resamples_per_anchor,
        device=args.device,
        output_dir=args.output_dir,
        pseudo_gt_manifest=args.pseudo_gt_manifest,
        pseudo_gt_selection=args.pseudo_gt_selection,
        pseudo_gt_min_quality=args.pseudo_gt_min_quality,
        pseudo_gt_allow_degraded=args.pseudo_gt_allow_degraded,
    )

    # Build once just to report model size before the actual trainer constructs it.
    from src.models.dipp_model import DIPPModel

    preview_model = DIPPModel(data_config=data_config, model_config=model_config)
    print("Model parameters:", count_parameters(preview_model))
    print("Output directory:", train_config.output_dir)
    train_project(
        data_config=data_config,
        model_config=model_config,
        train_config=train_config,
        visualize_every=args.visualize_every,
    )


if __name__ == "__main__":
    main()
