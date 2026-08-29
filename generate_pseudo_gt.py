"""Generate validated pseudo-GT records from repository-native toy scenes."""

from __future__ import annotations

import argparse
import json

from src.config import DataConfig
from src.data.toy_dataset import ToyDataset
from src.pseudo_gt.io import PseudoGTDatasetWriter, PseudoGTStudentDataset
from src.pseudo_gt.pipeline import PseudoGTGenerationPipeline
from src.pseudo_gt.scenario import CounterfactualEligibilityChecker
from src.pseudo_gt.teacher import CandidateGenerator, KinematicSearchTeacher
from src.pseudo_gt.validator import PseudoGTValidator, RewardAndConstraintSpec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate versioned pseudo-GT using a fixture kinematic teacher and "
            "an independent fixed-future validator."
        )
    )
    parser.add_argument("--output", default="outputs/pseudo_gt/train.jsonl")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--teacher-seed", type=int, default=17)
    parser.add_argument("--min-quality", type=float, default=0.20)
    parser.add_argument(
        "--high-interaction-policy",
        choices=("reject", "allow_with_flag"),
        default="reject",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--smoke-load",
        action="store_true",
        help="Load the emitted file through the existing six-tuple dataset protocol.",
    )
    parser.add_argument("--require-accepted", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.size <= 0:
        raise ValueError("size must be positive")
    if args.candidates <= 0:
        raise ValueError("candidates must be positive")
    if not 0.0 <= args.min_quality <= 1.0:
        raise ValueError("min-quality must be in [0,1]")

    data_config = DataConfig()
    dataset = ToyDataset(
        size=args.size,
        seed=args.seed,
        split=args.split,
        config=data_config,
    )
    teacher = KinematicSearchTeacher(
        dt=data_config.dt,
        wheelbase=data_config.wheelbase,
    )
    pipeline = PseudoGTGenerationPipeline(
        candidate_generator=CandidateGenerator(
            teacher=teacher,
            candidate_count=args.candidates,
            base_seed=args.teacher_seed,
        ),
        eligibility_checker=CounterfactualEligibilityChecker(
            high_interaction_policy=args.high_interaction_policy
        ),
        validator=PseudoGTValidator(
            spec=RewardAndConstraintSpec(min_quality_score=args.min_quality),
            dt=data_config.dt,
            reference_length=data_config.reference_length,
            wheelbase=data_config.wheelbase,
        ),
    )
    writer = PseudoGTDatasetWriter(args.output, overwrite=args.overwrite)
    summary = pipeline.run(dataset, writer)
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    print("Simulation mode: fixed_log_replay_nonreactive")
    print("Manifest:", args.output)

    if args.require_accepted and summary.trainable_scenes == 0:
        raise RuntimeError("no scene produced a non-degraded trainable pseudo-GT")
    if args.smoke_load:
        if args.split != "train":
            print("Smoke loader uses the emitted split directly; training expects train.")
        pseudo_dataset = PseudoGTStudentDataset(dataset, args.output)
        sample = pseudo_dataset[0]
        print(
            "Loaded six-tuple shapes:",
            [tuple(value.shape) for value in sample],
        )


if __name__ == "__main__":
    main()
