"""Evaluate a saved checkpoint and render one representative scene."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.toy_dataset import ToyDataset
from src.training.engine import evaluate_model, load_checkpoint, visualise_fixed_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/flow_toy/checkpoints/best.pt")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="outputs/evaluation.png")
    args = parser.parse_args()

    model, data_cfg, _, train_cfg, checkpoint = load_checkpoint(
        args.checkpoint, device=args.device
    )
    train_cfg.device = args.device
    dataset = ToyDataset(
        size=args.size,
        seed=train_cfg.seed,
        split="test",
        config=data_cfg,
    )
    metrics = evaluate_model(model, dataset, train_cfg, torch.device(args.device))
    print("Checkpoint epoch:", checkpoint["epoch"])
    for name, value in metrics.items():
        print(f"{name:>24s}: {value:.6f}")
    visualise_fixed_sample(
        model,
        dataset,
        train_cfg,
        torch.device(args.device),
        Path(args.output),
    )
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
