"""Evaluate two saved runs and draw a compact safety-loss ablation summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.toy_dataset import ToyDataset
from src.training.engine import evaluate_model, load_checkpoint, set_seed


METRICS = (
    ("final_ade", "final ADE / m"),
    ("flow_feasible_rate", "candidate feasible rate"),
    ("mean_collision_cost", "mean collision cost"),
    ("mean_conflict_cost", "mean conflict cost"),
    ("mean_red_light_cost", "mean red-light cost"),
    ("emergency_stop_rate", "emergency-stop rate"),
)


def _evaluate(path: str, *, size: int, device: str) -> dict[str, float]:
    model, data_cfg, _, train_cfg, checkpoint = load_checkpoint(path, device=device)
    train_cfg.device = device
    # Makes the comparison reproducible even if a checkpoint used local
    # planner resampling during its original run.
    set_seed(train_cfg.seed)
    dataset = ToyDataset(
        size=size,
        seed=train_cfg.seed,
        split="test",
        config=data_cfg,
    )
    metrics = evaluate_model(model, dataset, train_cfg, torch.device(device))
    return {
        "checkpoint": path,
        "epoch": float(checkpoint["epoch"]),
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-safety", required=True)
    parser.add_argument("--with-safety", required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="outputs/safety_ablation")
    args = parser.parse_args()

    records = {
        "without_safety_loss": _evaluate(
            args.without_safety, size=args.size, device=args.device
        ),
        "ranked_safety_loss": _evaluate(
            args.with_safety, size=args.size, device=args.device
        ),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels = ("without\nsafety loss", "ranked\nsafety loss")
    colours = ("#9aa5b1", "#2ca02c")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for axis, (key, title) in zip(axes.flat, METRICS):
        values = [records[name][key] for name in records]
        bars = axis.bar(labels, values, color=colours)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("Matched safety-loss ablation (same seed/data/model budget)")
    fig.tight_layout()
    fig.savefig(output_dir / "safety_ablation.png", dpi=170)
    plt.close(fig)
    print(json.dumps(records, ensure_ascii=False, indent=2))
    print("Saved:", output_dir / "safety_ablation.png")


if __name__ == "__main__":
    main()
