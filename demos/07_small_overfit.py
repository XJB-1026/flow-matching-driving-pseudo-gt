"""Lesson 7: overfit 12 samples to distinguish implementation bugs from generalisation."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DataConfig, ModelConfig, TrainConfig
from src.training.engine import train_project


def main() -> None:
    train_cfg = TrainConfig(
        train_size=12,
        val_size=12,
        batch_size=12,
        eval_batch_size=12,
        epochs=60,
        learning_rate=2e-3,
        output_dir="outputs/small_overfit",
        sample_steps=6,
        planner_iters=1,
        resamples_per_anchor=1,
    )
    _, history = train_project(
        data_config=DataConfig(),
        model_config=ModelConfig(hidden_dim=48, transformer_layers=1),
        train_config=train_cfg,
        visualize_every=10,
    )
    print("Initial training loss:", history[0]["loss"])
    print("Final training loss  :", history[-1]["loss"])
    print("The key question is whether the tiny training set can be fitted, not validation generalisation.")


if __name__ == "__main__":
    main()
