"""Lesson 5: prove with numbers how Euler integration follows a vector field."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import torch

from src.visualization.plotting import plot_flow_error


def main() -> None:
    torch.manual_seed(3)
    x0 = torch.randn(1, 1, 30, 2)
    x1 = torch.randn(1, 1, 30, 2) * 0.25

    # For the linear rectified bridge, the ideal vector field is x1 - x0.
    ideal_velocity = x1 - x0
    state = x0.clone()
    steps = 8
    delta_t = 1.0 / steps
    errors = [float((state - x1).abs().mean())]
    for step in range(steps):
        state = state + ideal_velocity * delta_t
        error = float((state - x1).abs().mean())
        errors.append(error)
        print(f"step={step + 1:02d}, t={(step + 1) / steps:.3f}, mean_error={error:.8f}")

    print("Final maximum absolute error:", float((state - x1).abs().max()))
    print("Because the ideal velocity is constant, Euler reaches x1 exactly up to floating-point error.")
    output = Path("outputs/demo/05_euler_error.png")
    plot_flow_error(errors, output)
    print("Saved:", output)


if __name__ == "__main__":
    main()
