"""Lesson 6: unit-test the red-light ReLU rule and its gradient."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.planning.rules import red_light_violation_loss, safe_distance_loss


def main() -> None:
    stop_line = torch.tensor([10.0])
    red = torch.tensor([True])

    safe_x = torch.tensor([[2.0, 5.0, 8.0]], requires_grad=True)
    violating_x = torch.tensor([[2.0, 10.0, 12.0]], requires_grad=True)
    safe_loss = red_light_violation_loss(safe_x, stop_line, red).sum()
    violating_loss = red_light_violation_loss(violating_x, stop_line, red).sum()
    violating_loss.backward()

    print("Safe trajectory loss      :", safe_loss.detach().item())
    print("Violating trajectory loss :", violating_loss.detach().item())
    print("Gradient on violating x   :", violating_x.grad.tolist())
    assert safe_loss.detach().item() == 0.0
    assert violating_loss.detach().item() > 0.0
    assert violating_x.grad is not None and float(violating_x.grad[0, -1]) > 0.0

    actual_distance = torch.tensor([8.0, 4.0, 2.0])
    print("Safe-distance penalties   :", safe_distance_loss(actual_distance, 5.0).tolist())
    print("Result: safe samples are unpenalised; violations receive positive loss and gradient.")


if __name__ == "__main__":
    main()
