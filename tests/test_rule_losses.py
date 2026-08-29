import torch

from src.planning.rules import red_light_violation_loss, safe_distance_loss


def test_red_light_rule_value_and_gradient() -> None:
    stop_line = torch.tensor([10.0])
    red = torch.tensor([True])
    safe = torch.tensor([[8.0]], requires_grad=True)
    violation = torch.tensor([[12.0]], requires_grad=True)
    safe_loss = red_light_violation_loss(safe, stop_line, red).sum()
    violation_loss = red_light_violation_loss(violation, stop_line, red).sum()
    violation_loss.backward()
    assert safe_loss.item() == 0.0
    assert violation_loss.item() == 4.0
    assert violation.grad is not None
    assert violation.grad.item() == 4.0


def test_safe_distance_rule() -> None:
    distance = torch.tensor([8.0, 4.0])
    penalty = safe_distance_loss(distance, 5.0)
    assert torch.allclose(penalty, torch.tensor([0.0, 1.0]))
