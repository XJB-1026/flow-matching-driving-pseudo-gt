import torch

from src.planning.bicycle_model import bicycle_model, controls_from_ego_future


def test_bicycle_rollout_and_inverse_are_consistent() -> None:
    torch.manual_seed(0)
    batch, steps = 2, 20
    controls = torch.zeros(batch, steps, 2)
    controls[..., 0] = torch.linspace(-0.2, 0.2, steps)
    controls[..., 1] = torch.linspace(-0.08, 0.08, steps)
    initial = torch.tensor(
        [[0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0]] * batch
    )
    future = bicycle_model(controls, initial)
    history = initial[:, None].repeat(1, 5, 1)
    recovered = controls_from_ego_future(history, future)
    assert torch.allclose(recovered, controls, atol=2e-4, rtol=2e-4)
