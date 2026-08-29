import torch

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.anchor_net import CONTROL_BEHAVIOR_NAMES, ControlAnchorNet
from src.models.dipp_model import DIPPModel
from src.models.interaction import NeighborFuturePrediction, predict_neighbor_futures
from src.planning.rules import dynamic_collision_and_conflict_cost


def _prediction(points: torch.Tensor) -> NeighborFuturePrediction:
    """Wrap [T,2] points as one valid agent / one future mode."""

    return NeighborFuturePrediction(
        trajectories=points.view(1, 1, 1, points.shape[0], 2),
        mode_probabilities=torch.ones(1, 1, 1),
        valid_agents=torch.ones(1, 1, dtype=torch.bool),
        valid_modes=torch.ones(1, 1, 1, dtype=torch.bool),
        mode_names=("test",),
    )


def test_continue_mode_matches_toy_constant_velocity_oracle() -> None:
    dataset = ToyDataset(size=16, seed=7, config=DataConfig())
    for index in range(len(dataset)):
        _, neighbors, _, neighbor_future, _, _ = dataset[index]
        if abs(neighbors).sum() > 1e-6:
            break
    else:  # pragma: no cover - deterministic data always produces one agent
        raise AssertionError("expected at least one occupied toy scene")

    prediction = predict_neighbor_futures(
        torch.from_numpy(neighbors).unsqueeze(0), neighbor_future.shape[1]
    )
    expected = torch.from_numpy(neighbor_future[..., :2]).unsqueeze(0)
    assert torch.allclose(prediction.trajectories[:, :, 0], expected, atol=1e-5)


def test_same_place_at_different_times_is_not_a_conflict() -> None:
    ego = torch.tensor([[[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]]])
    zones = torch.tensor([[[1.0, 0.0, 0.25]]])

    simultaneous = _prediction(torch.tensor([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]]))
    delayed = _prediction(torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]))

    unsafe = dynamic_collision_and_conflict_cost(
        ego, simultaneous, zones, safety_radius=0.5
    )
    safe = dynamic_collision_and_conflict_cost(
        ego, delayed, zones, safety_radius=0.5
    )

    assert not unsafe.feasible.item()
    assert unsafe.collision_cost.item() > 0.0
    assert safe.feasible.item()
    assert safe.collision_cost.item() == 0.0
    assert safe.max_conflict_overlap.item() < 0.18


def test_behavior_hint_is_not_present_in_model_map_input() -> None:
    dataset = ToyDataset(size=16, seed=11, config=DataConfig())
    # Index 6 used to carry the future-derived behaviour label.  It must remain
    # zero even for scenes whose diagnostic behaviour is yield/stop/creep.
    for index in range(len(dataset)):
        _, _, map_lanes, _, _, _ = dataset[index]
        assert (map_lanes[..., 6] == 0.0).all()


def test_anchor_initialisation_covers_four_interaction_strategies() -> None:
    prototype = ControlAnchorNet._initial_prototypes(anchor_count=4, future_steps=20)
    means = prototype[..., 0].mean(dim=1)
    assert CONTROL_BEHAVIOR_NAMES == ("proceed", "yield", "creep", "stop")
    assert means[0] > means[1] > means[2] > means[3]


def test_dynamic_safety_cost_is_differentiable() -> None:
    ego = torch.tensor(
        [[[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]]], requires_grad=True
    )
    risk = dynamic_collision_and_conflict_cost(
        ego,
        _prediction(torch.tensor([[1.0, -1.0], [1.3, 0.0], [1.0, 1.0]])),
        torch.tensor([[[1.0, 0.0, 0.25]]]),
        safety_radius=0.5,
    )
    (risk.collision_cost + risk.conflict_cost).sum().backward()
    assert ego.grad is not None
    assert torch.isfinite(ego.grad).all()
    assert ego.grad.norm() > 0


def test_map_encoder_ignores_reserved_behavior_hint() -> None:
    torch.manual_seed(3)
    cfg = DataConfig()
    model = DIPPModel(
        data_config=cfg,
        model_config=ModelConfig(hidden_dim=32, transformer_layers=1),
    ).eval()
    ego, neighbors, map_lanes, _, _, _ = ToyDataset(size=1, config=cfg)[0]
    ego = torch.from_numpy(ego).unsqueeze(0)
    neighbors = torch.from_numpy(neighbors).unsqueeze(0)
    clean_map = torch.from_numpy(map_lanes).unsqueeze(0)
    poisoned_map = clean_map.clone()
    poisoned_map[..., 6] = 99.0
    with torch.no_grad():
        clean_features = model.flow_matching_condition(ego, neighbors, clean_map)
        poisoned_features = model.flow_matching_condition(ego, neighbors, poisoned_map)
    for clean, poisoned in zip(clean_features, poisoned_features):
        assert torch.allclose(clean, poisoned)
