import pytest
import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel
from src.models.encoders import IntersectionInteractionEncoder
from src.models.interaction import INTERACTION_FEATURE_DIM


def test_intersection_attention_masks_padded_agents_and_keeps_map_context() -> None:
    torch.manual_seed(0)
    batch_size, agent_count, lane_count, hidden_dim, heads = 2, 3, 2, 32, 4
    encoder = IntersectionInteractionEncoder(hidden_dim=hidden_dim, heads=heads)
    ego = torch.randn(batch_size, hidden_dim)
    agents = torch.randn(batch_size, agent_count, hidden_dim)
    lanes = torch.randn(batch_size, lane_count, hidden_dim)
    interaction = torch.randn(batch_size, agent_count, INTERACTION_FEATURE_DIM)
    valid_agents = torch.tensor([[True, False, True], [False, False, False]])
    valid_map_tokens = torch.tensor([[True, False], [True, True]])

    context, weights = encoder(
        ego,
        agents,
        lanes,
        interaction,
        valid_agents,
        valid_map_tokens,
        return_attention=True,
    )

    assert context.shape == (batch_size, hidden_dim)
    assert weights is not None
    assert weights.shape == (batch_size, heads, 1, agent_count + lane_count)
    assert torch.isfinite(context).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
    assert torch.allclose(weights[0, :, :, 1], torch.zeros_like(weights[0, :, :, 1]))
    assert torch.allclose(
        weights[0, :, :, agent_count + 1],
        torch.zeros_like(weights[0, :, :, agent_count + 1]),
    )
    assert torch.allclose(
        weights[1, :, :, :agent_count],
        torch.zeros_like(weights[1, :, :, :agent_count]),
    )


def test_model_debug_tokens_expose_cross_attention() -> None:
    data_cfg = DataConfig()
    model_cfg = ModelConfig(
        hidden_dim=32,
        interaction_heads=4,
        transformer_heads=4,
        transformer_layers=1,
    )
    batch = next(iter(DataLoader(ToyDataset(size=4, config=data_cfg), batch_size=2)))
    ego, neighbors, map_lanes = batch[:3]
    model = DIPPModel(data_config=data_cfg, model_config=model_cfg)

    agent_map, agent_agent, tokens = model.encode_with_tokens(
        ego, neighbors, map_lanes
    )

    assert agent_map.shape == agent_agent.shape == (2, model_cfg.hidden_dim)
    assert tokens["agent_tokens"].shape == (2, data_cfg.num_neighbors, 32)
    assert tokens["map_tokens"].shape == (2, data_cfg.map_lanes, 32)
    assert tokens["attention_weights"].shape == (
        2,
        model_cfg.interaction_heads,
        1,
        data_cfg.num_neighbors + data_cfg.map_lanes,
    )


def test_model_masks_zero_padded_map_lanes() -> None:
    torch.manual_seed(1)
    data_cfg = DataConfig()
    model = DIPPModel(
        data_config=data_cfg,
        model_config=ModelConfig(hidden_dim=32, interaction_heads=4, transformer_layers=1),
    )
    ego = torch.randn(1, data_cfg.history_steps, data_cfg.state_dim)
    neighbors = torch.randn(
        1, data_cfg.num_neighbors, data_cfg.history_steps, data_cfg.state_dim
    )
    map_lanes = torch.randn(1, 2, data_cfg.map_points, data_cfg.map_feature_dim)
    map_lanes[:, 1] = 0.0

    _, _, tokens = model.encode_with_tokens(ego, neighbors, map_lanes)

    assert tokens["valid_map_tokens"].tolist() == [[True, False]]
    attention = tokens["attention_weights"]
    assert torch.allclose(
        attention[..., data_cfg.num_neighbors + 1],
        torch.zeros_like(attention[..., data_cfg.num_neighbors + 1]),
    )


def test_intersection_attention_validates_head_dimension() -> None:
    with pytest.raises(ValueError, match="divisible"):
        IntersectionInteractionEncoder(hidden_dim=30, heads=4)


def test_cross_attention_and_risk_embedding_receive_gradients() -> None:
    torch.manual_seed(2)
    encoder = IntersectionInteractionEncoder(hidden_dim=32, heads=4)
    context, _ = encoder(
        torch.randn(2, 32),
        torch.randn(2, 3, 32),
        torch.randn(2, 1, 32),
        torch.randn(2, 3, INTERACTION_FEATURE_DIM),
        torch.tensor([[True, True, False], [True, False, False]]),
    )
    context.square().mean().backward()

    risk_grad = encoder.risk_embedding[0].weight.grad
    attention_grad = encoder.cross_attention.in_proj_weight.grad
    assert risk_grad is not None and torch.isfinite(risk_grad).all()
    assert attention_grad is not None and torch.isfinite(attention_grad).all()
    assert risk_grad.norm() > 0
    assert attention_grad.norm() > 0
