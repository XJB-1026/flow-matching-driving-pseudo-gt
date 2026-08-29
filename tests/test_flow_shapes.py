import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel


def test_model_shapes_and_euler_sampling() -> None:
    data_cfg = DataConfig()
    model_cfg = ModelConfig(hidden_dim=32, transformer_heads=4, transformer_layers=1)
    batch = next(iter(DataLoader(ToyDataset(size=4, config=data_cfg), batch_size=2)))
    ego, neighbors, map_lanes = batch[:3]
    model = DIPPModel(data_config=data_cfg, model_config=model_cfg)
    agent_map, agent_agent, anchors, logits = model.flow_matching_condition(
        ego, neighbors, map_lanes
    )
    assert agent_map.shape == (2, model_cfg.hidden_dim)
    assert agent_agent.shape == (2, model_cfg.hidden_dim)
    assert anchors.shape == (
        2,
        model_cfg.flow_anchors,
        data_cfg.future_steps,
        2,
    )
    assert logits.shape == (2, model_cfg.flow_anchors)
    sampled = model.integrate_flow_controls(
        anchors, agent_map, agent_agent, steps=2
    )
    assert isinstance(sampled, torch.Tensor)
    assert sampled.shape == anchors.shape
