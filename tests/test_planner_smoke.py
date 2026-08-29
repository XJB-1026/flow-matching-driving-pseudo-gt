from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig
from src.data.toy_dataset import ToyDataset
from src.models.dipp_model import DIPPModel
from src.planning.flow_candidate_planner import FlowCandidatePlanner


def test_planner_returns_complete_result() -> None:
    data_cfg = DataConfig()
    model = DIPPModel(
        data_config=data_cfg,
        model_config=ModelConfig(hidden_dim=32, transformer_layers=1),
    )
    ego, neighbors, map_lanes, _, ref_line, _ = next(
        iter(DataLoader(ToyDataset(size=2, config=data_cfg), batch_size=2))
    )
    result = model.plan_with_flow_matching(
        ego,
        neighbors,
        map_lanes,
        ref_line,
        FlowCandidatePlanner(flow_steps=2, top_k=2, resamples_per_anchor=1),
    )
    assert result.trajectory.shape == (2, data_cfg.future_steps, 4)
    assert result.candidate_feasible.shape[0] == 2
    assert len(result.fallback_type) == 2
