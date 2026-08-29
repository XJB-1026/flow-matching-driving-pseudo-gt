from src.config import DataConfig
from src.data.toy_dataset import ToyDataset


def test_dataset_shapes_and_determinism() -> None:
    cfg = DataConfig()
    dataset = ToyDataset(size=3, seed=11, split="train", config=cfg)
    first = dataset[0]
    second = dataset[0]
    assert first[0].shape == (cfg.history_steps, cfg.state_dim)
    assert first[1].shape == (cfg.num_neighbors, cfg.history_steps, cfg.state_dim)
    assert first[2].shape == (cfg.map_lanes, cfg.map_points, cfg.map_feature_dim)
    assert first[3].shape == (cfg.num_neighbors, cfg.future_steps, 4)
    assert first[4].shape == (cfg.map_points, 3)
    assert first[5].shape == (1, cfg.future_steps, 4)
    for left, right in zip(first, second):
        assert (left == right).all()
