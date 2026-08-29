"""Lesson 1: inspect exactly what one dataset sample contains."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from src.config import DataConfig
from src.data.toy_dataset import ToyDataset
from src.visualization.plotting import plot_scene


def main() -> None:
    dataset = ToyDataset(size=8, split="train", config=DataConfig())
    sample = dataset[0]
    description = dataset.describe(0)
    names = (
        "ego",
        "neighbors",
        "map_lanes",
        "neighbor_future",
        "ref_line",
        "gt_future",
    )
    print("Scenario:", description)
    for name, value in zip(names, sample):
        print(f"{name:16s}: shape={value.shape}, dtype={value.dtype}")
    print("Map feature order:", ToyDataset.MAP_FEATURE_NAMES)

    output = Path("outputs/demo/01_scene.png")
    plot_scene(sample, output, title=f"{description.route_name} / {description.behavior_name}")
    print("Saved scene visualization:", output)


if __name__ == "__main__":
    main()
