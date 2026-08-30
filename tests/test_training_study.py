from __future__ import annotations

import pytest

from run_training_study import (
    directional_improvement,
    relative_improvement_percent,
    select_latest_champion,
)


def test_directional_improvement_respects_metric_direction() -> None:
    assert directional_improvement(2.0, 1.5, lower_is_better=True) == 0.5
    assert directional_improvement(0.6, 0.75, lower_is_better=False) == pytest.approx(
        0.15
    )
    assert relative_improvement_percent(2.0, 1.5, lower_is_better=True) == 25.0
    assert relative_improvement_percent(0.0, 0.0, lower_is_better=True) is None


def test_latest_champion_uses_hard_safety_first() -> None:
    common = {
        "emergency_stop_rate": 0.1,
        "mean_collision_cost": 0.1,
        "mean_conflict_cost": 0.1,
        "mean_red_light_cost": 0.1,
        "final_ade": 1.0,
    }
    records = [
        {
            "variant": "latest",
            "seed": 7,
            "metrics": {**common, "oracle_selected_unsafe_rate": 0.1},
        },
        {
            "variant": "latest",
            "seed": 17,
            "metrics": {
                **common,
                "oracle_selected_unsafe_rate": 0.0,
                "final_ade": 3.0,
            },
        },
        {
            "variant": "baseline",
            "seed": 27,
            "metrics": {**common, "oracle_selected_unsafe_rate": 0.0},
        },
    ]
    champion = select_latest_champion(records)
    assert champion["seed"] == 17


def test_latest_champion_requires_latest_record() -> None:
    with pytest.raises(ValueError, match="no latest"):
        select_latest_champion([])
