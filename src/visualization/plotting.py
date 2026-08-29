"""Matplotlib visualisations for understanding every stage of the pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def plot_scene(sample: tuple, output_path: str | Path, *, title: str = "Toy driving scene") -> None:
    ego, neighbors, map_lanes, neighbor_future, ref_line, gt_future = sample
    ego = _to_numpy(ego)
    neighbors = _to_numpy(neighbors)
    ref_line = _to_numpy(ref_line)
    gt = _to_numpy(gt_future)[0]
    neighbor_future = _to_numpy(neighbor_future)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(ref_line[:, 0], ref_line[:, 1], linestyle="--", linewidth=1.5, label="reference line")
    lane_width = float(_to_numpy(map_lanes)[0, 0, 4])
    headings = ref_line[:, 2]
    left = ref_line[:, :2].copy()
    right = ref_line[:, :2].copy()
    left[:, 0] -= lane_width / 2.0 * np.sin(headings)
    left[:, 1] += lane_width / 2.0 * np.cos(headings)
    right[:, 0] += lane_width / 2.0 * np.sin(headings)
    right[:, 1] -= lane_width / 2.0 * np.cos(headings)
    ax.plot(left[:, 0], left[:, 1], linewidth=0.8)
    ax.plot(right[:, 0], right[:, 1], linewidth=0.8)

    ax.plot(ego[:, 0], ego[:, 1], marker="o", markersize=2, label="ego history")
    ax.plot(gt[:, 0], gt[:, 1], linewidth=2.5, label="ego GT future")
    for index, history in enumerate(neighbors):
        if np.abs(history).sum() < 1e-6:
            continue
        ax.plot(history[:, 0], history[:, 1], marker=".", label=f"neighbor {index} history")
        ax.plot(neighbor_future[index, :, 0], neighbor_future[index, :, 1], linestyle=":")

    stop_line = float(_to_numpy(map_lanes)[0, 0, 8] * 35.0)
    red = bool(_to_numpy(map_lanes)[0, 0, 7] > 0.5)
    ax.axvline(stop_line, linestyle="--", linewidth=1.2, label=f"stop line ({'red' if red else 'green'})")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_candidates(
    *,
    ref_line,
    gt,
    candidate_trajectories,
    selected,
    neighbors,
    feasible,
    scores=None,
    output_path: str | Path,
    title: str = "Flow candidates and selected trajectory",
) -> None:
    ref_line = _to_numpy(ref_line)
    gt = _to_numpy(gt)
    candidates = _to_numpy(candidate_trajectories)
    selected = _to_numpy(selected)
    neighbors = _to_numpy(neighbors)
    feasible = _to_numpy(feasible).astype(bool)
    scores_np = None if scores is None else _to_numpy(scores)

    if ref_line.ndim == 3:
        ref_line = ref_line[0]
    if gt.ndim == 3:
        gt = gt[0]
    if candidates.ndim == 4:
        candidates = candidates[0]
    if selected.ndim == 3:
        selected = selected[0]
    if neighbors.ndim == 4:
        neighbors = neighbors[0]
    if feasible.ndim == 2:
        feasible = feasible[0]
    if scores_np is not None and scores_np.ndim == 2:
        scores_np = scores_np[0]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(ref_line[:, 0], ref_line[:, 1], linestyle="--", linewidth=1.2, label="reference")
    for index, trajectory in enumerate(candidates):
        label = None
        if index == 0:
            label = "feasible candidate" if feasible[index] else "rejected candidate"
        linewidth = 1.5 if feasible[index] else 0.8
        alpha = 0.85 if feasible[index] else 0.45
        ax.plot(trajectory[:, 0], trajectory[:, 1], linewidth=linewidth, alpha=alpha, label=label)
        if scores_np is not None:
            ax.text(trajectory[-1, 0], trajectory[-1, 1], f"{scores_np[index]:.2f}", fontsize=6)
    for history in neighbors:
        if np.abs(history).sum() > 1e-6:
            ax.plot(history[:, 0], history[:, 1], linestyle=":", linewidth=1.0)
    ax.plot(gt[:, 0], gt[:, 1], linewidth=2.5, label="ground truth")
    ax.plot(selected[:, 0], selected[:, 1], linewidth=2.8, label="selected")
    ax.set_title(title)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_intersection_decision(
    *,
    ref_line,
    gt,
    candidate_trajectories,
    selected,
    neighbors,
    neighbor_prediction,
    conflict_zones,
    feasible,
    behavior_names,
    selected_behavior: str,
    attention_weights,
    timewise_min_distance,
    output_path: str | Path,
    scores=None,
    title: str = "Intersection conflict decision",
) -> None:
    """Render spatial, attention, and same-time safety evidence together.

    This is a diagnostic visualisation rather than a proof of causal attention:
    it pairs token weights with the predicted future envelope and the selected
    trajectory's *time-aligned* nearest-agent distance.
    """

    ref_line = _to_numpy(ref_line)
    gt = _to_numpy(gt)
    candidates = _to_numpy(candidate_trajectories)
    selected = _to_numpy(selected)
    neighbors = _to_numpy(neighbors)
    neighbor_prediction = _to_numpy(neighbor_prediction)
    zones = _to_numpy(conflict_zones)
    feasible = _to_numpy(feasible).astype(bool)
    attention = _to_numpy(attention_weights)
    distance_by_candidate = _to_numpy(timewise_min_distance)
    scores_np = None if scores is None else _to_numpy(scores)

    if ref_line.ndim == 3:
        ref_line = ref_line[0]
    if gt.ndim == 3:
        gt = gt[0]
    if candidates.ndim == 4:
        candidates = candidates[0]
    if selected.ndim == 3:
        selected = selected[0]
    if neighbors.ndim == 4:
        neighbors = neighbors[0]
    if neighbor_prediction.ndim == 5:
        neighbor_prediction = neighbor_prediction[0]
    if zones.ndim == 3:
        zones = zones[0]
    if feasible.ndim == 2:
        feasible = feasible[0]
    if attention.ndim == 4:
        attention = attention[0]
    if distance_by_candidate.ndim == 3:
        distance_by_candidate = distance_by_candidate[0]
    if scores_np is not None and scores_np.ndim == 2:
        scores_np = scores_np[0]

    fig, (ax_map, ax_attention, ax_distance) = plt.subplots(
        1,
        3,
        figsize=(16, 5.5),
        gridspec_kw={"width_ratios": (2.2, 1.0, 1.15)},
    )
    ax_map.plot(
        ref_line[:, 0], ref_line[:, 1], "--", color="tab:blue", linewidth=1.3,
        label="ego reference",
    )
    for zone_index, zone in enumerate(zones):
        ax_map.add_patch(
            Circle(
                zone[:2], zone[2], color="tab:red", alpha=0.12,
                label="conflict zone" if zone_index == 0 else None,
            )
        )
        ax_map.plot(zone[0], zone[1], marker="x", color="tab:red", markersize=5)

    strategy_colors = {
        "proceed": "#2ca02c",
        "yield": "#ff7f0e",
        "creep": "#9467bd",
        "stop": "#d62728",
    }
    shown_strategies: set[str] = set()
    for index, trajectory in enumerate(candidates):
        strategy = behavior_names[index] if index < len(behavior_names) else f"candidate {index}"
        color = strategy_colors.get(strategy, "#7f7f7f")
        label = None
        if strategy not in shown_strategies:
            label = f"{strategy} ({'feasible' if feasible[index] else 'rejected'})"
            shown_strategies.add(strategy)
        ax_map.plot(
            trajectory[:, 0], trajectory[:, 1],
            color=color,
            linewidth=1.7 if feasible[index] else 0.9,
            linestyle="-" if feasible[index] else "--",
            alpha=0.9 if feasible[index] else 0.45,
            label=label,
        )
        if scores_np is not None:
            ax_map.text(
                trajectory[-1, 0], trajectory[-1, 1], f"{scores_np[index]:.1f}",
                fontsize=6, color=color,
            )

    agent_colors = ("tab:red", "tab:purple", "tab:cyan", "tab:brown")
    mode_styles = (":", "--", "-.")
    for agent_index, history in enumerate(neighbors):
        if np.abs(history).sum() <= 1e-6:
            continue
        color = agent_colors[agent_index % len(agent_colors)]
        ax_map.plot(
            history[:, 0], history[:, 1], ":", color=color, linewidth=1.4,
            label=f"agent {agent_index} history",
        )
        for mode_index, future in enumerate(neighbor_prediction[agent_index]):
            if np.abs(future).sum() <= 1e-6:
                continue
            ax_map.plot(
                future[:, 0], future[:, 1],
                linestyle=mode_styles[mode_index % len(mode_styles)], color=color,
                linewidth=1.0, alpha=0.72,
                label=(
                    f"agent {agent_index} future modes"
                    if mode_index == 0
                    else None
                ),
            )
    ax_map.plot(gt[:, 0], gt[:, 1], color="black", linewidth=2.2, label="ego GT")
    ax_map.plot(
        selected[:, 0], selected[:, 1], color="#ff8c00", linewidth=3.0,
        label=f"selected: {selected_behavior}",
    )
    ax_map.set_title(title)
    ax_map.set_xlabel("x / m")
    ax_map.set_ylabel("y / m")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.grid(True, alpha=0.25)
    ax_map.legend(fontsize=7, loc="best")

    # [heads, 1, tokens] -> a readable head-mean token diagnostic.
    token_attention = attention.mean(axis=(0, 1))
    agent_count = neighbors.shape[0]
    token_labels = [f"agent {index}" for index in range(agent_count)]
    default_lane_names = ("ego route", "cross corridor", "adjacent lane")
    token_labels.extend(
        default_lane_names[index]
        if index < len(default_lane_names)
        else f"lane {index}"
        for index in range(len(token_attention) - agent_count)
    )
    order = np.arange(len(token_attention))
    ax_attention.barh(order, token_attention, color="#4c78a8")
    ax_attention.set_yticks(order, token_labels, fontsize=8)
    ax_attention.invert_yaxis()
    ax_attention.set_xlabel("mean attention")
    ax_attention.set_title("Ego-query attention")
    ax_attention.grid(axis="x", alpha=0.25)

    selected_index = np.linalg.norm(
        candidates[:, :, :2] - selected[None, :, :2], axis=-1
    ).mean(axis=-1).argmin()
    selected_distance = distance_by_candidate[selected_index]
    time = np.arange(len(selected_distance)) * 0.1
    finite = np.isfinite(selected_distance)
    ax_distance.plot(
        time[finite], selected_distance[finite], color="#ff8c00", linewidth=2.2,
        label="selected nearest agent",
    )
    ax_distance.axhline(2.2, color="tab:red", linestyle="--", linewidth=1.2, label="safety radius")
    ax_distance.set_xlabel("prediction time / s")
    ax_distance.set_ylabel("same-time distance / m")
    ax_distance.set_title("Time-aligned safety")
    ax_distance.grid(True, alpha=0.25)
    ax_distance.legend(fontsize=7)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def plot_control_sequences(
    control_sets: Iterable[tuple[str, torch.Tensor | np.ndarray]],
    output_path: str | Path,
    *,
    dt: float = 0.1,
    title: str = "Control sequences",
) -> None:
    control_sets = list(control_sets)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for label, controls in control_sets:
        array = _to_numpy(controls)
        if array.ndim == 3:
            array = array[0]
        time = np.arange(array.shape[0]) * dt
        axes[0].plot(time, array[:, 0], label=label)
        axes[1].plot(time, array[:, 1], label=label)
    axes[0].set_ylabel("acceleration")
    axes[1].set_ylabel("steering")
    axes[1].set_xlabel("time / s")
    axes[0].grid(True, alpha=0.25)
    axes[1].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[0].set_title(title)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_flow_error(errors: list[float], output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(errors)), errors, marker="o")
    ax.set_xlabel("Euler integration step")
    ax.set_ylabel("mean control error")
    ax.set_title("Distance to target during vector-field integration")
    ax.grid(True, alpha=0.25)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_training_curves(history: list[dict[str, float]], output_path: str | Path) -> None:
    if not history:
        raise ValueError("history cannot be empty")
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    loss_keys = ["loss", "anchor_loss", "flow_loss"]
    loss_keys.extend(
        key for key in ("collision_loss", "conflict_loss") if key in history[0]
    )
    for key in loss_keys:
        axes[0].plot(epochs, [row[key] for row in history], label=key)
    for key in ("min_candidate_ade", "final_ade"):
        axes[1].plot(epochs, [row[key] for row in history], label=key)
    axes[0].set_ylabel("loss")
    axes[1].set_ylabel("ADE / m")
    axes[1].set_xlabel("epoch")
    axes[0].grid(True, alpha=0.25)
    axes[1].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
