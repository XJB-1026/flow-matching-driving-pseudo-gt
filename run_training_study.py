"""Train a matched multi-seed safety ablation and publish compact artifacts.

The baseline and latest recipe share data, seeds, architecture, optimizer and
planner budget.  Only the collision/conflict training weights differ.  This
keeps the comparison interpretable and avoids using pseudo-GT against the rule
trajectory ADE evaluator, which would be an invalid label-space comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.toy_dataset import ToyDataset
from src.training.engine import (
    evaluate_model,
    load_checkpoint,
    set_seed,
    train_project,
    visualise_fixed_sample,
)


VARIANTS: dict[str, dict[str, float]] = {
    "baseline": {"collision_weight": 0.0, "conflict_weight": 0.0},
    "latest": {"collision_weight": 0.25, "conflict_weight": 0.20},
}

METRIC_SPECS: tuple[tuple[str, str, bool, bool], ...] = (
    ("final_ade", "Final ADE / m", True, False),
    ("flow_feasible_rate", "Candidate feasible rate", False, True),
    ("mean_collision_cost", "Mean collision cost", True, False),
    ("mean_conflict_cost", "Mean conflict cost", True, False),
    ("mean_red_light_cost", "Mean red-light cost", True, False),
    ("emergency_stop_rate", "Emergency-stop rate", True, True),
    ("min_candidate_ade", "Min-candidate ADE / m", True, False),
    ("oracle_selected_unsafe_rate", "Oracle selected-unsafe rate", True, True),
)

TRAINING_PLOT_METRICS: tuple[tuple[str, str, bool], ...] = (
    ("final_ade", "Validation final ADE / m", False),
    ("flow_feasible_rate", "Validation feasible rate", True),
    ("mean_collision_cost", "Validation collision cost", False),
    ("min_candidate_ade", "Validation min-candidate ADE / m", False),
)


def directional_improvement(
    baseline: float,
    latest: float,
    *,
    lower_is_better: bool,
) -> float:
    """Return a positive value when the latest value is better."""

    return baseline - latest if lower_is_better else latest - baseline


def relative_improvement_percent(
    baseline: float,
    latest: float,
    *,
    lower_is_better: bool,
) -> float | None:
    if math.isclose(baseline, 0.0, abs_tol=1e-12):
        return None
    return 100.0 * directional_improvement(
        baseline,
        latest,
        lower_is_better=lower_is_better,
    ) / abs(baseline)


def select_latest_champion(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Select a latest-recipe run with hard-safety-first lexicographic ranking."""

    candidates = [record for record in records if record["variant"] == "latest"]
    if not candidates:
        raise ValueError("no latest records were provided")
    return min(
        candidates,
        key=lambda record: (
            record["metrics"]["oracle_selected_unsafe_rate"],
            record["metrics"]["emergency_stop_rate"],
            record["metrics"]["mean_collision_cost"],
            record["metrics"]["mean_conflict_cost"],
            record["metrics"]["mean_red_light_cost"],
            record["metrics"]["final_ade"],
        ),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train matched baseline/latest Flow Matching models, evaluate them "
            "on one fixed test set, and generate publication-ready artifacts."
        )
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--val-size", type=int, default=128)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--test-seed", type=int, default=20260830)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--latest-collision-weight", type=float, default=0.25)
    parser.add_argument("--latest-conflict-weight", type=float, default=0.20)
    parser.add_argument("--latest-red-light-weight", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visualize-every", type=int, default=5)
    parser.add_argument(
        "--output-dir", default="outputs/studies/safety_multiseed_v1"
    )
    parser.add_argument("--artifact-dir", default="artifacts/latest")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse a completed run when its metrics.csv and best.pt exist.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be unique")
    if not args.seeds:
        raise ValueError("at least one training seed is required")
    for name in ("epochs", "train_size", "val_size", "test_size", "batch_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in (
        "latest_collision_weight",
        "latest_conflict_weight",
        "latest_red_light_weight",
    ):
        if getattr(args, name) < 0.0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false. "
            "Create the D-drive GPU environment with scripts/setup_conda_gpu.ps1."
        )


def _git_metadata() -> dict[str, Any]:
    def run(*arguments: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *arguments],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty_at_start": bool(status) if status is not None else None,
    }


def _environment_metadata(device: str) -> dict[str, Any]:
    cuda_device = None
    if device.startswith("cuda") and torch.cuda.is_available():
        cuda_device = torch.cuda.get_device_name(torch.device(device))
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": device,
        "device_name": cuda_device,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _train_config(
    args: argparse.Namespace,
    *,
    seed: int,
    variant: str,
    output_dir: Path,
) -> TrainConfig:
    weights = (
        VARIANTS["baseline"]
        if variant == "baseline"
        else {
            "collision_weight": args.latest_collision_weight,
            "conflict_weight": args.latest_conflict_weight,
        }
    )
    return TrainConfig(
        seed=seed,
        train_size=args.train_size,
        val_size=args.val_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        diversity_weight=0.02,
        red_light_weight=(
            args.latest_red_light_weight if variant == "latest" else 0.0
        ),
        collision_weight=weights["collision_weight"],
        conflict_weight=weights["conflict_weight"],
        safety_flow_steps=4,
        sample_steps=8,
        top_k=4,
        planner_iters=1,
        resamples_per_anchor=1,
        device=args.device,
        output_dir=str(output_dir),
    )


def _read_history(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def _train_or_reuse(
    args: argparse.Namespace,
    *,
    data_config: DataConfig,
    model_config: ModelConfig,
    seed: int,
    variant: str,
    run_dir: Path,
) -> list[dict[str, float]]:
    metrics_path = run_dir / "metrics.csv"
    best_path = run_dir / "checkpoints" / "best.pt"
    if args.reuse_existing and metrics_path.exists() and best_path.exists():
        history = _read_history(metrics_path)
        if history and int(history[-1]["epoch"]) == args.epochs:
            print(f"Reusing completed run: {run_dir}")
            return history
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"run directory already contains data: {run_dir}. "
            "Use --reuse-existing or choose another --output-dir."
        )

    config = _train_config(
        args,
        seed=seed,
        variant=variant,
        output_dir=run_dir,
    )
    print(f"\n=== Training {variant}, seed={seed} ===")
    model, history = train_project(
        data_config=data_config,
        model_config=model_config,
        train_config=config,
        visualize_every=args.visualize_every,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return history


def _evaluate_run(
    args: argparse.Namespace,
    *,
    seed: int,
    variant: str,
    run_dir: Path,
) -> dict[str, Any]:
    checkpoint_path = run_dir / "checkpoints" / "best.pt"
    model, data_config, _, train_config, checkpoint = load_checkpoint(
        checkpoint_path,
        device=args.device,
    )
    train_config.device = args.device
    test_set = ToyDataset(
        size=args.test_size,
        seed=args.test_seed,
        split="test",
        config=data_config,
    )
    set_seed(args.test_seed)
    metrics = evaluate_model(
        model,
        test_set,
        train_config,
        torch.device(args.device),
    )
    set_seed(args.test_seed)
    scene_path = run_dir / "test_scene.png"
    visualise_fixed_sample(
        model,
        test_set,
        train_config,
        torch.device(args.device),
        scene_path,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "variant": variant,
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "metrics": metrics,
        "scene": str(scene_path),
        "intersection_scene": str(
            scene_path.with_name(f"{scene_path.stem}_intersection.png")
        ),
    }


def _paired_ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    # Student-t critical values for two-sided 95% confidence intervals.
    critical = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
    }.get(len(values), 1.96)
    return critical * stdev(values) / math.sqrt(len(values))


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant_seed = {
        (record["variant"], int(record["seed"])): record for record in records
    }
    seeds = sorted({int(record["seed"]) for record in records})
    summary: dict[str, Any] = {"seed_count": len(seeds), "metrics": {}}
    for key, label, lower_is_better, is_rate in METRIC_SPECS:
        baseline = [
            by_variant_seed[("baseline", seed)]["metrics"][key] for seed in seeds
        ]
        latest = [
            by_variant_seed[("latest", seed)]["metrics"][key] for seed in seeds
        ]
        baseline_mean = mean(baseline)
        latest_mean = mean(latest)
        improvements = [
            directional_improvement(
                before,
                after,
                lower_is_better=lower_is_better,
            )
            for before, after in zip(baseline, latest)
        ]
        summary["metrics"][key] = {
            "label": label,
            "lower_is_better": lower_is_better,
            "is_rate": is_rate,
            "baseline_mean": baseline_mean,
            "baseline_std": stdev(baseline) if len(baseline) > 1 else 0.0,
            "latest_mean": latest_mean,
            "latest_std": stdev(latest) if len(latest) > 1 else 0.0,
            "latest_minus_baseline": latest_mean - baseline_mean,
            "directional_improvement": mean(improvements),
            "directional_improvement_ci95": _paired_ci95(improvements),
            "relative_improvement_percent": relative_improvement_percent(
                baseline_mean,
                latest_mean,
                lower_is_better=lower_is_better,
            ),
        }
    return summary


def _write_records_csv(records: list[dict[str, Any]], path: Path) -> None:
    metric_names = [spec[0] for spec in METRIC_SPECS]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["variant", "seed", "checkpoint_epoch", *metric_names],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "variant": record["variant"],
                    "seed": record["seed"],
                    "checkpoint_epoch": record["checkpoint_epoch"],
                    **{
                        name: record["metrics"][name]
                        for name in metric_names
                    },
                }
            )


def _plot_metric_comparison(
    summary: dict[str, Any],
    path: Path,
    *,
    title: str | None = None,
    variant_labels: tuple[str, str] = ("baseline", "latest"),
) -> None:
    colours = ("#8795a1", "#0072B2")
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.5))
    for axis, (key, label, _, is_rate) in zip(axes.flat, METRIC_SPECS):
        metric = summary["metrics"][key]
        values = np.array([metric["baseline_mean"], metric["latest_mean"]])
        errors = np.array([metric["baseline_std"], metric["latest_std"]])
        if is_rate:
            values = values * 100.0
            errors = errors * 100.0
        bars = axis.bar(
            list(variant_labels),
            values,
            yerr=errors,
            capsize=4,
            color=colours,
        )
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
        suffix = "%" if is_rate else ""
        top = max(float(np.max(values + errors)), 1e-9)
        axis.set_ylim(bottom=0.0, top=top * 1.22 + 1e-9)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + top * 0.025,
                f"{value:.2f}{suffix}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle(
        title
        or (
            "Matched safety-aware training study "
            f"(mean ± std, n={summary['seed_count']} seeds)"
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_training_dynamics(
    histories: dict[tuple[str, int], list[dict[str, float]]],
    seeds: list[int],
    path: Path,
    *,
    title: str | None = None,
    variant_labels: dict[str, str] | None = None,
) -> None:
    colours = {"baseline": "#8795a1", "latest": "#0072B2"}
    labels = variant_labels or {"baseline": "baseline", "latest": "latest"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (metric, label, is_rate) in zip(axes.flat, TRAINING_PLOT_METRICS):
        for variant in VARIANTS:
            arrays = np.asarray(
                [
                    [row[metric] for row in histories[(variant, seed)]]
                    for seed in seeds
                ],
                dtype=np.float64,
            )
            epochs = np.asarray(
                [row["epoch"] for row in histories[(variant, seeds[0])]]
            )
            if is_rate:
                arrays *= 100.0
            centre = arrays.mean(axis=0)
            spread = arrays.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(centre)
            axis.plot(epochs, centre, label=labels[variant], color=colours[variant])
            axis.fill_between(
                epochs,
                centre - spread,
                centre + spread,
                color=colours[variant],
                alpha=0.18,
            )
        axis.set_title(label)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle(title or f"Training dynamics across {len(seeds)} matched seeds")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_trajectory_comparison(
    baseline_path: Path,
    latest_path: Path,
    output_path: Path,
    *,
    title: str = "Same held-out intersection scene and evaluation seed",
    baseline_title: str = "Baseline: no safety loss",
    latest_title: str = "Latest: ranked safety loss",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
    for axis, path, panel_title in (
        (axes[0], baseline_path, baseline_title),
        (axes[1], latest_path, latest_title),
    ):
        axis.imshow(mpimg.imread(path))
        axis.set_title(panel_title, fontsize=13)
        axis.axis("off")
    fig.suptitle(title, fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_value(metric: dict[str, Any], prefix: str) -> str:
    value = metric[f"{prefix}_mean"]
    spread = metric[f"{prefix}_std"]
    if metric["is_rate"]:
        return f"{100.0 * value:.2f}% ± {100.0 * spread:.2f} pp"
    return f"{value:.4f} ± {spread:.4f}"


def _format_change(metric: dict[str, Any]) -> str:
    improvement = metric["directional_improvement"]
    ci95 = metric["directional_improvement_ci95"]
    sign = "改善" if improvement > 0 else "退化" if improvement < 0 else "持平"
    if metric["is_rate"]:
        return f"{sign} {abs(improvement) * 100.0:.2f} pp (95% CI ±{ci95 * 100.0:.2f} pp)"
    relative = metric["relative_improvement_percent"]
    if relative is None:
        return f"{sign} {abs(improvement):.4f} (95% CI ±{ci95:.4f})"
    return f"{sign} {abs(relative):.2f}% (95% CI ±{ci95:.4f})"


def _write_model_card(
    path: Path,
    *,
    summary: dict[str, Any],
    champion: dict[str, Any],
    checkpoint_hash: str,
    args: argparse.Namespace,
) -> None:
    rows = []
    for key, _, _, _ in METRIC_SPECS:
        metric = summary["metrics"][key]
        rows.append(
            "| {label} | {baseline} | {latest} | {change} |".format(
                label=metric["label"],
                baseline=_format_value(metric, "baseline"),
                latest=_format_value(metric, "latest"),
                change=_format_change(metric),
            )
        )
    content = f"""# Latest trained model card

## 模型定位

`latest_best.pt` 是合成 `ToyDataset` 上训练的安全感知 Anchor + Flow Matching
轨迹模型。它与基线使用完全相同的数据、模型容量、优化器和规划预算；训练
差异仅为启用 `collision_weight={args.latest_collision_weight}`、
`conflict_weight={args.latest_conflict_weight}` 与
`red_light_weight={args.latest_red_light_weight}`。

这是一组 **{len(args.seeds)} 个 paired seeds** 的匹配消融，所有 checkpoint 都在
同一固定测试集（N={args.test_size}, test seed={args.test_seed}）上复评。表中为
mean ± sample std；变化的置信区间由 paired seed differences 计算。

| 指标 | Baseline | Latest | Latest 的变化 |
|---|---:|---:|---:|
{chr(10).join(rows)}

## 选择与复现

- 发布 checkpoint 来自 seed `{champion['seed']}`、epoch `{champion['checkpoint_epoch']}`。
- 多 seed 中按 oracle unsafe、紧急停车、碰撞、冲突、红灯、ADE 的词典序选择；
  硬安全指标优先，软精度不能抵消更差的硬失败率。
- SHA-256：`{checkpoint_hash}`
- 训练命令：

```powershell
conda run --no-capture-output --prefix D:\\conda-envs\\flow-matching-driving-pseudo-gt `
  python run_training_study.py --device cuda `
  --latest-collision-weight {args.latest_collision_weight} `
  --latest-conflict-weight {args.latest_conflict_weight} `
  --latest-red-light-weight {args.latest_red_light_weight}
```

## 适用边界

- 数据来自合成 vector/world-state，不是真实道路 benchmark。
- 周车未来是固定、非反应式回放，不是 reactive multi-agent closed loop。
- 指标是教学型规则成本与轨迹误差，不构成实车安全证明。
- `oracle_selected_unsafe_rate` 只在合成未来上作独立评估，未输入 student。
- 本消融不把 pseudo-GT student 与规则 ego 轨迹按 ADE 直接比较；两者标签空间
  不一致，这样比较会产生误导。
"""
    path.write_text(content, encoding="utf-8")


def _publish_artifacts(
    args: argparse.Namespace,
    *,
    records: list[dict[str, Any]],
    histories: dict[tuple[str, int], list[dict[str, float]]],
    summary: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    artifact_dir = Path(args.artifact_dir)
    figure_dir = artifact_dir / "figures"
    checkpoint_dir = artifact_dir / "checkpoints"
    metric_dir = artifact_dir / "metrics"
    for directory in (artifact_dir, figure_dir, checkpoint_dir, metric_dir):
        directory.mkdir(parents=True, exist_ok=True)

    _write_records_csv(records, metric_dir / "per_seed_metrics.csv")
    (metric_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _plot_metric_comparison(summary, figure_dir / "metric_comparison.png")
    _plot_training_dynamics(
        histories,
        sorted(args.seeds),
        figure_dir / "training_dynamics.png",
    )

    champion = select_latest_champion(records)
    paired_baseline = next(
        record
        for record in records
        if record["variant"] == "baseline" and record["seed"] == champion["seed"]
    )
    baseline_scene = Path(paired_baseline["intersection_scene"])
    latest_scene = Path(champion["intersection_scene"])
    shutil.copy2(baseline_scene, figure_dir / "baseline_intersection.png")
    shutil.copy2(latest_scene, figure_dir / "latest_intersection.png")
    _plot_trajectory_comparison(
        baseline_scene,
        latest_scene,
        figure_dir / "trajectory_comparison.png",
    )

    checkpoint_path = checkpoint_dir / "latest_best.pt"
    shutil.copy2(Path(champion["checkpoint"]), checkpoint_path)
    checkpoint_hash = _sha256(checkpoint_path)
    manifest["published_model"] = {
        "seed": champion["seed"],
        "checkpoint_epoch": champion["checkpoint_epoch"],
        "sha256": checkpoint_hash,
        "path": "artifacts/latest/checkpoints/latest_best.pt",
        "selection_order": [
            "oracle_selected_unsafe_rate",
            "emergency_stop_rate",
            "mean_collision_cost",
            "mean_conflict_cost",
            "mean_red_light_cost",
            "final_ade",
        ],
    }
    (artifact_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_model_card(
        artifact_dir / "MODEL_CARD.md",
        summary=summary,
        champion=champion,
        checkpoint_hash=checkpoint_hash,
        args=args,
    )


def main() -> None:
    args = _parser().parse_args()
    _validate_args(args)
    started = time.perf_counter()
    source = _git_metadata()
    environment = _environment_metadata(args.device)
    data_config = DataConfig()
    model_config = ModelConfig(hidden_dim=args.hidden_dim)
    histories: dict[tuple[str, int], list[dict[str, float]]] = {}
    records: list[dict[str, Any]] = []
    study_root = Path(args.output_dir)

    print(json.dumps(environment, ensure_ascii=False, indent=2))
    for seed in args.seeds:
        for variant in VARIANTS:
            run_dir = study_root / f"{variant}_seed{seed}"
            histories[(variant, seed)] = _train_or_reuse(
                args,
                data_config=data_config,
                model_config=model_config,
                seed=seed,
                variant=variant,
                run_dir=run_dir,
            )
            print(f"Evaluating {variant}, seed={seed} on fixed test set")
            record = _evaluate_run(
                args,
                seed=seed,
                variant=variant,
                run_dir=run_dir,
            )
            records.append(record)
            print(json.dumps(record["metrics"], ensure_ascii=False, indent=2))

    summary = _summarize(records)
    manifest = {
        "schema_version": "training-study.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "environment": environment,
        "study": {
            "seeds": args.seeds,
            "test_seed": args.test_seed,
            "train_size": args.train_size,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "learning_rate": args.learning_rate,
            "variants": {
                "baseline": {
                    "collision_weight": 0.0,
                    "conflict_weight": 0.0,
                    "red_light_weight": 0.0,
                },
                "latest": {
                    "collision_weight": args.latest_collision_weight,
                    "conflict_weight": args.latest_conflict_weight,
                    "red_light_weight": args.latest_red_light_weight,
                },
            },
            "data_config": asdict(data_config),
            "model_config": asdict(model_config),
        },
        "execution": {
            "reused_existing_runs": args.reuse_existing,
            "runtime_seconds": time.perf_counter() - started,
        },
    }
    _publish_artifacts(
        args,
        records=records,
        histories=histories,
        summary=summary,
        manifest=manifest,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Artifacts written to: {Path(args.artifact_dir).resolve()}")


if __name__ == "__main__":
    main()
