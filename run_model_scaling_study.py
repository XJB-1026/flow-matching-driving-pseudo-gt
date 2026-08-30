"""Compare the original compact budget with the latest trained model budget.

This generation study complements the matched safety-loss ablation.  It asks a
different question: how much does the model improve when moving from the small
teaching configuration to the current full training configuration?  Because
capacity, data and epochs all change together, the report calls this a model
generation comparison rather than attributing gains to one algorithmic trick.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from run_training_study import (
    METRIC_SPECS,
    _environment_metadata,
    _evaluate_run,
    _format_change,
    _format_value,
    _git_metadata,
    _plot_metric_comparison,
    _plot_training_dynamics,
    _plot_trajectory_comparison,
    _sha256,
    _summarize,
    _train_or_reuse,
    _write_records_csv,
    select_latest_champion,
)
from src.config import DataConfig, ModelConfig
from src.models.dipp_model import DIPPModel


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the compact baseline and latest full-budget model across "
            "paired seeds, then generate a held-out comparison."
        )
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--baseline-epochs", type=int, default=6)
    parser.add_argument("--baseline-train-size", type=int, default=128)
    parser.add_argument("--baseline-val-size", type=int, default=48)
    parser.add_argument("--baseline-hidden-dim", type=int, default=32)
    parser.add_argument("--latest-epochs", type=int, default=20)
    parser.add_argument("--latest-train-size", type=int, default=512)
    parser.add_argument("--latest-val-size", type=int, default=128)
    parser.add_argument("--latest-hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--test-seed", type=int, default=20260831)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visualize-every", type=int, default=5)
    parser.add_argument(
        "--output-dir", default="outputs/studies/model_scaling_v1"
    )
    parser.add_argument("--artifact-dir", default="artifacts/latest")
    parser.add_argument("--reuse-existing", action="store_true")
    return parser


def _validate(args: argparse.Namespace) -> None:
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must contain unique values")
    positive = (
        "baseline_epochs",
        "baseline_train_size",
        "baseline_val_size",
        "baseline_hidden_dim",
        "latest_epochs",
        "latest_train_size",
        "latest_val_size",
        "latest_hidden_dim",
        "batch_size",
        "test_size",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")


def _run_args(
    args: argparse.Namespace,
    *,
    variant: str,
) -> argparse.Namespace:
    prefix = "baseline" if variant == "baseline" else "latest"
    return argparse.Namespace(
        epochs=getattr(args, f"{prefix}_epochs"),
        train_size=getattr(args, f"{prefix}_train_size"),
        val_size=getattr(args, f"{prefix}_val_size"),
        test_size=args.test_size,
        test_seed=args.test_seed,
        batch_size=args.batch_size,
        hidden_dim=getattr(args, f"{prefix}_hidden_dim"),
        learning_rate=args.learning_rate,
        latest_collision_weight=0.0,
        latest_conflict_weight=0.0,
        latest_red_light_weight=0.0,
        device=args.device,
        visualize_every=args.visualize_every,
        reuse_existing=args.reuse_existing,
    )


def _parameter_count(hidden_dim: int) -> int:
    model = DIPPModel(
        data_config=DataConfig(),
        model_config=ModelConfig(hidden_dim=hidden_dim),
    )
    return sum(parameter.numel() for parameter in model.parameters())


def _write_model_card(
    path: Path,
    *,
    args: argparse.Namespace,
    summary: dict[str, Any],
    champion: dict[str, Any],
    checkpoint_hash: str,
    parameter_counts: dict[str, int],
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

该 checkpoint 是当前完整训练预算下的 Anchor + Flow Matching 轨迹模型。
对照组是仓库原先用于快速教学验证的 compact configuration；两代模型均未启用
额外 safety loss，避免把上一轮不稳定的安全权重直接包装成改进。

| 配置 | Compact baseline | Latest full-budget |
|---|---:|---:|
| 参数量 | {parameter_counts['baseline']:,} | {parameter_counts['latest']:,} |
| 训练场景 | {args.baseline_train_size} | {args.latest_train_size} |
| 验证场景 | {args.baseline_val_size} | {args.latest_val_size} |
| Epochs | {args.baseline_epochs} | {args.latest_epochs} |
| Hidden dim | {args.baseline_hidden_dim} | {args.latest_hidden_dim} |

下表来自 **{len(args.seeds)} 个 paired seeds**，所有模型在同一个训练期间未见的
固定测试集（N={args.test_size}, test seed={args.test_seed}）上复评。数值为
mean ± sample std；95% CI 基于 paired seed differences。

| 指标 | Compact baseline | Latest | Latest 的变化 |
|---|---:|---:|---:|
{chr(10).join(rows)}

## 发布模型

- Seed：`{champion['seed']}`
- Checkpoint epoch：`{champion['checkpoint_epoch']}`
- SHA-256：`{checkpoint_hash}`
- 选择规则：oracle unsafe → emergency stop → collision → conflict → red light → ADE；
  硬安全指标优先，软精度不能抵消更差的硬失败率。

```powershell
conda run --no-capture-output --prefix D:\\conda-envs\\flow-matching-driving-pseudo-gt `
  python -u run_model_scaling_study.py --device cuda
```

## 解释限制

- 这是“模型代际/训练预算”对比，不是单变量算法消融；参数量、数据量和 epochs
  同时增加，不能把提升只归因于其中一个因素。
- 数据来自合成 `ToyDataset`，不是公开真实道路 benchmark。
- 周车未来固定且非反应式，不是 reactive multi-agent closed loop。
- 规则成本和 oracle future 只用于评估，不能作为实车安全证明。
- 强 safety-loss 配方的探索实验虽降低部分风险成本，但多 seed 下出现精度、
  可行率和紧急停车回退，因此没有被选为本次发布模型。
"""
    path.write_text(content, encoding="utf-8")


def _publish(
    args: argparse.Namespace,
    *,
    histories: dict[tuple[str, int], list[dict[str, float]]],
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    manifest: dict[str, Any],
    parameter_counts: dict[str, int],
) -> None:
    root = Path(args.artifact_dir)
    figures = root / "figures"
    metrics = root / "metrics"
    checkpoints = root / "checkpoints"
    for directory in (root, figures, metrics, checkpoints):
        directory.mkdir(parents=True, exist_ok=True)

    _write_records_csv(records, metrics / "per_seed_metrics.csv")
    (metrics / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _plot_metric_comparison(
        summary,
        figures / "metric_comparison.png",
        title=(
            "Compact vs full-budget model generation study "
            f"(mean ± std, n={summary['seed_count']} seeds)"
        ),
        variant_labels=("compact", "full-budget"),
    )
    _plot_training_dynamics(
        histories,
        sorted(args.seeds),
        figures / "training_dynamics.png",
        title=f"Compact vs full-budget training dynamics ({len(args.seeds)} seeds)",
        variant_labels={"baseline": "compact", "latest": "full-budget"},
    )

    champion = select_latest_champion(records)
    baseline = next(
        record
        for record in records
        if record["variant"] == "baseline" and record["seed"] == champion["seed"]
    )
    baseline_scene = Path(baseline["intersection_scene"])
    latest_scene = Path(champion["intersection_scene"])
    shutil.copy2(baseline_scene, figures / "baseline_intersection.png")
    shutil.copy2(latest_scene, figures / "latest_intersection.png")
    _plot_trajectory_comparison(
        baseline_scene,
        latest_scene,
        figures / "trajectory_comparison.png",
        baseline_title="Compact baseline",
        latest_title="Latest full-budget model",
    )

    published = checkpoints / "latest_best.pt"
    shutil.copy2(Path(champion["checkpoint"]), published)
    checkpoint_hash = _sha256(published)
    manifest["published_model"] = {
        "seed": champion["seed"],
        "checkpoint_epoch": champion["checkpoint_epoch"],
        "sha256": checkpoint_hash,
        "path": "artifacts/latest/checkpoints/latest_best.pt",
    }
    (root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_model_card(
        root / "MODEL_CARD.md",
        args=args,
        summary=summary,
        champion=champion,
        checkpoint_hash=checkpoint_hash,
        parameter_counts=parameter_counts,
    )


def main() -> None:
    args = _parser().parse_args()
    _validate(args)
    started = time.perf_counter()
    source = _git_metadata()
    environment = _environment_metadata(args.device)
    data_config = DataConfig()
    histories: dict[tuple[str, int], list[dict[str, float]]] = {}
    records: list[dict[str, Any]] = []
    study_root = Path(args.output_dir)
    parameter_counts = {
        "baseline": _parameter_count(args.baseline_hidden_dim),
        "latest": _parameter_count(args.latest_hidden_dim),
    }

    print(json.dumps(environment, ensure_ascii=False, indent=2))
    for seed in args.seeds:
        for variant in ("baseline", "latest"):
            variant_args = _run_args(args, variant=variant)
            model_config = ModelConfig(hidden_dim=variant_args.hidden_dim)
            run_dir = study_root / f"{variant}_seed{seed}"
            histories[(variant, seed)] = _train_or_reuse(
                variant_args,
                data_config=data_config,
                model_config=model_config,
                seed=seed,
                variant=variant,
                run_dir=run_dir,
            )
            records.append(
                _evaluate_run(
                    variant_args,
                    seed=seed,
                    variant=variant,
                    run_dir=run_dir,
                )
            )

    summary = _summarize(records)
    manifest = {
        "schema_version": "model-generation-study.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "environment": environment,
        "study": {
            "seeds": args.seeds,
            "test_seed": args.test_seed,
            "test_size": args.test_size,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "baseline": {
                "epochs": args.baseline_epochs,
                "train_size": args.baseline_train_size,
                "val_size": args.baseline_val_size,
                "hidden_dim": args.baseline_hidden_dim,
                "parameters": parameter_counts["baseline"],
            },
            "latest": {
                "epochs": args.latest_epochs,
                "train_size": args.latest_train_size,
                "val_size": args.latest_val_size,
                "hidden_dim": args.latest_hidden_dim,
                "parameters": parameter_counts["latest"],
            },
            "data_config": asdict(data_config),
        },
        "execution": {
            "reused_existing_runs": args.reuse_existing,
            "runtime_seconds": time.perf_counter() - started,
        },
    }
    _publish(
        args,
        histories=histories,
        records=records,
        summary=summary,
        manifest=manifest,
        parameter_counts=parameter_counts,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Artifacts written to: {Path(args.artifact_dir).resolve()}")


if __name__ == "__main__":
    main()
