from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

from scripts.run_ppo_diagnostic_probe import (
    METRIC_NAMES,
    ROOT,
    SOURCE_POPULATION,
    _active_sources,
    _atomic_json,
    _git_output,
    _read_json,
    _sha256_file,
    _validate_sources,
    has_consecutive_threshold,
    metric_summary,
    parse_update_rows,
)


DEFAULT_REPORT_ROOT = Path(
    "data/reports/league_training/gradient_clip_ablation_v1"
)
DEFAULT_CHECKPOINT_ROOT = Path(
    "data/checkpoints/ppo_gradient_clip_ablation_v1"
)
SHARED_OPPONENT_MANIFEST = Path(
    "data/reports/league_training/diagnostic_probe_v1/"
    "shared_opponent_manifest.json"
)
DIAGNOSTIC_MANIFEST = Path(
    "data/reports/league_training/diagnostic_probe_v1/experiment_manifest.json"
)
LINEAGE_SEEDS = (20260903, 20260905, 20260907)
FORK_SEEDS = {
    20260903: 20263003,
    20260905: 20263005,
    20260907: 20263007,
}
EVALUATION_SEEDS = {
    20260903: 20261001,
    20260905: 20261003,
    20260907: 20261005,
}
CONDITIONS = (
    {
        "id": "baseline_g0_5_lr1e_4",
        "label": "baseline: grad=0.5, lr=1e-4",
        "max_grad_norm": 0.5,
        "learning_rate": 1e-4,
        "changed_factor": "none",
    },
    {
        "id": "grad_1_0",
        "label": "max_grad_norm=1.0",
        "max_grad_norm": 1.0,
        "learning_rate": 1e-4,
        "changed_factor": "max_grad_norm",
    },
    {
        "id": "grad_2_0",
        "label": "max_grad_norm=2.0",
        "max_grad_norm": 2.0,
        "learning_rate": 1e-4,
        "changed_factor": "max_grad_norm",
    },
    {
        "id": "lr_5e_5",
        "label": "learning_rate=5e-5",
        "max_grad_norm": 0.5,
        "learning_rate": 5e-5,
        "changed_factor": "learning_rate",
    },
)


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def prepare_experiment(
    *,
    report_root: Path = DEFAULT_REPORT_ROOT,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
    additional_agent_steps: int = 50_000,
) -> dict[str, object]:
    population = _read_json(SOURCE_POPULATION)
    all_sources = _active_sources(population)
    sources = {seed: all_sources[seed] for seed in LINEAGE_SEEDS}
    source_hyperparameters = _validate_sources(sources)
    if not _repo_path(SHARED_OPPONENT_MANIFEST).is_file():
        raise FileNotFoundError(SHARED_OPPONENT_MANIFEST)
    diagnostic = _read_json(DIAGNOSTIC_MANIFEST)
    expected_pool_hash = str(
        diagnostic["shared_opponent_manifest"]["sha256"]
    )
    actual_pool_hash = _sha256_file(SHARED_OPPONENT_MANIFEST)
    if actual_pool_hash != expected_pool_hash:
        raise ValueError("diagnostic shared opponent manifest changed")

    runs = []
    for condition in CONDITIONS:
        for seed in LINEAGE_SEEDS:
            source = sources[seed]
            source_steps = int(source["training_steps"])
            runs.append({
                "condition_id": condition["id"],
                "lineage_seed": seed,
                "fork_seed": FORK_SEEDS[seed],
                "evaluation_seed": EVALUATION_SEEDS[seed],
                "source_checkpoint": source["checkpoint_path"],
                "source_checkpoint_sha256": source["checkpoint_sha256"],
                "source_agent_steps": source_steps,
                "target_agent_steps": source_steps + additional_agent_steps,
                "output_checkpoint": str(
                    checkpoint_root
                    / str(condition["id"])
                    / f"seed_{seed}"
                    / "final.pt"
                ).replace("\\", "/"),
            })
    code_files = (
        Path("scripts/train_ppo.py"),
        Path("scripts/evaluate_ppo.py"),
        Path("scripts/run_ppo_gradient_clip_ablation.py"),
        Path("swb/rl/checkpoint.py"),
        Path("swb/rl/ppo.py"),
    )
    manifest: dict[str, object] = {
        "schema_version": 1,
        "report_kind": "ppo_gradient_clip_ablation_manifest",
        "experiment_id": "gradient_clip_ablation_v1",
        "immutable": True,
        "purpose": (
            "determine whether persistent gradient clipping reflects an overly "
            "restrictive 0.5 threshold or genuinely aggressive PPO updates"
        ),
        "code": {
            "git_commit": _git_output("rev-parse", "HEAD"),
            "git_branch": _git_output("branch", "--show-current"),
            "source_file_sha256": {
                str(path).replace("\\", "/"): _sha256_file(path)
                for path in code_files
            },
        },
        "source_population": {
            "path": str(SOURCE_POPULATION).replace("\\", "/"),
            "sha256": _sha256_file(SOURCE_POPULATION),
            "generation": 1,
        },
        "shared_opponent_manifest": {
            "path": str(SHARED_OPPONENT_MANIFEST).replace("\\", "/"),
            "sha256": actual_pool_hash,
        },
        "design": {
            "paired": True,
            "lineage_seeds": list(LINEAGE_SEEDS),
            "additional_agent_steps_per_run": additional_agent_steps,
            "condition_count": len(CONDITIONS),
            "run_count": len(runs),
            "new_training_agent_steps": (
                additional_agent_steps * len(CONDITIONS) * len(LINEAGE_SEEDS)
            ),
            "selection_reason": (
                "20260903 low-KL/positive screen, 20260905 highest KL spike, "
                "20260907 typical-KL/weaker screen"
            ),
            "fixed_across_conditions": [
                "source checkpoint",
                "fork seed",
                "evaluation seed",
                "shared frozen opponent pool",
                "observation/action/model contract",
                "rollout and PPO configuration except declared factor",
            ],
        },
        "conditions": [dict(condition) for condition in CONDITIONS],
        "source_hyperparameters_without_replaced_pool": source_hyperparameters,
        "evaluation": {
            "games_per_run": 98,
            "seed_count": 1,
            "max_agent_steps": 512,
            "full_7x7_matchup_matrix": True,
            "opponent": "own frozen G1 source checkpoint",
            "interpretation": "screening only; not a promotion gate",
        },
        "runs": runs,
        "decision_policy": {
            "safety_required": True,
            "critic_required": "all second-half mean explained_variance > 0",
            "ppo_stability": {
                "mean_approx_kl_max": 0.03,
                "mean_clip_fraction_max": 0.15,
            },
            "material_grad_clip_reduction_pp": 20.0,
            "screening_win_rate_practical_drop_pp": 5.0,
            "note": (
                "98-game strength screens can reject obvious harm but cannot "
                "alone promote a new default"
            ),
        },
    }
    manifest_path = report_root / "experiment_manifest.json"
    if _repo_path(manifest_path).exists():
        if _read_json(manifest_path) != manifest:
            raise ValueError(f"immutable experiment manifest differs: {manifest_path}")
    else:
        _atomic_json(manifest_path, manifest)
    return manifest


def _condition(condition_id: str) -> Mapping[str, object]:
    return next(row for row in CONDITIONS if row["id"] == condition_id)


def _training_command(
    run: Mapping[str, object], report_root: Path
) -> list[str]:
    condition_id = str(run["condition_id"])
    condition = _condition(condition_id)
    seed = int(run["lineage_seed"])
    return [
        sys.executable,
        "-m",
        "scripts.train_ppo",
        "--resume",
        str(_repo_path(Path(str(run["source_checkpoint"])))),
        "--fork-master-seed",
        str(run["fork_seed"]),
        "--resume-learning-rate",
        str(condition["learning_rate"]),
        "--resume-max-grad-norm",
        str(condition["max_grad_norm"]),
        "--total-agent-steps",
        str(run["target_agent_steps"]),
        "--device",
        "cuda",
        "--rollout-workers",
        "7",
        "--rollout-worker-threads",
        "2",
        "--central-inference-batch-wait-ms",
        "3.0",
        "--opponent-model-cache-size",
        "7",
        "--opponent-model-cache-max-mib",
        "512",
        "--checkpoint",
        str(_repo_path(Path(str(run["output_checkpoint"])))),
        "--metrics-output",
        str(
            _repo_path(
                report_root
                / "training"
                / condition_id
                / f"seed_{seed}.json"
            )
        ),
        "--monitor-system",
        "--resume-runtime-overrides",
        "--resume-opponent-pool-overrides",
        "--opponent-current-weight",
        "0",
        "--opponent-random-weight",
        "0",
        "--opponent-fixed-weight",
        "0",
        "--opponent-historical-weight",
        "0",
        "--opponent-external-manifest",
        str(_repo_path(SHARED_OPPONENT_MANIFEST)),
        "--opponent-external-weight",
        "1",
        "--opponent-batching-mode",
        "episode_seed_clustered",
        "--opponent-max-history",
        "4",
        "--opponent-snapshot-interval-steps",
        "250000",
    ]


def _evaluation_command(
    run: Mapping[str, object], report_root: Path
) -> list[str]:
    condition_id = str(run["condition_id"])
    seed = int(run["lineage_seed"])
    return [
        sys.executable,
        "-m",
        "scripts.evaluate_ppo",
        str(_repo_path(Path(str(run["output_checkpoint"])))),
        "--seed-count",
        "1",
        "--max-agent-steps",
        "512",
        "--master-seed",
        str(run["evaluation_seed"]),
        "--device",
        "cuda",
        "--classes",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "--full-matchup-matrix",
        "--opponent",
        "historical",
        "--opponent-checkpoint",
        str(_repo_path(Path(str(run["source_checkpoint"])))),
        "--output",
        str(
            _repo_path(
                report_root
                / "evaluations"
                / condition_id
                / f"seed_{seed}.json"
            )
        ),
    ]


def _run_logged(command: Sequence[str], log_path: Path) -> None:
    path = _repo_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}; see {log_path}"
        )


def _run_summary(
    run: Mapping[str, object], report_root: Path
) -> dict[str, object]:
    condition_id = str(run["condition_id"])
    seed = int(run["lineage_seed"])
    base = report_root / "training" / condition_id / f"seed_{seed}"
    training = _read_json(base.with_suffix(".json"))
    rows = parse_update_rows(base.with_suffix(".log"))
    evaluation = _read_json(
        report_root / "evaluations" / condition_id / f"seed_{seed}.json"
    )
    series = {
        name: metric_summary([row[name] for row in rows])
        for name in METRIC_NAMES
    }
    diagnostics = training["league_diagnostics"]
    evaluation_metrics = evaluation["metrics"]
    safety = (
        bool(diagnostics["completed_without_exception"])
        and int(diagnostics["illegal_action_errors"]) == 0
        and int(diagnostics["action_mask_mismatch_errors"]) == 0
        and int(diagnostics["truncated_episodes"]) == 0
        and int(evaluation_metrics["illegal_actions"]) == 0
        and int(evaluation_metrics["action_mask_mismatches"]) == 0
    )
    return {
        "condition_id": condition_id,
        "lineage_seed": seed,
        "fork_seed": run["fork_seed"],
        "evaluation_seed": run["evaluation_seed"],
        "trained_agent_steps": training["trained_agent_steps"],
        "agent_steps_per_second": training["agent_steps_per_second"],
        "episodes": diagnostics["episode_count"],
        "truncation_rate": diagnostics["truncation_rate"],
        "safety_passed": safety,
        "metric_series": series,
        "persistent_alerts": {
            "approx_kl": has_consecutive_threshold(
                [row["approx_kl"] for row in rows], 0.03, 3
            ),
            "clip_fraction": has_consecutive_threshold(
                [row["clip_fraction"] for row in rows], 0.30, 3
            ),
        },
        "evaluation": {
            "games": evaluation_metrics["games"],
            "win_rate": evaluation_metrics["win_rate"],
            "confidence_interval_95": evaluation_metrics[
                "confidence_interval_95"
            ],
            "truncated_rate": evaluation_metrics["truncated_rate"],
        },
    }


def _wilson_interval(wins: int, games: int) -> list[float]:
    if games <= 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    rate = wins / games
    denominator = 1.0 + z * z / games
    center = (rate + z * z / (2 * games)) / denominator
    radius = (
        z
        * math.sqrt(rate * (1.0 - rate) / games + z * z / (4 * games * games))
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize_experiment(
    manifest: Mapping[str, object], report_root: Path
) -> dict[str, object]:
    runs = [_run_summary(run, report_root) for run in manifest["runs"]]
    condition_summaries = []
    for condition in CONDITIONS:
        condition_runs = [
            run for run in runs if run["condition_id"] == condition["id"]
        ]
        games = sum(int(run["evaluation"]["games"]) for run in condition_runs)
        wins = sum(
            round(
                int(run["evaluation"]["games"])
                * float(run["evaluation"]["win_rate"])
            )
            for run in condition_runs
        )
        condition_summaries.append({
            **dict(condition),
            "run_count": len(condition_runs),
            "all_safety_passed": all(
                bool(run["safety_passed"]) for run in condition_runs
            ),
            "all_critic_second_half_positive": all(
                float(
                    run["metric_series"]["explained_variance"][
                        "second_half_mean"
                    ]
                ) > 0.0
                for run in condition_runs
            ),
            "mean_grad_clip_fraction": statistics.fmean(
                float(run["metric_series"]["grad_clip_fraction"]["mean"])
                for run in condition_runs
            ),
            "mean_grad_norm": statistics.fmean(
                float(run["metric_series"]["grad_norm"]["mean"])
                for run in condition_runs
            ),
            "mean_second_half_explained_variance": statistics.fmean(
                float(
                    run["metric_series"]["explained_variance"][
                        "second_half_mean"
                    ]
                )
                for run in condition_runs
            ),
            "mean_approx_kl": statistics.fmean(
                float(run["metric_series"]["approx_kl"]["mean"])
                for run in condition_runs
            ),
            "maximum_approx_kl": max(
                float(run["metric_series"]["approx_kl"]["maximum"])
                for run in condition_runs
            ),
            "mean_clip_fraction": statistics.fmean(
                float(run["metric_series"]["clip_fraction"]["mean"])
                for run in condition_runs
            ),
            "mean_agent_steps_per_second": statistics.fmean(
                float(run["agent_steps_per_second"]) for run in condition_runs
            ),
            "screening": {
                "wins": wins,
                "games": games,
                "win_rate": wins / games,
                "confidence_interval_95": _wilson_interval(wins, games),
            },
        })
    baseline = condition_summaries[0]
    for condition in condition_summaries:
        condition["delta_vs_baseline"] = {
            "grad_clip_fraction_pp": 100.0
            * (
                float(condition["mean_grad_clip_fraction"])
                - float(baseline["mean_grad_clip_fraction"])
            ),
            "second_half_explained_variance": (
                float(condition["mean_second_half_explained_variance"])
                - float(baseline["mean_second_half_explained_variance"])
            ),
            "mean_approx_kl": (
                float(condition["mean_approx_kl"])
                - float(baseline["mean_approx_kl"])
            ),
            "screening_win_rate_pp": 100.0
            * (
                float(condition["screening"]["win_rate"])
                - float(baseline["screening"]["win_rate"])
            ),
        }

    viable_thresholds = []
    for condition in condition_summaries[1:3]:
        delta = condition["delta_vs_baseline"]
        if (
            condition["all_safety_passed"]
            and condition["all_critic_second_half_positive"]
            and float(condition["mean_approx_kl"]) <= 0.03
            and float(condition["mean_clip_fraction"]) <= 0.15
            and float(delta["grad_clip_fraction_pp"]) <= -20.0
            and float(delta["screening_win_rate_pp"]) >= -5.0
        ):
            viable_thresholds.append(str(condition["id"]))
    baseline_stable = (
        baseline["all_safety_passed"]
        and baseline["all_critic_second_half_positive"]
        and float(baseline["mean_approx_kl"]) <= 0.03
        and float(baseline["mean_clip_fraction"]) <= 0.15
    )
    conclusion = (
        "high_clip_fraction_not_evidence_of_aggressive_ppo"
        if baseline_stable
        else "baseline_ppo_update_stability_concern"
    )
    return {
        "schema_version": 1,
        "report_kind": "ppo_gradient_clip_ablation_summary",
        "experiment_id": manifest["experiment_id"],
        "experiment_manifest_sha256": _sha256_file(
            report_root / "experiment_manifest.json"
        ),
        "runs": runs,
        "conditions": condition_summaries,
        "decision": {
            "conclusion": conclusion,
            "baseline_update_metrics_stable": baseline_stable,
            "viable_relaxed_thresholds_for_larger_confirmation": viable_thresholds,
            "automatic_default_change": False,
            "reason": (
                "short 3-lineage/50K diagnostics may clear the PPO alarm but "
                "98-game screens do not justify a default hyperparameter change"
            ),
        },
    }


def _write_markdown(summary: Mapping[str, object], path: Path) -> None:
    lines = [
        "# PPO 梯度裁剪最小消融 v1",
        "",
        "三个代表 lineage 从各自冻结 G1 起点运行 50K agent steps；四组共享"
        "同一 fork seed、对手池与评估 seed，只改变表中声明的 PPO 因素。",
        "",
        "| 条件 | 梯度裁剪率 | EV 后半段 | mean KL | policy clip | 评估胜率 | 相对基线 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in summary["conditions"]:
        screen = condition["screening"]
        delta = condition["delta_vs_baseline"]
        lines.append(
            f"| {condition['label']} | "
            f"{condition['mean_grad_clip_fraction']:.1%} | "
            f"{condition['mean_second_half_explained_variance']:.4f} | "
            f"{condition['mean_approx_kl']:.4f} | "
            f"{condition['mean_clip_fraction']:.1%} | "
            f"{screen['win_rate']:.1%} | "
            f"{delta['screening_win_rate_pp']:+.1f}pp |"
        )
    decision = summary["decision"]
    lines.extend([
        "",
        "## 结论",
        "",
        f"- 诊断代码：`{decision['conclusion']}`",
        f"- 原配置 PPO 更新指标稳定：{decision['baseline_update_metrics_stable']}",
        "- 可进入更大确认实验的放宽阈值："
        f"{decision['viable_relaxed_thresholds_for_larger_confirmation']}",
        "- 本实验不会自动修改默认超参；98 局仅用于排除明显伤害。",
        "",
        "机器结果：`data/reports/league_training/gradient_clip_ablation_v1/summary.json`。",
    ])
    resolved = _repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(
    *,
    report_root: Path,
    checkpoint_root: Path,
    additional_agent_steps: int,
    skip_evaluation: bool,
) -> None:
    manifest = prepare_experiment(
        report_root=report_root,
        checkpoint_root=checkpoint_root,
        additional_agent_steps=additional_agent_steps,
    )
    status_path = report_root / "run_status.json"
    status: dict[str, object] = {
        "schema_version": 1,
        "state": "running",
        "runner_pid": os.getpid(),
        "active_stage": "initializing",
        "active_job": "",
        "completed_training": [],
        "completed_evaluations": [],
        "error": "",
    }

    def write_status() -> None:
        status["updated_at_epoch_seconds"] = time.time()
        _atomic_json(status_path, status)

    write_status()
    try:
        for run in manifest["runs"]:
            condition_id = str(run["condition_id"])
            seed = int(run["lineage_seed"])
            job = f"{condition_id}/seed_{seed}"
            base = report_root / "training" / condition_id / f"seed_{seed}"
            status["active_stage"] = "training"
            status["active_job"] = job
            write_status()
            if not _repo_path(base.with_suffix(".json")).is_file():
                _run_logged(
                    _training_command(run, report_root),
                    base.with_suffix(".log"),
                )
            parse_update_rows(base.with_suffix(".log"))
            status["completed_training"].append(job)
            write_status()
        if not skip_evaluation:
            for run in manifest["runs"]:
                condition_id = str(run["condition_id"])
                seed = int(run["lineage_seed"])
                job = f"{condition_id}/seed_{seed}"
                output = (
                    report_root
                    / "evaluations"
                    / condition_id
                    / f"seed_{seed}.json"
                )
                status["active_stage"] = "evaluation"
                status["active_job"] = job
                write_status()
                if not _repo_path(output).is_file():
                    _run_logged(
                        _evaluation_command(run, report_root),
                        output.with_suffix(".log"),
                    )
                status["completed_evaluations"].append(job)
                write_status()
            summary = summarize_experiment(manifest, report_root)
            _atomic_json(report_root / "summary.json", summary)
            markdown = (
                Path("docs/experiments/ppo_gradient_clip_ablation_v1.md")
                if report_root == DEFAULT_REPORT_ROOT
                else report_root / "report.md"
            )
            _write_markdown(summary, markdown)
        status["state"] = "completed"
        status["active_stage"] = "completed"
        status["active_job"] = ""
    except BaseException as error:
        status["state"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        write_status()
        raise
    write_status()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the paired PPO gradient-clipping minimum ablation."
    )
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument(
        "--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT
    )
    parser.add_argument("--additional-agent-steps", type=int, default=50_000)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args(argv)
    if args.additional_agent_steps <= 0:
        parser.error("additional-agent-steps must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.prepare_only:
        prepare_experiment(
            report_root=args.report_root,
            checkpoint_root=args.checkpoint_root,
            additional_agent_steps=args.additional_agent_steps,
        )
        return 0
    run_experiment(
        report_root=args.report_root,
        checkpoint_root=args.checkpoint_root,
        additional_agent_steps=args.additional_agent_steps,
        skip_evaluation=args.skip_evaluation,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
