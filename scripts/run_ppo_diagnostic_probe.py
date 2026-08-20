from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_ROOT = Path(
    "data/reports/league_training/diagnostic_probe_v1"
)
DEFAULT_CHECKPOINT_ROOT = Path(
    "data/checkpoints/ppo_diagnostic_probe_v1"
)
SOURCE_POPULATION = Path(
    "data/reports/league_training/generations/generation_001/"
    "population_manifest.json"
)
SOURCE_TRAINING_ROOT = Path(
    "data/reports/league_training/generations/generation_001/training"
)
LINEAGE_SEEDS = tuple(range(20260903, 20260909))
FORK_SEEDS = tuple(range(20263003, 20263009))
EVALUATION_SEEDS = tuple(range(20261001, 20261007))
METRIC_NAMES = (
    "policy_loss",
    "value_loss",
    "entropy",
    "explained_variance",
    "value_mean",
    "value_std",
    "return_mean",
    "return_std",
    "value_bias",
    "advantage_raw_mean",
    "advantage_raw_std",
    "advantage_raw_min",
    "advantage_raw_max",
    "approx_kl",
    "clip_fraction",
    "grad_norm",
    "grad_norm_max",
    "grad_clip_fraction",
)
ALERT_THRESHOLDS = {
    "approx_kl": 0.03,
    "clip_fraction": 0.30,
    "grad_clip_fraction": 0.50,
}
ALERT_CONSECUTIVE_UPDATES = 3


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(_repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    resolved = _repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_suffix(resolved.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, resolved)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with _repo_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_output(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=ROOT, text=True, encoding="utf-8"
    ).strip()


def build_shared_opponent_manifest(
    population: Mapping[str, object],
) -> dict[str, object]:
    entries = population.get("entries")
    contract = population.get("contract")
    if not isinstance(entries, list) or not isinstance(contract, dict):
        raise ValueError("source population has no entries/contract")
    active = [entry for entry in entries if entry.get("role") == "active_latest"]
    archive = [
        entry for entry in entries if entry.get("role") == "historical_archive"
    ]
    anchors = [
        entry for entry in entries if entry.get("role") == "evaluation_anchor"
    ]
    if (len(active), len(archive), len(anchors)) != (6, 24, 3):
        raise ValueError(
            "diagnostic pool requires 6 active, 24 archive, and 3 anchor entries"
        )
    output_entries: list[dict[str, object]] = []
    for raw_entry in entries:
        entry = copy.deepcopy(raw_entry)
        role = entry["role"]
        if role == "active_latest":
            entry["sampling_weight"] = 0.7 / len(active)
            entry["training_eligible"] = True
        elif role == "historical_archive":
            entry["sampling_weight"] = 0.3 / len(archive)
            entry["training_eligible"] = True
        else:
            entry["sampling_weight"] = 0.0
            entry["training_eligible"] = False
        output_entries.append(entry)
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_generation_manifest",
        "generation": 1,
        "selection_mode": "uniform",
        "immutable": True,
        "path_base": "repository_root",
        "contract": copy.deepcopy(contract),
        "entries": output_entries,
        "summary": {
            "purpose": "shared frozen pool for PPO/critic diagnostic probe v1",
            "active_latest_count": len(active),
            "historical_archive_count": len(archive),
            "evaluation_anchor_count": len(anchors),
            "active_latest_weight": 0.7,
            "historical_archive_weight": 0.3,
            "evaluation_anchor_weight": 0.0,
            "trainable_entry_count": len(active) + len(archive),
        },
    }


def _active_sources(
    population: Mapping[str, object],
) -> dict[int, Mapping[str, object]]:
    entries = population.get("entries")
    if not isinstance(entries, list):
        raise ValueError("source population has no entries")
    result = {
        int(entry["policy_seed"]): entry
        for entry in entries
        if entry.get("role") == "active_latest"
    }
    if tuple(sorted(result)) != LINEAGE_SEEDS:
        raise ValueError("source population does not contain the six expected G1 seeds")
    return result


def _source_hyperparameters(seed: int) -> Mapping[str, object]:
    report = _read_json(SOURCE_TRAINING_ROOT / f"seed_{seed}.json")
    hyperparameters = report.get("hyperparameters")
    if not isinstance(hyperparameters, dict):
        raise ValueError(f"G1 training report for seed {seed} has no hyperparameters")
    normalized = copy.deepcopy(hyperparameters)
    # G1 used a lineage-specific generation-0 manifest. Stage 1 deliberately
    # replaces that one field with the shared frozen manifest recorded in the
    # experiment contract; all PPO/model/runtime fields must still match.
    normalized.pop("opponent_external_manifest", None)
    return normalized


def _validate_sources(
    sources: Mapping[int, Mapping[str, object]],
) -> Mapping[str, object]:
    reference_hyperparameters: Mapping[str, object] | None = None
    for seed, entry in sorted(sources.items()):
        checkpoint = Path(str(entry["checkpoint_path"]))
        if not _repo_path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        expected = str(entry["checkpoint_sha256"])
        actual = _sha256_file(checkpoint)
        if actual != expected:
            raise ValueError(f"checkpoint SHA-256 mismatch for seed {seed}")
        hyperparameters = _source_hyperparameters(seed)
        if reference_hyperparameters is None:
            reference_hyperparameters = hyperparameters
        elif hyperparameters != reference_hyperparameters:
            raise ValueError(f"G1 PPO hyperparameters differ for seed {seed}")
    assert reference_hyperparameters is not None
    return reference_hyperparameters


def prepare_experiment(
    *,
    report_root: Path = DEFAULT_REPORT_ROOT,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
    additional_agent_steps: int = 100_000,
    lineage_seeds: Sequence[int] = LINEAGE_SEEDS,
) -> dict[str, object]:
    population = _read_json(SOURCE_POPULATION)
    sources = _active_sources(population)
    selected_sources = {seed: sources[seed] for seed in lineage_seeds}
    hyperparameters = _validate_sources(selected_sources)
    report_root = Path(report_root)
    checkpoint_root = Path(checkpoint_root)
    shared_manifest_path = report_root / "shared_opponent_manifest.json"
    shared_manifest = build_shared_opponent_manifest(population)
    _atomic_json(shared_manifest_path, shared_manifest)

    source_files = (
        Path("scripts/train_ppo.py"),
        Path("scripts/evaluate_ppo.py"),
        Path("swb/rl/ppo.py"),
        Path("swb/rl/policy.py"),
        Path("swb/rl/opponents.py"),
    )
    lineages = []
    for index, seed in enumerate(lineage_seeds):
        source = selected_sources[seed]
        source_steps = int(source["training_steps"])
        lineages.append({
            "lineage_seed": seed,
            "training_fork_seed": FORK_SEEDS[index],
            "evaluation_seed": EVALUATION_SEEDS[index],
            "source_checkpoint": source["checkpoint_path"],
            "source_checkpoint_sha256": source["checkpoint_sha256"],
            "source_agent_steps": source_steps,
            "requested_additional_agent_steps": additional_agent_steps,
            "target_agent_steps": source_steps + additional_agent_steps,
            "output_checkpoint": str(
                checkpoint_root / f"seed_{seed}" / "final.pt"
            ).replace("\\", "/"),
        })
    manifest: dict[str, object] = {
        "schema_version": 1,
        "report_kind": "ppo_diagnostic_probe_experiment_manifest",
        "experiment_id": "ppo_diagnostic_probe_v1",
        "immutable": True,
        "purpose": (
            "distinguish critic failure, aggressive PPO updates, and normal "
            "seed/opponent-sampling divergence before further scaling"
        ),
        "code": {
            "git_commit": _git_output("rev-parse", "HEAD"),
            "git_branch": _git_output("branch", "--show-current"),
            "source_file_sha256": {
                str(path).replace("\\", "/"): _sha256_file(path)
                for path in source_files
            },
            "note": (
                "training/evaluation code hashes are frozen; the orchestration "
                "script and documentation may be uncommitted"
            ),
        },
        "source_population_manifest": {
            "path": str(SOURCE_POPULATION).replace("\\", "/"),
            "sha256": _sha256_file(SOURCE_POPULATION),
            "generation": 1,
        },
        "shared_opponent_manifest": {
            "path": str(shared_manifest_path).replace("\\", "/"),
            "sha256": _sha256_file(shared_manifest_path),
            "active_latest_weight": 0.7,
            "historical_archive_weight": 0.3,
            "evaluation_anchor_weight": 0.0,
        },
        "training": {
            "additional_agent_steps_per_lineage": additional_agent_steps,
            "device": "cuda",
            "serial": True,
            "rollout_workers": 7,
            "rollout_worker_threads": 2,
            "central_inference_batch_wait_ms": 3.0,
            "checkpoint_interval_agent_steps": 100_000,
            "opponent_batching_mode": "episode_seed_clustered",
            "sparse_terminal_reward": True,
            "new_auxiliary_objectives": [],
            "source_hyperparameters": hyperparameters,
        },
        "evaluation": {
            "games_per_lineage": 98,
            "seed_count": 1,
            "max_agent_steps": 512,
            "classes": list(range(1, 8)),
            "full_matchup_matrix": True,
            "opponent": "own frozen G1 source checkpoint",
            "seed_partition": "PFSP tuning partition; final held-out seeds untouched",
        },
        "required_update_metrics": list(METRIC_NAMES),
        "alert_policy": {
            "consecutive_updates": ALERT_CONSECUTIVE_UPDATES,
            "thresholds": ALERT_THRESHOLDS,
            "critic_majority_count": 4,
            "critic_unhealthy_condition": (
                "second-half mean explained_variance <= 0"
            ),
            "immediate_stop_conditions": [
                "non-finite required metric",
                "illegal action",
                "action-mask mismatch",
                "training exception",
            ],
        },
        "lineages": lineages,
    }
    manifest_path = report_root / "experiment_manifest.json"
    if _repo_path(manifest_path).exists():
        existing = _read_json(manifest_path)
        if existing != manifest:
            raise ValueError(
                f"immutable experiment manifest differs: {manifest_path}"
            )
    else:
        _atomic_json(manifest_path, manifest)
    return manifest


def parse_update_rows(log_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with _repo_path(log_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("{") or not line.endswith("}"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or "policy_loss" not in payload:
                continue
            row: dict[str, float] = {}
            for name in (*METRIC_NAMES, "agent_steps", "completed_episodes", "updates"):
                value = payload.get(name)
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"update row is missing numeric metric {name}")
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError(f"non-finite update metric {name}")
                row[name] = numeric
            rows.append(row)
    if not rows:
        raise ValueError(f"no PPO update rows in {log_path}")
    return rows


def metric_summary(values: Sequence[float]) -> dict[str, float | int]:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("metric series must contain finite values")
    midpoint = max(1, len(values) // 2)
    second_half = values[midpoint:] or values[-1:]
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "first_half_mean": statistics.fmean(values[:midpoint]),
        "second_half_mean": statistics.fmean(second_half),
        "last": values[-1],
    }


def has_consecutive_threshold(
    values: Sequence[float], threshold: float, count: int
) -> bool:
    run = 0
    for value in values:
        run = run + 1 if value > threshold else 0
        if run >= count:
            return True
    return False


def classify_probe(lineages: Sequence[Mapping[str, object]]) -> dict[str, object]:
    safety_failures = [
        int(lineage["lineage_seed"])
        for lineage in lineages
        if not bool(lineage["safety_passed"])
    ]
    critic_unhealthy = [
        int(lineage["lineage_seed"])
        for lineage in lineages
        if float(lineage["metric_series"]["explained_variance"]["second_half_mean"])
        <= 0.0
    ]
    policy_update_alerts = [
        int(lineage["lineage_seed"])
        for lineage in lineages
        if bool(lineage["persistent_update_alerts"].get("approx_kl"))
        or bool(lineage["persistent_update_alerts"].get("clip_fraction"))
    ]
    gradient_clip_alerts = [
        int(lineage["lineage_seed"])
        for lineage in lineages
        if bool(lineage["persistent_update_alerts"].get("grad_clip_fraction"))
    ]
    if safety_failures:
        conclusion = "stop_numeric_or_safety_failure"
    elif len(critic_unhealthy) >= 4:
        conclusion = "critic_unhealthy_do_not_scale"
    elif len(policy_update_alerts) >= 4:
        conclusion = "ppo_update_unhealthy_run_minimal_ablation"
    elif len(gradient_clip_alerts) >= 4:
        conclusion = "gradient_clipping_high_requires_minimal_ablation"
    else:
        conclusion = "ppo_diagnostics_healthy_continue_to_gauntlet_and_league"
    return {
        "conclusion": conclusion,
        "safety_failure_lineages": safety_failures,
        "critic_nonpositive_second_half_lineages": critic_unhealthy,
        "persistent_policy_update_alert_lineages": policy_update_alerts,
        "persistent_gradient_clip_alert_lineages": gradient_clip_alerts,
        "scale_allowed_by_stage_1": conclusion.endswith("gauntlet_and_league"),
    }


def _training_command(
    lineage: Mapping[str, object], report_root: Path, shared_manifest: Path
) -> list[str]:
    seed = int(lineage["lineage_seed"])
    return [
        sys.executable,
        "-m",
        "scripts.train_ppo",
        "--resume",
        str(_repo_path(Path(str(lineage["source_checkpoint"])))),
        "--fork-master-seed",
        str(lineage["training_fork_seed"]),
        "--total-agent-steps",
        str(lineage["target_agent_steps"]),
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
        str(_repo_path(Path(str(lineage["output_checkpoint"])))),
        "--checkpoint-interval-agent-steps",
        "100000",
        "--metrics-output",
        str(_repo_path(report_root / "training" / f"seed_{seed}.json")),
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
        str(_repo_path(shared_manifest)),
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
    lineage: Mapping[str, object], report_root: Path
) -> list[str]:
    seed = int(lineage["lineage_seed"])
    return [
        sys.executable,
        "-m",
        "scripts.evaluate_ppo",
        str(_repo_path(Path(str(lineage["output_checkpoint"])))),
        "--seed-count",
        "1",
        "--max-agent-steps",
        "512",
        "--master-seed",
        str(lineage["evaluation_seed"]),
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
        str(_repo_path(Path(str(lineage["source_checkpoint"])))),
        "--output",
        str(_repo_path(report_root / "evaluations" / f"seed_{seed}.json")),
    ]


def _run_logged(command: Sequence[str], log_path: Path) -> float:
    resolved = _repo_path(log_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with resolved.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}; see {log_path}"
        )
    return elapsed


def _lineage_summary(lineage: Mapping[str, object], report_root: Path) -> dict[str, object]:
    seed = int(lineage["lineage_seed"])
    log_path = report_root / "training" / f"seed_{seed}.log"
    training = _read_json(report_root / "training" / f"seed_{seed}.json")
    evaluation = _read_json(report_root / "evaluations" / f"seed_{seed}.json")
    rows = parse_update_rows(log_path)
    series = {
        name: metric_summary([row[name] for row in rows]) for name in METRIC_NAMES
    }
    diagnostics = training["league_diagnostics"]
    evaluation_metrics = evaluation["metrics"]
    safety_passed = (
        bool(diagnostics["completed_without_exception"])
        and int(diagnostics["illegal_action_errors"]) == 0
        and int(diagnostics["action_mask_mismatch_errors"]) == 0
        and int(evaluation_metrics["illegal_actions"]) == 0
        and int(evaluation_metrics["action_mask_mismatches"]) == 0
    )
    persistent_alerts = {
        name: has_consecutive_threshold(
            [row[name] for row in rows],
            threshold,
            ALERT_CONSECUTIVE_UPDATES,
        )
        for name, threshold in ALERT_THRESHOLDS.items()
    }
    assignment_counts = training.get("completed_assignment_counts_by_opponent", {})
    matchup_statistics = training.get("matchup_statistics", {})
    episode_count = int(diagnostics["episode_count"])
    learner_wins = sum(
        int(row.get("learner_wins", 0))
        for row in matchup_statistics.values()
    )
    opponent_wins = sum(
        int(row.get("opponent_wins", 0))
        for row in matchup_statistics.values()
    )
    draws = max(0, episode_count - learner_wins - opponent_wins)
    return {
        "lineage_seed": seed,
        "training_fork_seed": lineage["training_fork_seed"],
        "evaluation_seed": lineage["evaluation_seed"],
        "source_checkpoint": lineage["source_checkpoint"],
        "output_checkpoint": lineage["output_checkpoint"],
        "output_checkpoint_sha256": _sha256_file(
            Path(str(lineage["output_checkpoint"]))
        ),
        "trained_agent_steps": training["trained_agent_steps"],
        "completed_agent_steps": training["completed_agent_steps"],
        "update_rows": len(rows),
        "agent_steps_per_second": training["agent_steps_per_second"],
        "episode_count": episode_count,
        "episode_return": {
            "learner_wins": learner_wins,
            "opponent_wins": opponent_wins,
            "draws_or_unresolved": draws,
            "mean_sparse_terminal_return": (
                (learner_wins - opponent_wins) / max(1, episode_count)
            ),
        },
        "mean_agent_steps_per_episode": diagnostics["mean_agent_steps_per_episode"],
        "truncated_episodes": diagnostics["truncated_episodes"],
        "truncation_rate": diagnostics["truncation_rate"],
        "opponent_assignment_counts": assignment_counts,
        "distinct_opponents_selected": len(assignment_counts),
        "metric_series": series,
        "persistent_update_alerts": persistent_alerts,
        "safety_passed": safety_passed,
        "evaluation_vs_own_source": {
            "games": evaluation_metrics["games"],
            "win_rate": evaluation_metrics["win_rate"],
            "confidence_interval_95": evaluation_metrics["confidence_interval_95"],
            "truncated_rate": evaluation_metrics["truncated_rate"],
        },
        "timing": training["timing"],
        "system_monitor_summary": training["system_monitor"]["summary"],
    }


def _write_markdown(summary: Mapping[str, object], path: Path) -> None:
    lines = [
        "# PPO/critic 短程诊断 v1",
        "",
        "本实验从同规则、同架构的六个 G1 checkpoint 出发，每条独立续训 "
        "100K agent steps。六条线共享冻结对手池，未加入奖励塑形、GRP、NFSP、"
        "搜索或人类数据。",
        "",
        "## 结果",
        "",
        "| Lineage | EV 后半段均值 | KL 最大值 | Clip 最大值 | 梯度裁剪最大值 | 对源 G1 胜率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lineage in summary["lineages"]:
        metrics = lineage["metric_series"]
        evaluation = lineage["evaluation_vs_own_source"]
        lines.append(
            f"| {lineage['lineage_seed']} | "
            f"{metrics['explained_variance']['second_half_mean']:.4f} | "
            f"{metrics['approx_kl']['maximum']:.4f} | "
            f"{metrics['clip_fraction']['maximum']:.4f} | "
            f"{metrics['grad_clip_fraction']['maximum']:.4f} | "
            f"{evaluation['win_rate']:.2%} |"
        )
    diagnosis = summary["diagnosis"]
    lines.extend([
        "",
        "## 自动诊断",
        "",
        f"- 结论代码：`{diagnosis['conclusion']}`",
        f"- critic 后半段 EV 非正：{diagnosis['critic_nonpositive_second_half_lineages']}",
        "- 连续 KL/policy clip 告警："
        f"{diagnosis['persistent_policy_update_alert_lineages']}",
        "- 连续梯度裁剪告警："
        f"{diagnosis['persistent_gradient_clip_alert_lineages']}",
        f"- 数值或安全失败：{diagnosis['safety_failure_lineages']}",
        "",
        "98 局对源模型评估只用于发现明显分化，不作为正式晋级依据。下一步应按"
        "结论进入冻结 gauntlet，或先做最小 critic/PPO 消融。",
        "",
        "机器可读结果：`data/reports/league_training/diagnostic_probe_v1/summary.json`。",
    ])
    resolved = _repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_probe(
    *,
    report_root: Path,
    checkpoint_root: Path,
    additional_agent_steps: int,
    lineage_limit: int | None,
    skip_evaluation: bool,
) -> None:
    selected_seeds = (
        LINEAGE_SEEDS
        if lineage_limit is None
        else LINEAGE_SEEDS[:lineage_limit]
    )
    manifest = prepare_experiment(
        report_root=report_root,
        checkpoint_root=checkpoint_root,
        additional_agent_steps=additional_agent_steps,
        lineage_seeds=selected_seeds,
    )
    shared_manifest = report_root / "shared_opponent_manifest.json"
    status_path = report_root / "run_status.json"
    status: dict[str, object] = {
        "schema_version": 1,
        "state": "running",
        "runner_pid": os.getpid(),
        "active_stage": "initializing",
        "active_lineage": None,
        "completed_training": [],
        "completed_evaluations": [],
        "error": "",
        "updated_at_epoch_seconds": time.time(),
    }

    def write_status() -> None:
        status["updated_at_epoch_seconds"] = time.time()
        _atomic_json(status_path, status)

    write_status()
    try:
        for lineage in manifest["lineages"]:
            seed = int(lineage["lineage_seed"])
            training_report = report_root / "training" / f"seed_{seed}.json"
            status["active_stage"] = "training"
            status["active_lineage"] = seed
            write_status()
            if not _repo_path(training_report).is_file():
                _run_logged(
                    _training_command(lineage, report_root, shared_manifest),
                    report_root / "training" / f"seed_{seed}.log",
                )
            parse_update_rows(report_root / "training" / f"seed_{seed}.log")
            status["completed_training"].append(seed)
            write_status()
        if not skip_evaluation:
            for lineage in manifest["lineages"]:
                seed = int(lineage["lineage_seed"])
                evaluation_report = report_root / "evaluations" / f"seed_{seed}.json"
                status["active_stage"] = "evaluation"
                status["active_lineage"] = seed
                write_status()
                if not _repo_path(evaluation_report).is_file():
                    _run_logged(
                        _evaluation_command(lineage, report_root),
                        report_root / "evaluations" / f"seed_{seed}.log",
                    )
                status["completed_evaluations"].append(seed)
                write_status()
            lineage_summaries = [
                _lineage_summary(lineage, report_root)
                for lineage in manifest["lineages"]
            ]
            summary: dict[str, object] = {
                "schema_version": 1,
                "report_kind": "ppo_diagnostic_probe_summary",
                "experiment_id": manifest["experiment_id"],
                "experiment_manifest_sha256": _sha256_file(
                    report_root / "experiment_manifest.json"
                ),
                "lineages": lineage_summaries,
                "diagnosis": classify_probe(lineage_summaries),
            }
            _atomic_json(report_root / "summary.json", summary)
            markdown_path = (
                Path("docs/experiments/ppo_diagnostic_probe_v1.md")
                if report_root == DEFAULT_REPORT_ROOT
                else report_root / "report.md"
            )
            _write_markdown(summary, markdown_path)
        status["state"] = "completed"
        status["active_stage"] = "completed"
        status["active_lineage"] = None
    except BaseException as error:
        status["state"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        write_status()
        raise
    write_status()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the serial six-lineage PPO/critic diagnostic probe."
    )
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument(
        "--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT
    )
    parser.add_argument("--additional-agent-steps", type=int, default=100_000)
    parser.add_argument("--lineage-limit", type=int, choices=range(1, 7))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args(argv)
    if args.additional_agent_steps <= 0:
        parser.error("additional-agent-steps must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.prepare_only:
        selected_seeds = (
            LINEAGE_SEEDS
            if args.lineage_limit is None
            else LINEAGE_SEEDS[: args.lineage_limit]
        )
        prepare_experiment(
            report_root=args.report_root,
            checkpoint_root=args.checkpoint_root,
            additional_agent_steps=args.additional_agent_steps,
            lineage_seeds=selected_seeds,
        )
        return 0
    run_probe(
        report_root=args.report_root,
        checkpoint_root=args.checkpoint_root,
        additional_agent_steps=args.additional_agent_steps,
        lineage_limit=args.lineage_limit,
        skip_evaluation=args.skip_evaluation,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
