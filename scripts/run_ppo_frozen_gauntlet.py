from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_ROOT = Path(
    "data/reports/league_training/frozen_gauntlet_v1"
)
GENERATION_ZERO_MANIFEST = Path(
    "data/reports/league_training/generation_000_manifest.json"
)
GENERATION_ONE_MANIFEST = Path(
    "data/reports/league_training/generations/generation_001/"
    "population_manifest.json"
)
G2_PUBLIC_SUMMARY = Path(
    "data/reports/league_training/g2_public_summary.json"
)
LINEAGE_SEEDS = tuple(range(20260903, 20260909))
MASTER_SEED = 20262001
GAMES_PER_JOB = 98
DEADLINE_LOCAL = "2026-08-07T08:25:00+08:00"


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(_repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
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


def _source_models() -> list[dict[str, object]]:
    generation_zero = _read_json(GENERATION_ZERO_MANIFEST)
    generation_one = _read_json(GENERATION_ONE_MANIFEST)
    g2 = _read_json(G2_PUBLIC_SUMMARY)
    models: list[dict[str, object]] = []
    for generation, payload, role in (
        (0, generation_zero, "candidate_final"),
        (1, generation_one, "active_latest"),
    ):
        entries = [
            row for row in payload["entries"] if row.get("role") == role
        ]
        if tuple(sorted(int(row["policy_seed"]) for row in entries)) != LINEAGE_SEEDS:
            raise ValueError(f"generation {generation} does not contain six lineages")
        for row in entries:
            seed = int(row["policy_seed"])
            models.append({
                "model_id": f"g{generation}_seed_{seed}",
                "generation": generation,
                "lineage_seed": seed,
                "training_steps": int(row["training_steps"]),
                "checkpoint_path": str(row["checkpoint_path"]),
                "checkpoint_sha256": str(row["checkpoint_sha256"]),
                "source_role": str(row["role"]),
            })
    g2_rows = g2["training"]["lineages"]
    if tuple(sorted(int(row["seed"]) for row in g2_rows)) != LINEAGE_SEEDS:
        raise ValueError("G2 public summary does not contain six lineages")
    for row in g2_rows:
        seed = int(row["seed"])
        models.append({
            "model_id": f"g2_seed_{seed}",
            "generation": 2,
            "lineage_seed": seed,
            "training_steps": int(row["final_agent_steps"]),
            "checkpoint_path": (
                "data/checkpoints/ppo_evolving_league/generation_002/"
                f"seed_{seed}/final.pt"
            ),
            "checkpoint_sha256": str(row["checkpoint_sha256"]),
            "source_role": "unpromoted_g2_candidate",
        })
    models.sort(key=lambda row: (int(row["generation"]), int(row["lineage_seed"])))
    if len(models) != 18 or len({row["model_id"] for row in models}) != 18:
        raise ValueError("gauntlet requires 18 unique G0/G1/G2 models")
    for model in models:
        checkpoint = Path(str(model["checkpoint_path"]))
        if not _repo_path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        if _sha256_file(checkpoint) != model["checkpoint_sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {model['model_id']}")
    return models


def build_jobs(models: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    jobs: list[dict[str, object]] = []
    seen: set[str] = set()

    def append(learner: Mapping[str, object], opponent: Mapping[str, object] | None) -> None:
        opponent_id = "random_legal" if opponent is None else str(opponent["model_id"])
        job_id = f"{learner['model_id']}__vs__{opponent_id}"
        if job_id in seen:
            return
        seen.add(job_id)
        jobs.append({
            "job_id": job_id,
            "learner_id": learner["model_id"],
            "learner_generation": learner["generation"],
            "learner_checkpoint": learner["checkpoint_path"],
            "opponent_id": opponent_id,
            "opponent_generation": None if opponent is None else opponent["generation"],
            "opponent_checkpoint": None if opponent is None else opponent["checkpoint_path"],
        })

    # Produce useful absolute-strength evidence early if the deadline interrupts
    # the full matrix: lower-bound checks, then the key cross-generation blocks.
    for learner in models:
        append(learner, None)
    for learner_generation, opponent_generation in (
        (1, 0), (2, 0), (2, 1), (0, 1), (0, 2), (1, 2)
    ):
        for learner in models:
            if learner["generation"] != learner_generation:
                continue
            for opponent in models:
                if opponent["generation"] == opponent_generation:
                    append(learner, opponent)
    for learner in models:
        for opponent in models:
            append(learner, opponent)
    if len(jobs) != 342:
        raise AssertionError(f"expected 342 gauntlet jobs, got {len(jobs)}")
    return jobs


def prepare_experiment(
    report_root: Path = DEFAULT_REPORT_ROOT,
) -> dict[str, object]:
    models = _source_models()
    jobs = build_jobs(models)
    contract = _read_json(GENERATION_ONE_MANIFEST)["contract"]
    source_files = (
        Path("scripts/evaluate_ppo.py"),
        Path("scripts/run_ppo_frozen_gauntlet.py"),
        Path("swb/rl/evaluation.py"),
        Path("swb/rl/checkpoint.py"),
    )
    manifest: dict[str, object] = {
        "schema_version": 1,
        "report_kind": "ppo_frozen_gauntlet_manifest",
        "experiment_id": "frozen_gauntlet_v1",
        "immutable": True,
        "purpose": (
            "measure absolute and cross-generation strength independently of "
            "the mutable League training distribution"
        ),
        "code": {
            "git_commit": _git_output("rev-parse", "HEAD"),
            "git_branch": _git_output("branch", "--show-current"),
            "source_file_sha256": {
                str(path).replace("\\", "/"): _sha256_file(path)
                for path in source_files
            },
        },
        "contract": contract,
        "source_manifests": [
            {"path": str(path).replace("\\", "/"), "sha256": _sha256_file(path)}
            for path in (
                GENERATION_ZERO_MANIFEST,
                GENERATION_ONE_MANIFEST,
                G2_PUBLIC_SUMMARY,
            )
        ],
        "models": models,
        "evaluation": {
            "data_partition": "final_frozen_gauntlet",
            "master_seed": MASTER_SEED,
            "seed_count": 1,
            "games_per_job": GAMES_PER_JOB,
            "class_ids": list(range(1, 8)),
            "full_matchup_matrix": True,
            "mirrored_player_positions": True,
            "max_agent_steps": 512,
            "match_setup": "official",
            "device": "cuda",
            "checkpoint_pair_jobs": 324,
            "random_legal_lower_bound_jobs": 18,
            "total_jobs": len(jobs),
            "total_planned_games": len(jobs) * GAMES_PER_JOB,
            "deadline_local": DEADLINE_LOCAL,
            "deadline_behavior": (
                "finish current job, start no new job, then write a partial summary"
            ),
        },
        "statistics": {
            "raw_directed_score_matrix": True,
            "reciprocity_adjusted_zero_sum_matrix": True,
            "generation_blocks": True,
            "fixed_g0_anchor_population_scores": True,
            "lineage_cluster_bootstrap_repeats": 10_000,
            "lineage_cluster_bootstrap_seed": MASTER_SEED,
            "reported_population_statistics": [
                "mean", "median", "trim-one-each-tail IQM proxy", "95% CI"
            ],
        },
        "limitations": {
            "deterministic_rule_bot": "not_implemented_yet",
            "random_legal": "pipeline lower bound only; never an advancement gate",
            "games_per_job": "98-game screen; close promotion decisions still need 196",
            "final_seed_reuse": "prohibited for PFSP weighting and hyperparameter tuning",
        },
        "job_order": [str(job["job_id"]) for job in jobs],
    }
    manifest_path = report_root / "manifest.json"
    if _repo_path(manifest_path).exists():
        existing = _read_json(manifest_path)
        # The contract is normally committed after it is generated, so HEAD
        # advances once without changing any frozen evaluator source. Preserve
        # the recorded parent commit while still requiring every source hash,
        # model hash, job, seed, and statistic to remain byte-identical.
        manifest["code"]["git_commit"] = existing["code"]["git_commit"]
        if existing != manifest:
            raise ValueError(f"immutable gauntlet manifest differs: {manifest_path}")
        return existing
    else:
        _atomic_json(manifest_path, manifest)
    return manifest


def _evaluation_command(job: Mapping[str, object], output: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.evaluate_ppo",
        str(_repo_path(Path(str(job["learner_checkpoint"])))),
        "--seed-count",
        "1",
        "--max-agent-steps",
        "512",
        "--master-seed",
        str(MASTER_SEED),
        "--device",
        "cuda",
        "--classes",
        "1", "2", "3", "4", "5", "6", "7",
        "--full-matchup-matrix",
        "--opponent",
        "random_legal" if job["opponent_checkpoint"] is None else "historical",
    ]
    if job["opponent_checkpoint"] is not None:
        command.extend([
            "--opponent-checkpoint",
            str(_repo_path(Path(str(job["opponent_checkpoint"])))),
        ])
    command.extend(["--output", str(_repo_path(output))])
    return command


def _run_job(job: Mapping[str, object], report_root: Path) -> None:
    output = report_root / "evaluations" / f"{job['job_id']}.json"
    log = output.with_suffix(".log")
    resolved_log = _repo_path(log)
    resolved_log.parent.mkdir(parents=True, exist_ok=True)
    with resolved_log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            _evaluation_command(job, output),
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"{job['job_id']} exited {result.returncode}; see {log}"
        )


def _report_row(job: Mapping[str, object], report_root: Path) -> dict[str, object]:
    path = report_root / "evaluations" / f"{job['job_id']}.json"
    report = _read_json(path)
    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or int(metrics.get("games", -1)) != GAMES_PER_JOB:
        raise ValueError(f"{job['job_id']} did not produce {GAMES_PER_JOB} games")
    safety_values = (
        int(metrics.get("illegal_actions", -1)),
        int(metrics.get("action_mask_mismatches", -1)),
        int(metrics.get("truncated", -1)),
    )
    if safety_values != (0, 0, 0):
        raise ValueError(f"safety failure in {job['job_id']}: {safety_values}")
    win_rate = float(metrics["win_rate"])
    if not math.isfinite(win_rate):
        raise ValueError(f"non-finite win rate in {job['job_id']}")
    return {
        "job_id": job["job_id"],
        "learner_id": job["learner_id"],
        "learner_generation": job["learner_generation"],
        "opponent_id": job["opponent_id"],
        "opponent_generation": job["opponent_generation"],
        "games": GAMES_PER_JOB,
        "wins": round(win_rate * GAMES_PER_JOB),
        "win_rate": win_rate,
        "confidence_interval_95": metrics["confidence_interval_95"],
        "average_turn": metrics["average_turn"],
        "average_agent_steps": metrics["average_agent_steps"],
        "per_matchup": metrics["per_matchup"],
        "report_sha256": _sha256_file(path),
    }


def _wilson_interval(wins: int, games: int) -> list[float]:
    if games <= 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    rate = wins / games
    denominator = 1.0 + z * z / games
    center = (rate + z * z / (2 * games)) / denominator
    radius = z * math.sqrt(
        rate * (1.0 - rate) / games + z * z / (4 * games * games)
    ) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _iqm_proxy(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if len(ordered) >= 4:
        ordered = ordered[1:-1]
    return statistics.fmean(ordered)


def _bootstrap_mean_ci(values: Sequence[float], seed: int) -> list[float]:
    if not values:
        return [0.0, 1.0]
    rng = random.Random(seed)
    samples = sorted(
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(10_000)
    )
    return [samples[249], samples[9749]]


def adjusted_pair_score(
    forward: float | None, reverse: float | None
) -> float | None:
    if forward is None and reverse is None:
        return None
    if forward is None:
        return 1.0 - float(reverse)
    if reverse is None:
        return float(forward)
    return (float(forward) + 1.0 - float(reverse)) / 2.0


def summarize(
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
    *,
    completed_state: str,
) -> dict[str, object]:
    models = list(manifest["models"])
    model_ids = [str(model["model_id"]) for model in models]
    model_by_id = {str(model["model_id"]): model for model in models}
    raw = {
        (str(row["learner_id"]), str(row["opponent_id"])): float(row["win_rate"])
        for row in rows
    }
    raw_matrix = [
        [raw.get((learner, opponent)) for opponent in model_ids]
        for learner in model_ids
    ]
    adjusted_matrix: list[list[float | None]] = []
    reciprocity = []
    for learner in model_ids:
        adjusted_row = []
        for opponent in model_ids:
            if learner == opponent:
                adjusted_row.append(0.5 if (learner, opponent) in raw else None)
            else:
                forward = raw.get((learner, opponent))
                reverse = raw.get((opponent, learner))
                adjusted_row.append(adjusted_pair_score(forward, reverse))
                if learner < opponent and forward is not None and reverse is not None:
                    reciprocity.append(abs(forward + reverse - 1.0))
        adjusted_matrix.append(adjusted_row)

    generation_blocks = []
    for learner_generation in range(3):
        for opponent_generation in range(3):
            selected = [
                row for row in rows
                if row["learner_generation"] == learner_generation
                and row["opponent_generation"] == opponent_generation
            ]
            wins = sum(int(row["wins"]) for row in selected)
            games = sum(int(row["games"]) for row in selected)
            class_cells = {}
            for row in selected:
                for cell_id, cell in row["per_matchup"].items():
                    bucket = class_cells.setdefault(cell_id, {"wins": 0, "games": 0})
                    cell_games = int(cell["games"])
                    bucket["games"] += cell_games
                    bucket["wins"] += round(float(cell["win_rate"]) * cell_games)
            class_rates = {
                cell_id: value["wins"] / value["games"]
                for cell_id, value in class_cells.items() if value["games"]
            }
            generation_blocks.append({
                "learner_generation": learner_generation,
                "opponent_generation": opponent_generation,
                "completed_jobs": len(selected),
                "expected_jobs": 36,
                "games": games,
                "wins": wins,
                "win_rate": None if games == 0 else wins / games,
                "confidence_interval_95": None if games == 0 else _wilson_interval(wins, games),
                "worst_class_matchup": (
                    None if not class_rates else min(class_rates, key=class_rates.get)
                ),
                "worst_class_matchup_win_rate": (
                    None if not class_rates else min(class_rates.values())
                ),
            })

    per_model = []
    g0_ids = [model_id for model_id in model_ids if model_by_id[model_id]["generation"] == 0]
    scores_vs_g0: dict[str, float] = {}
    for model_id in model_ids:
        generation_scores = {}
        for generation in range(3):
            opponents = [
                opponent_id for opponent_id in model_ids
                if model_by_id[opponent_id]["generation"] == generation
            ]
            values = [raw[(model_id, opponent)] for opponent in opponents if (model_id, opponent) in raw]
            generation_scores[str(generation)] = None if not values else statistics.fmean(values)
        g0_values = [raw[(model_id, opponent)] for opponent in g0_ids if (model_id, opponent) in raw]
        if len(g0_values) == 6:
            scores_vs_g0[model_id] = statistics.fmean(g0_values)
        checkpoint_values = [
            value for (learner, opponent), value in raw.items()
            if learner == model_id and opponent != "random_legal"
        ]
        worst = min(
            ((opponent, raw[(model_id, opponent)]) for opponent in model_ids if (model_id, opponent) in raw),
            key=lambda item: item[1],
            default=None,
        )
        per_model.append({
            "model_id": model_id,
            "generation": model_by_id[model_id]["generation"],
            "lineage_seed": model_by_id[model_id]["lineage_seed"],
            "mean_vs_generation": generation_scores,
            "mean_vs_g0_frozen_population": scores_vs_g0.get(model_id),
            "mean_vs_all_checkpoints": (
                None if not checkpoint_values else statistics.fmean(checkpoint_values)
            ),
            "random_legal_win_rate": raw.get((model_id, "random_legal")),
            "worst_checkpoint_opponent": None if worst is None else worst[0],
            "worst_checkpoint_win_rate": None if worst is None else worst[1],
        })

    absolute_generation = []
    for generation in range(3):
        values = [
            scores_vs_g0[str(model["model_id"])]
            for model in models
            if model["generation"] == generation
            and str(model["model_id"]) in scores_vs_g0
        ]
        absolute_generation.append({
            "generation": generation,
            "completed_lineages": len(values),
            "mean_vs_g0_population": None if not values else statistics.fmean(values),
            "median_vs_g0_population": None if not values else statistics.median(values),
            "iqm_proxy_vs_g0_population": None if not values else _iqm_proxy(values),
            "lineage_bootstrap_mean_ci_95": (
                None if len(values) != 6 else _bootstrap_mean_ci(values, MASTER_SEED + generation)
            ),
            "performance_profile": {
                str(threshold): (
                    None if not values else sum(value >= threshold for value in values) / len(values)
                )
                for threshold in (0.45, 0.50, 0.55, 0.60)
            },
        })

    lineage_deltas = []
    for earlier, later in ((0, 1), (1, 2)):
        deltas = []
        by_seed = []
        for seed in LINEAGE_SEEDS:
            earlier_id = f"g{earlier}_seed_{seed}"
            later_id = f"g{later}_seed_{seed}"
            if earlier_id in scores_vs_g0 and later_id in scores_vs_g0:
                delta = scores_vs_g0[later_id] - scores_vs_g0[earlier_id]
                deltas.append(delta)
                by_seed.append({"lineage_seed": seed, "delta": delta})
        lineage_deltas.append({
            "comparison": f"g{later}_minus_g{earlier}_vs_g0_population",
            "completed_pairs": len(deltas),
            "mean_delta": None if not deltas else statistics.fmean(deltas),
            "paired_lineage_bootstrap_ci_95": (
                None if len(deltas) != 6 else _bootstrap_mean_ci(deltas, MASTER_SEED + later * 10)
            ),
            "by_lineage": by_seed,
        })

    random_rows = [row for row in rows if row["opponent_id"] == "random_legal"]
    return {
        "schema_version": 1,
        "report_kind": "ppo_frozen_gauntlet_summary",
        "experiment_id": manifest["experiment_id"],
        "state": completed_state,
        "expected_job_count": int(manifest["evaluation"]["total_jobs"]),
        "completed_job_count": len(rows),
        "completed_game_count": len(rows) * GAMES_PER_JOB,
        "safety": {
            "illegal_actions": 0,
            "action_mask_mismatches": 0,
            "truncated": 0,
            "validated_reports": len(rows),
        },
        "model_ids": model_ids,
        "raw_directed_score_matrix": raw_matrix,
        "reciprocity_adjusted_score_matrix": adjusted_matrix,
        "reciprocity": {
            "completed_unordered_pairs": len(reciprocity),
            "mean_absolute_deviation": None if not reciprocity else statistics.fmean(reciprocity),
            "maximum_absolute_deviation": None if not reciprocity else max(reciprocity),
        },
        "generation_blocks": generation_blocks,
        "absolute_strength_vs_frozen_g0_population": absolute_generation,
        "paired_generation_deltas": lineage_deltas,
        "per_model": per_model,
        "random_legal_lower_bound": {
            "completed_models": len(random_rows),
            "mean_win_rate": (
                None if not random_rows else statistics.fmean(float(row["win_rate"]) for row in random_rows)
            ),
        },
        "limitations": manifest["limitations"],
    }


def _write_markdown(summary: Mapping[str, object], path: Path) -> None:
    lines = [
        "# 冻结绝对强度 Gauntlet v1",
        "",
        f"状态：`{summary['state']}`；完成 {summary['completed_job_count']}/"
        f"{summary['expected_job_count']} 组、{summary['completed_game_count']} 局。",
        "",
        "## Generation 有向胜率",
        "",
        "| Learner \\ Opponent | G0 | G1 | G2 |",
        "|---|---:|---:|---:|",
    ]
    blocks = {
        (row["learner_generation"], row["opponent_generation"]): row
        for row in summary["generation_blocks"]
    }
    for learner in range(3):
        cells = []
        for opponent in range(3):
            row = blocks[(learner, opponent)]
            cells.append("—" if row["win_rate"] is None else f"{row['win_rate']:.2%}")
        lines.append(f"| G{learner} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## 对冻结 G0 population 的绝对分数",
        "",
        "| Generation | Mean | Median | IQM proxy | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in summary["absolute_strength_vs_frozen_g0_population"]:
        ci = row["lineage_bootstrap_mean_ci_95"]
        mean = row["mean_vs_g0_population"]
        lines.append(
            f"| G{row['generation']} | "
            + ("— | — | — | — |" if mean is None else (
                f"{mean:.2%} | {row['median_vs_g0_population']:.2%} | "
                f"{row['iqm_proxy_vs_g0_population']:.2%} | "
                + ("— |" if ci is None else f"{ci[0]:.2%}–{ci[1]:.2%} |")
            ))
        )
    lines.extend([
        "",
        "## 安全与限制",
        "",
        f"- 非法动作：{summary['safety']['illegal_actions']}；mask mismatch："
        f"{summary['safety']['action_mask_mismatches']}；截断：{summary['safety']['truncated']}。",
        "- 98 局/格用于建立完整尺子；接近晋级门的比较仍需补到 196 局。",
        "- random legal 只作管线下限；确定性规则 bot 尚待实现。",
        "- 本次 seed 属于最终 gauntlet 分区，禁止用于 PFSP 配权或调参。",
        "",
        "机器结果：`data/reports/league_training/frozen_gauntlet_v1/summary.json`。",
    ])
    resolved = _repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_queue(report_root: Path, *, deadline_local: str = DEADLINE_LOCAL) -> None:
    manifest = prepare_experiment(report_root)
    jobs = build_jobs(manifest["models"])
    deadline = datetime.fromisoformat(deadline_local)
    status_path = report_root / "run_status.json"
    status: dict[str, object] = {
        "schema_version": 1,
        "state": "running",
        "runner_pid": os.getpid(),
        "active_job": "",
        "completed_job_count": 0,
        "expected_job_count": len(jobs),
        "completed_game_count": 0,
        "deadline_local": deadline_local,
        "error": "",
    }

    def write_status() -> None:
        status["updated_at_epoch_seconds"] = time.time()
        _atomic_json(status_path, status)

    write_status()
    rows: list[dict[str, object]] = []
    final_state = "completed"
    try:
        for job in jobs:
            output = report_root / "evaluations" / f"{job['job_id']}.json"
            if datetime.now().astimezone() >= deadline and not _repo_path(output).is_file():
                final_state = "deadline_partial"
                break
            status["active_job"] = job["job_id"]
            write_status()
            if not _repo_path(output).is_file():
                _run_job(job, report_root)
            rows.append(_report_row(job, report_root))
            status["completed_job_count"] = len(rows)
            status["completed_game_count"] = len(rows) * GAMES_PER_JOB
            _atomic_json(report_root / "progress_rows.json", {"rows": rows})
            write_status()
        summary = summarize(manifest, rows, completed_state=final_state)
        _atomic_json(report_root / "summary.json", summary)
        _write_markdown(summary, Path("docs/experiments/frozen_gauntlet_v1.md"))
        status["state"] = final_state
        status["active_job"] = ""
    except BaseException as error:
        status["state"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        if rows:
            summary = summarize(manifest, rows, completed_state="failed_partial")
            _atomic_json(report_root / "summary.json", summary)
            _write_markdown(summary, Path("docs/experiments/frozen_gauntlet_v1.md"))
        write_status()
        raise
    write_status()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the resumable G0/G1/G2 frozen PPO gauntlet."
    )
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--deadline-local", default=DEADLINE_LOCAL)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.prepare_only:
        prepare_experiment(args.report_root)
    else:
        run_queue(args.report_root, deadline_local=args.deadline_local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
