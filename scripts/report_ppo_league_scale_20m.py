from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

from scripts.report_ppo_league_baseline import ROOT, render_json
from scripts.report_ppo_league_evolving import ACTIVE_SEEDS, _source
from scripts.report_ppo_league_scale_5m import (
    ACTIVE_MASS,
    CHECKPOINT_INTERVAL_AGENT_STEPS,
    CENTRAL_INFERENCE_BATCH_WAIT_MS,
    OPPONENT_MODEL_CACHE_MAX_MIB,
    OPPONENT_MODEL_CACHE_SIZE,
    PFSP_PAIR_GAMES,
    RECENT_MASS,
    ROLLOUT_WORKERS,
    ROLLOUT_WORKER_THREADS,
    ROOT_MASS,
)
from swb.rl.versioning import stable_json_sha256


REPORT_ROOT = Path("data/reports/league_training/scale_20m")
CONTRACT_OUTPUT = REPORT_ROOT / "contract.json"
SCHEDULE_OUTPUT = REPORT_ROOT / "schedule.json"
SOURCE_POPULATION_OUTPUT = (
    REPORT_ROOT / "source_generation_008_population_manifest.json"
)
SOURCE_LINEAGE_MANIFEST_DIRECTORY = (
    REPORT_ROOT / "generations/generation_008/lineage_manifests"
)
SOURCE_ACTIVE_PAYOFF_OUTPUT = (
    REPORT_ROOT / "generations/generation_008/active_payoff.json"
)
SOURCE_POPULATION_INPUT = Path(
    "data/reports/league_training/scale_5m/generations/"
    "generation_008/population_manifest.json"
)

SOURCE_GENERATION = 8
FINAL_GENERATION = 21
SOURCE_NOMINAL_MILLIONS = 7.0
FINAL_NOMINAL_MILLIONS = 20.0
NOMINAL_GENERATION_AGENT_STEPS = 1_000_000
SOURCE_PAYOFF_MASTER_SEED = 20263008
PAYOFF_MASTER_SEEDS = {
    generation: 20263000 + generation
    for generation in range(SOURCE_GENERATION + 1, FINAL_GENERATION)
}


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _json(path: Path) -> dict[str, object]:
    return json.loads(_repo_path(path).read_text(encoding="utf-8"))


def _active_by_seed(
    population: Mapping[str, object],
) -> dict[int, Mapping[str, object]]:
    active = {
        int(row["policy_seed"]): row
        for row in population["entries"]  # type: ignore[index]
        if row["role"] == "active_latest"
    }
    if set(active) != set(ACTIVE_SEEDS):
        raise ValueError("20M source population requires six G8 lineages")
    return active


def build_source_population() -> dict[str, object]:
    source = _json(SOURCE_POPULATION_INPUT)
    if int(source["generation"]) != SOURCE_GENERATION:
        raise ValueError("20M continuation source must be generation 8")
    active = _active_by_seed(source)
    roles = {
        role: sum(
            1
            for row in source["entries"]  # type: ignore[index]
            if row["role"] == role
        )
        for role in (
            "active_latest",
            "recent_archive",
            "root_archive",
            "evaluation_anchor",
        )
    }
    if roles != {
        "active_latest": 6,
        "recent_archive": 6,
        "root_archive": 6,
        "evaluation_anchor": 3,
    }:
        raise ValueError(f"unexpected 7M population roles: {roles}")
    for seed, row in active.items():
        checkpoint = _repo_path(Path(str(row["checkpoint_path"])))
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"missing G8 source checkpoint for seed {seed}: {checkpoint}"
            )
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_population_manifest",
        "immutable": True,
        "path_base": "repository_root",
        "generation": SOURCE_GENERATION,
        "selection_mode": "learner_specific_hard_70_recent20_root10",
        "contract": source["contract"],
        "source_generation": int(source["source_generation"]),
        "sources": {
            "frozen_7m_population": _source(SOURCE_POPULATION_INPUT),
        },
        "entries": source["entries"],
        "summary": source["summary"],
    }


def build_contract() -> dict[str, object]:
    population = build_source_population()
    active = _active_by_seed(population)
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_scale_only_20m_contract",
        "immutable": True,
        "purpose": (
            "continue all six frozen G8 lineages from nominal 7M to 20M "
            "before the next strength judgment"
        ),
        "source_generation": SOURCE_GENERATION,
        "final_generation": FINAL_GENERATION,
        "lineages": [
            {
                "lineage_id": f"lineage_{seed}",
                "policy_seed": seed,
                "source_checkpoint_path": active[seed]["checkpoint_path"],
                "source_checkpoint_sha256": active[seed][
                    "checkpoint_sha256"
                ],
                "source_agent_steps": active[seed]["training_steps"],
            }
            for seed in ACTIVE_SEEDS
        ],
        "generation_barrier": {
            "all_six_read_same_frozen_source": True,
            "same_generation_visibility": False,
            "publish_requires_all_six_technical_success": True,
            "quality_gate": "disabled",
        },
        "cadence": {
            "nominal_generation_steps": NOMINAL_GENERATION_AGENT_STEPS,
            "source_pfsp_refresh_at_nominal_millions": (
                SOURCE_NOMINAL_MILLIONS
            ),
            "pfsp_refresh_after_target_nominal_millions": [
                float(value)
                for value in range(8, 20)
            ],
            "checkpoint_interval_agent_steps": (
                CHECKPOINT_INTERVAL_AGENT_STEPS
            ),
            "final_stop_nominal_millions": FINAL_NOMINAL_MILLIONS,
        },
        "opponent_distribution": {
            "active_latest_fraction": ACTIVE_MASS,
            "active_sampler": "hard",
            "active_epsilon_floor": 0.02,
            "active_maximum_probability": 0.35,
            "active_hard_alpha": 1.0,
            "recent_archive_fraction": RECENT_MASS,
            "root_archive_fraction": ROOT_MASS,
            "sub_1m_checkpoints_positive_weight": False,
            "current_random_fixed_weight": 0.0,
        },
        "pfsp_refresh": {
            "source_refresh_required": True,
            "source_master_seed": SOURCE_PAYOFF_MASTER_SEED,
            "unique_pairs": 15,
            "games_per_pair": PFSP_PAIR_GAMES,
            "games_per_refresh": 15 * PFSP_PAIR_GAMES,
            "full_7x7_both_positions": True,
            "used_as_quality_gate": False,
        },
        "disabled_quality_work": [
            "fixed_parent_validation",
            "nondegradation_gate",
            "minimum_generation_gain_gate",
            "plateau_early_stop",
            "archive_forgetting_audit",
            "intermediate_frozen_gauntlet",
            "system_resource_monitor",
            "zero_truncation_stop_gate",
        ],
        "retained_technical_safety": [
            "checkpoint_hash_and_resume_validation",
            "finite_training_metrics",
            "zero_illegal_actions",
            "zero_action_mask_mismatches",
            "truncation_metrics_recorded_without_stopping",
            "all_six_lineage_barrier",
        ],
        "frozen_training_semantics": {
            "observation": "v4.1",
            "policy_architecture": "entity_action_v1",
            "sparse_terminal_reward": True,
            "rollout_steps": 2048,
            "sequence_length": 32,
            "minibatch_sequences": 8,
            "update_epochs": 2,
            "learning_rate": 0.0001,
            "entropy_coefficient": 0.01,
            "max_grad_norm": 0.5,
            "max_episode_agent_steps": 256,
            "classes": list(range(1, 8)),
        },
        "runtime_configuration": {
            "python_environment": ".venv",
            "rollout_workers": ROLLOUT_WORKERS,
            "worker_torch_threads": ROLLOUT_WORKER_THREADS,
            "central_inference_batch_wait_ms": (
                CENTRAL_INFERENCE_BATCH_WAIT_MS
            ),
            "compile_central_inference": True,
            "opponent_batching_mode": "episode_seed_clustered",
            "opponent_model_cache_size": OPPONENT_MODEL_CACHE_SIZE,
            "opponent_model_cache_max_mib": (
                OPPONENT_MODEL_CACHE_MAX_MIB
            ),
        },
        "sources": population["sources"],
    }


def build_schedule() -> dict[str, object]:
    contract = build_contract()
    source_steps = {
        int(row["policy_seed"]): int(row["source_agent_steps"])
        for row in contract["lineages"]  # type: ignore[index]
    }
    transitions = []
    for generation in range(SOURCE_GENERATION + 1, FINAL_GENERATION + 1):
        offset = (generation - SOURCE_GENERATION) * (
            NOMINAL_GENERATION_AGENT_STEPS
        )
        target_nominal = SOURCE_NOMINAL_MILLIONS + (
            generation - SOURCE_GENERATION
        )
        transitions.append({
            "source_generation": generation - 1,
            "target_generation": generation,
            "source_nominal_millions": target_nominal - 1.0,
            "target_nominal_millions": target_nominal,
            "pfsp_refresh_after": generation < FINAL_GENERATION,
            "payoff_master_seed": PAYOFF_MASTER_SEEDS.get(generation),
            "lineages": [
                {
                    "lineage_id": f"lineage_{seed}",
                    "policy_seed": seed,
                    "target_agent_steps": source_steps[seed] + offset,
                }
                for seed in ACTIVE_SEEDS
            ],
        })
    exact_additional = sum(
        int(row["target_agent_steps"]) - source_steps[int(row["policy_seed"])]
        for row in transitions[-1]["lineages"]
    )
    refreshes = 1 + sum(
        int(bool(row["pfsp_refresh_after"])) for row in transitions
    )
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_scale_only_20m_schedule",
        "immutable": True,
        "source_generation": SOURCE_GENERATION,
        "final_generation": FINAL_GENERATION,
        "source_pfsp_refresh": {
            "generation": SOURCE_GENERATION,
            "master_seed": SOURCE_PAYOFF_MASTER_SEED,
            "games": 15 * PFSP_PAIR_GAMES,
        },
        "transitions": transitions,
        "budget": {
            "lineages": 6,
            "nominal_additional_agent_steps": 78_000_000,
            "exact_additional_agent_steps_from_current_checkpoints": (
                exact_additional
            ),
            "pfsp_refreshes": refreshes,
            "pfsp_refresh_games": refreshes * 15 * PFSP_PAIR_GAMES,
            "quality_validation_games": 0,
            "archive_audit_games": 0,
        },
        "sources": {
            "contract_payload_sha256": stable_json_sha256(contract),
            "source_population_payload_sha256": stable_json_sha256(
                build_source_population()
            ),
        },
    }


def _artifacts() -> dict[Path, bytes]:
    population = build_source_population()
    return {
        CONTRACT_OUTPUT: render_json(build_contract()),
        SCHEDULE_OUTPUT: render_json(build_schedule()),
        SOURCE_POPULATION_OUTPUT: render_json(population),
    }


def write_artifacts() -> None:
    for path, data in _artifacts().items():
        output = _repo_path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the six-lineage 7M-to-20M scale-only contract."
    )
    parser.add_argument("--write", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.write:
        write_artifacts()
    else:
        for path, data in _artifacts().items():
            print(f"{path}: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
