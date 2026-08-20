from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from scripts.report_ppo_league_baseline import ROOT, render_json
from scripts.report_ppo_league_evolving import (
    ACTIVE_SEEDS,
    GENERATION_ZERO_MANIFEST,
    _relative,
    _selection_audit,
    _source,
)
from scripts.run_ppo_league_generations import _checkpoint_entry
from swb.rl.pfsp import PayoffEstimate, compute_pfsp_distribution
from swb.rl.versioning import stable_json_sha256


REPORT_ROOT = Path("data/reports/league_training/scale_5m")
CONTRACT_OUTPUT = REPORT_ROOT / "contract.json"
SCHEDULE_OUTPUT = REPORT_ROOT / "schedule.json"
SOURCE_POPULATION_OUTPUT = (
    REPORT_ROOT / "source_generation_002_population_manifest.json"
)
SOURCE_LINEAGE_MANIFEST_DIRECTORY = (
    REPORT_ROOT / "source_generation_002_lineage_manifests"
)

G0_MANIFEST = GENERATION_ZERO_MANIFEST
G1_POPULATION = Path(
    "data/reports/league_training/generations/generation_001/"
    "population_manifest.json"
)
G2_ACTIVE_PAYOFF = Path(
    "data/reports/league_training/generations/generation_002/"
    "active_payoff.json"
)
G2_CHECKPOINT_ROOT = Path(
    "data/checkpoints/ppo_evolving_league/generation_002"
)
EVALUATION_PROTOCOL = Path(
    "data/reports/league_training/evaluation_protocol.json"
)

SOURCE_GENERATION = 2
FINAL_GENERATION = 8
ACTIVE_MASS = 0.70
RECENT_MASS = 0.20
ROOT_MASS = 0.10
PFSP_PAIR_GAMES = 98
CHECKPOINT_INTERVAL_AGENT_STEPS = 250_000
ROLLOUT_WORKERS = 18
ROLLOUT_WORKER_THREADS = 1
CENTRAL_INFERENCE_BATCH_WAIT_MS = 3.0
OPPONENT_MODEL_CACHE_SIZE = 7
OPPONENT_MODEL_CACHE_MAX_MIB = 512
PAYOFF_MASTER_SEEDS = {
    3: 20261005,
    4: 20261006,
    5: 20261007,
    6: 20261008,
    7: 20261009,
}
NOMINAL_TARGETS = {
    3: 2.5,
    4: 3.5,
    5: 4.5,
    6: 5.5,
    7: 6.5,
    8: 7.0,
}
ROOT_STEP_OFFSETS = {
    3: 1_500_000,
    4: 2_500_000,
    5: 3_500_000,
    6: 4_500_000,
    7: 5_500_000,
    8: 6_000_000,
}


def _repo_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _json(path: str | Path) -> dict[str, object]:
    return json.loads(_repo_path(path).read_text(encoding="utf-8"))


def _entries_by_seed(
    manifest: Mapping[str, object],
    role: str,
) -> dict[int, Mapping[str, object]]:
    entries = {
        int(entry["policy_seed"]): entry
        for entry in manifest["entries"]  # type: ignore[index]
        if entry["role"] == role
    }
    if set(entries) != set(ACTIVE_SEEDS):
        raise ValueError(f"role {role!r} does not contain the six active seeds")
    return entries


def _canonical_entry(
    source: Mapping[str, object],
    *,
    role: str,
    training_eligible: bool = False,
    sampling_weight: float = 0.0,
) -> dict[str, object]:
    entry = dict(source)
    entry["role"] = role
    entry["training_eligible"] = training_eligible
    entry["sampling_weight"] = sampling_weight
    return entry


def _g2_active_entries() -> list[dict[str, object]]:
    g1 = _json(G1_POPULATION)
    g1_active = _entries_by_seed(g1, "active_latest")
    entries = []
    for seed in ACTIVE_SEEDS:
        entries.append(_checkpoint_entry(
            G2_CHECKPOINT_ROOT / f"seed_{seed}" / "final.pt",
            generation=SOURCE_GENERATION,
            role="active_latest",
            rules_version=str(g1_active[seed]["rules_version"]),
        ))
    return entries


def build_source_population() -> dict[str, object]:
    g0 = _json(G0_MANIFEST)
    g1 = _json(G1_POPULATION)
    roots = _entries_by_seed(g0, "candidate_final")
    recent = _entries_by_seed(g1, "active_latest")
    active = _g2_active_entries()
    anchors = [
        _canonical_entry(entry, role="evaluation_anchor")
        for entry in g1["entries"]  # type: ignore[index]
        if entry["role"] == "evaluation_anchor"
    ]
    entries = [
        *(_canonical_entry(entry, role="active_latest") for entry in active),
        *(
            _canonical_entry(recent[seed], role="recent_archive")
            for seed in ACTIVE_SEEDS
        ),
        *(
            _canonical_entry(roots[seed], role="root_archive")
            for seed in ACTIVE_SEEDS
        ),
        *anchors,
    ]
    entries.sort(key=lambda row: str(row["opponent_id"]))
    if len({str(row["checkpoint_sha256"]) for row in entries}) != len(entries):
        raise ValueError("scale source population contains duplicate checkpoints")
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_population_manifest",
        "immutable": True,
        "path_base": "repository_root",
        "generation": SOURCE_GENERATION,
        "selection_mode": "learner_specific_hard_70_recent20_root10",
        "contract": g1["contract"],
        "sources": {
            "generation_000_manifest": _source(G0_MANIFEST),
            "generation_001_population": _source(G1_POPULATION),
            "generation_002_active_payoff": _source(G2_ACTIVE_PAYOFF),
        },
        "entries": entries,
        "summary": {
            "active_latest_count": 6,
            "recent_archive_count": 6,
            "root_archive_count": 6,
            "evaluation_anchor_count": len(anchors),
            "positive_training_weight_count": 0,
        },
    }


def build_lineage_manifests(
    *,
    population: Mapping[str, object],
    active_payoff: Mapping[str, object],
    generation: int,
    scale_contract_output: Path = CONTRACT_OUTPUT,
) -> dict[int, dict[str, object]]:
    entries = list(population["entries"])  # type: ignore[arg-type]
    active = {
        int(row["policy_seed"]): row
        for row in entries
        if row["role"] == "active_latest"
    }
    recent = [row for row in entries if row["role"] == "recent_archive"]
    roots = [row for row in entries if row["role"] == "root_archive"]
    if set(active) != set(ACTIVE_SEEDS) or len(recent) != 6 or len(roots) != 6:
        raise ValueError("scale manifest requires 6 active, 6 recent, and 6 roots")
    active_by_id = {str(row["opponent_id"]): row for row in active.values()}
    payoff_ids = set(active_payoff["active_policy_ids"])  # type: ignore[arg-type]
    if payoff_ids != set(active_by_id):
        raise ValueError("active payoff IDs do not match the scale population")
    payoff_games = int(active_payoff["games_per_unique_pair"])
    manifests: dict[int, dict[str, object]] = {}
    for seed in ACTIVE_SEEDS:
        learner = active[seed]
        learner_id = str(learner["opponent_id"])
        estimates = tuple(
            PayoffEstimate(
                opponent_id=opponent_id,
                checkpoint_sha256=str(row["checkpoint_sha256"]),
                games=payoff_games,
                score_rate=float(
                    active_payoff["score_matrix"][learner_id][opponent_id]
                ),
                confidence_interval_95=tuple(
                    float(value)
                    for value in active_payoff["confidence_interval_95_matrix"]
                    [learner_id][opponent_id]
                ),
            )
            for opponent_id, row in sorted(active_by_id.items())
        )
        distribution = compute_pfsp_distribution(
            estimates,
            sampler="hard",
            epsilon_floor=0.02,
            maximum_probability=0.35,
            hard_alpha=1.0,
        )
        output_entries = []
        for source in entries:
            entry = dict(source)
            opponent_id = str(entry["opponent_id"])
            if entry["role"] == "active_latest":
                entry["training_eligible"] = True
                entry["sampling_weight"] = (
                    ACTIVE_MASS * distribution.probabilities[opponent_id]
                )
            elif entry["role"] == "recent_archive":
                entry["training_eligible"] = True
                entry["sampling_weight"] = RECENT_MASS / len(recent)
            elif entry["role"] == "root_archive":
                entry["training_eligible"] = True
                entry["sampling_weight"] = ROOT_MASS / len(roots)
            else:
                entry["training_eligible"] = False
                entry["sampling_weight"] = 0.0
            output_entries.append(entry)
        positive = [
            row for row in output_entries if float(row["sampling_weight"]) > 0
        ]
        total = sum(float(row["sampling_weight"]) for row in positive)
        if not math.isclose(total, 1.0, abs_tol=1e-12):
            raise ValueError(f"scale weights do not sum to one for seed {seed}")
        manifests[seed] = {
            "schema_version": 1,
            "report_kind": "ppo_league_generation_manifest",
            "immutable": True,
            "path_base": "repository_root",
            "generation": generation,
            "selection_mode": "hard",
            "learner": {
                "lineage_id": f"lineage_{seed}",
                "policy_seed": seed,
                "parent_opponent_id": learner_id,
                "parent_checkpoint_sha256": learner["checkpoint_sha256"],
            },
            "contract": population["contract"],
            "sources": {
                "population_payload_sha256": stable_json_sha256(population),
                "active_payoff_payload_sha256": stable_json_sha256(active_payoff),
                "scale_contract": _relative(scale_contract_output),
            },
            "three_tier_sampling": {
                "active_latest_mass": ACTIVE_MASS,
                "recent_archive_mass": RECENT_MASS,
                "root_archive_mass": ROOT_MASS,
                "active_latest_distribution": distribution.report(),
                "recent_archive_distribution": "uniform",
                "root_archive_distribution": "uniform",
            },
            "entries": sorted(
                output_entries, key=lambda row: str(row["opponent_id"])
            ),
            "selection_audit": _selection_audit(output_entries),
            "summary": {
                "entry_count": len(output_entries),
                "positive_entry_count": len(positive),
                "active_latest_count": 6,
                "recent_archive_count": 6,
                "root_archive_count": 6,
                "sampling_weight_total": total,
            },
        }
    return manifests


def build_next_population(
    *,
    source_population: Mapping[str, object],
    active_entries: Sequence[Mapping[str, object]],
    source_generation: int,
    target_generation: int,
) -> dict[str, object]:
    source_entries = list(source_population["entries"])  # type: ignore[arg-type]
    source_active = [
        row for row in source_entries if row["role"] == "active_latest"
    ]
    roots = [row for row in source_entries if row["role"] == "root_archive"]
    anchors = [
        row for row in source_entries if row["role"] == "evaluation_anchor"
    ]
    if len(source_active) != 6 or len(active_entries) != 6 or len(roots) != 6:
        raise ValueError("next scale population requires six lineage entries per tier")
    entries = [
        *(
            _canonical_entry(row, role="active_latest")
            for row in active_entries
        ),
        *(
            _canonical_entry(row, role="recent_archive")
            for row in source_active
        ),
        *(
            _canonical_entry(row, role="root_archive")
            for row in roots
        ),
        *(
            _canonical_entry(row, role="evaluation_anchor")
            for row in anchors
        ),
    ]
    entries.sort(key=lambda row: str(row["opponent_id"]))
    hashes = [str(row["checkpoint_sha256"]) for row in entries]
    if len(set(hashes)) != len(hashes):
        raise ValueError("next scale population contains duplicate checkpoints")
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_population_manifest",
        "immutable": True,
        "path_base": "repository_root",
        "generation": target_generation,
        "selection_mode": "learner_specific_hard_70_recent20_root10",
        "contract": source_population["contract"],
        "source_generation": source_generation,
        "source_population_payload_sha256": stable_json_sha256(
            source_population
        ),
        "entries": entries,
        "summary": {
            "active_latest_count": 6,
            "recent_archive_count": 6,
            "root_archive_count": 6,
            "evaluation_anchor_count": len(anchors),
            "positive_training_weight_count": 0,
        },
    }


def build_contract() -> dict[str, object]:
    population = build_source_population()
    protocol = _json(EVALUATION_PROTOCOL)
    active = _entries_by_seed(population, "active_latest")
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_scale_only_7m_contract",
        "immutable": True,
        "purpose": (
            "scale all six safe G2 lineages to nominal 7M before judging "
            "policy quality"
        ),
        "source_generation": SOURCE_GENERATION,
        "final_generation": FINAL_GENERATION,
        "lineages": [
            {
                "lineage_id": f"lineage_{seed}",
                "policy_seed": seed,
                "source_checkpoint_path": active[seed]["checkpoint_path"],
                "source_checkpoint_sha256": active[seed]["checkpoint_sha256"],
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
            "nominal_generation_steps": 1_000_000,
            "final_partial_generation_steps": 500_000,
            "checkpoint_interval_agent_steps": (
                CHECKPOINT_INTERVAL_AGENT_STEPS
            ),
            "pfsp_refresh_at_nominal_millions": [
                2.5, 3.5, 4.5, 5.5, 6.5
            ],
            "final_stop_nominal_millions": 7.0,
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
            "rollout_workers": ROLLOUT_WORKERS,
            "worker_torch_threads": ROLLOUT_WORKER_THREADS,
            "central_inference_batch_wait_ms": (
                CENTRAL_INFERENCE_BATCH_WAIT_MS
            ),
            "opponent_batching_mode": "episode_seed_clustered",
            "opponent_model_cache_size": OPPONENT_MODEL_CACHE_SIZE,
            "opponent_model_cache_max_mib": (
                OPPONENT_MODEL_CACHE_MAX_MIB
            ),
        },
        "seed_isolation": protocol["seed_partitions"],
        "sources": population["sources"],
    }


def build_schedule() -> dict[str, object]:
    contract = build_contract()
    g0 = _json(G0_MANIFEST)
    roots = _entries_by_seed(g0, "candidate_final")
    transitions = []
    previous_nominal = 1.5
    for generation in range(SOURCE_GENERATION + 1, FINAL_GENERATION + 1):
        nominal = NOMINAL_TARGETS[generation]
        transitions.append({
            "source_generation": generation - 1,
            "target_generation": generation,
            "source_nominal_millions": previous_nominal,
            "target_nominal_millions": nominal,
            "pfsp_refresh_after": generation < FINAL_GENERATION,
            "payoff_master_seed": PAYOFF_MASTER_SEEDS.get(generation),
            "lineages": [
                {
                    "lineage_id": f"lineage_{seed}",
                    "policy_seed": seed,
                    "target_agent_steps": (
                        int(roots[seed]["training_steps"])
                        + ROOT_STEP_OFFSETS[generation]
                    ),
                }
                for seed in ACTIVE_SEEDS
            ],
        })
        previous_nominal = nominal
    source_steps = {
        int(row["policy_seed"]): int(row["source_agent_steps"])
        for row in contract["lineages"]  # type: ignore[index]
    }
    final_targets = {
        int(row["policy_seed"]): int(row["target_agent_steps"])
        for row in transitions[-1]["lineages"]
    }
    exact_additional = sum(
        final_targets[seed] - source_steps[seed] for seed in ACTIVE_SEEDS
    )
    return {
        "schema_version": 1,
        "report_kind": "ppo_league_scale_only_7m_schedule",
        "immutable": True,
        "source_generation": SOURCE_GENERATION,
        "final_generation": FINAL_GENERATION,
        "transitions": transitions,
        "budget": {
            "lineages": 6,
            "nominal_additional_agent_steps": 33_000_000,
            "exact_additional_agent_steps_from_current_checkpoints": (
                exact_additional
            ),
            "pfsp_refreshes": 5,
            "pfsp_refresh_games": 5 * 15 * PFSP_PAIR_GAMES,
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
    payoff = _json(G2_ACTIVE_PAYOFF)
    manifests = build_lineage_manifests(
        population=population,
        active_payoff=payoff,
        generation=SOURCE_GENERATION,
    )
    artifacts = {
        CONTRACT_OUTPUT: render_json(build_contract()),
        SCHEDULE_OUTPUT: render_json(build_schedule()),
        SOURCE_POPULATION_OUTPUT: render_json(population),
    }
    for seed, manifest in manifests.items():
        artifacts[
            SOURCE_LINEAGE_MANIFEST_DIRECTORY / f"seed_{seed}.json"
        ] = render_json(manifest)
    return artifacts


def write_artifacts() -> None:
    for path, data in _artifacts().items():
        output = _repo_path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the six-lineage 1.5M-to-7M scale-only contract."
    )
    parser.add_argument("--write", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.write:
        write_artifacts()
    else:
        print(render_json(build_contract()).decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
