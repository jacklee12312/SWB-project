from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from swb.db.repository import CardRepository
from swb.engine.environment import ShadowverseEnv
from swb.rl.checkpoint import load_checkpoint
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.rl.seeding import derive_seed
from swb.search.mcts import MCTSConfig, MCTSResult, run_known_deck_mcts
from swb.search.multiprocess_mcts import (
    PPOKnownDeckMCTSRequest,
    PersistentPPOKnownDeckMCTSExecutor,
)
from swb.search.ppo_evaluator import PPOPolicyValueEvaluator


def _comparable_result(result: MCTSResult) -> dict[str, object]:
    return {
        "selected_action": result.selected_action,
        "actions": [
            {
                "action": row.action,
                "visits": row.visits,
                "probability": row.probability,
                "mean_value": row.mean_value,
                "mean_prior": row.mean_prior,
            }
            for row in result.actions
        ],
    }


def _results_match(left: MCTSResult, right: MCTSResult) -> bool:
    if left.selected_action != right.selected_action:
        return False
    if len(left.actions) != len(right.actions):
        return False
    for left_row, right_row in zip(left.actions, right.actions):
        if (
            left_row.action != right_row.action
            or left_row.visits != right_row.visits
        ):
            return False
        for left_value, right_value in (
            (left_row.probability, right_row.probability),
            (left_row.mean_value, right_row.mean_value),
            (left_row.mean_prior, right_row.mean_prior),
        ):
            if not math.isclose(
                left_value,
                right_value,
                rel_tol=1e-5,
                abs_tol=1e-6,
            ):
                return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare local Python MCTS with persistent CPU tree processes "
            "feeding one central PPO evaluator"
        )
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--determinizations", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--leaf-batch-size", type=int, default=4)
    parser.add_argument("--process-workers", type=int, default=4)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")

    snapshot = WorkerAssetsSnapshot.build(CardRepository(args.database))
    trainer = load_checkpoint(
        args.checkpoint,
        snapshot,
        device=args.device,
        restore_rng_state=False,
    )
    trainer.model.eval()
    deck_a = snapshot.catalog.sample_deck(
        args.class_id,
        random.Random(derive_seed(args.seed, "deck_a")),
    )
    deck_b = snapshot.catalog.sample_deck(
        args.class_id,
        random.Random(derive_seed(args.seed, "deck_b")),
    )
    env = ShadowverseEnv(
        deck_a,
        deck_b,
        class_a=args.class_id,
        class_b=args.class_id,
        seed=args.seed,
        rulebook=trainer.assets.rulebook,
        card_resolver=trainer.assets.catalog.resolve,
        observation_version=trainer.config.observation_version,
        card_vocabulary=trainer.assets.catalog.card_vocabulary,
        max_agent_steps=512,
        training_mode=True,
        validate_invariants=True,
    )
    env.reset(seed=args.seed)
    evaluator = PPOPolicyValueEvaluator.from_trainer(trainer)
    evaluator_state = evaluator.initial_state()
    configs = [
        MCTSConfig(
            determinizations=args.determinizations,
            simulations_per_determinization=args.simulations,
            max_depth=args.max_depth,
            seed=derive_seed(args.seed, "search", index),
            leaf_batch_size=args.leaf_batch_size,
            tree_workers=1,
            reuse_determinized_environment=True,
        )
        for index in range(args.repeats)
    ]

    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        torch.cuda.synchronize()
    local_started = time.perf_counter()
    local = [
        run_known_deck_mcts(
            env,
            root_player=env.decision_player,
            evaluator=evaluator,
            evaluator_state=evaluator_state,
            config=config,
        )
        for config in configs
    ]
    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        torch.cuda.synchronize()
    local_seconds = time.perf_counter() - local_started

    startup_started = time.perf_counter()
    executor = PersistentPPOKnownDeckMCTSExecutor(
        env,
        evaluator,
        process_workers=args.process_workers,
    )
    startup_seconds = time.perf_counter() - startup_started
    try:
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        process_started = time.perf_counter()
        process_results = [
            executor.search(
                env,
                root_player=env.decision_player,
                evaluator_state=evaluator_state,
                config=config,
            )
            for config in configs
        ]
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        process_seconds = time.perf_counter() - process_started
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        batch_started = time.perf_counter()
        batch_results = executor.search_many(tuple(
            PPOKnownDeckMCTSRequest(
                env=env,
                root_player=env.decision_player,
                evaluator_state=evaluator_state,
                config=config,
            )
            for config in configs
        ))
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        batch_seconds = time.perf_counter() - batch_started
        worker_pids = list(executor.worker_pids)
    finally:
        executor.close()
        trainer.close()

    parity = [
        _results_match(left, right)
        for left, right in zip(local, process_results)
    ]
    batch_parity = [
        _results_match(left, right)
        for left, right in zip(local, batch_results)
    ]
    report = {
        "schema_version": 1,
        "report_kind": "mcts_persistent_process_pipeline_benchmark",
        "configuration": {
            "checkpoint": str(args.checkpoint),
            "device": args.device,
            "class_id": args.class_id,
            "seed": args.seed,
            "repeats": args.repeats,
            "determinizations": args.determinizations,
            "simulations_per_determinization": args.simulations,
            "max_depth": args.max_depth,
            "leaf_batch_size": args.leaf_batch_size,
            "process_workers": args.process_workers,
        },
        "parity": {
            "all_results_identical": all(parity) and all(batch_parity),
            "per_repeat": parity,
            "per_batched_root": batch_parity,
            "selected_actions": {
                "local": [result.selected_action for result in local],
                "sequential_process": [
                    result.selected_action for result in process_results
                ],
                "shared_multi_root": [
                    result.selected_action for result in batch_results
                ],
            },
        },
        "timing": {
            "local_seconds": local_seconds,
            "process_startup_seconds": startup_seconds,
            "persistent_search_seconds": process_seconds,
            "shared_multi_root_search_seconds": batch_seconds,
            "search_speedup": (
                local_seconds / process_seconds if process_seconds else 0.0
            ),
            "multi_root_vs_sequential_process_speedup": (
                process_seconds / batch_seconds if batch_seconds else 0.0
            ),
            "amortized_speedup_including_startup": (
                local_seconds / (startup_seconds + process_seconds)
                if startup_seconds + process_seconds
                else 0.0
            ),
        },
        "execution": {
            "worker_pids": worker_pids,
            "local_maximum_evaluator_batch_size": max(
                result.maximum_evaluator_batch_size for result in local
            ),
            "process_maximum_evaluator_batch_size": max(
                result.maximum_evaluator_batch_size
                for result in process_results
            ),
            "multi_root_maximum_evaluator_batch_size": max(
                result.maximum_evaluator_batch_size
                for result in batch_results
            ),
            "local_evaluator_batches": sum(
                result.evaluator_batches for result in local
            ),
            "process_evaluator_batches": sum(
                result.evaluator_batches for result in process_results
            ),
            "process_ipc_round_trips": sum(
                result.ipc_round_trips for result in process_results
            ),
            "multi_root_shared_ipc_round_trips": (
                batch_results[0].ipc_round_trips
            ),
            "first_search_workspace_clones": (
                process_results[0].workspace_clones
            ),
            "later_search_workspace_clones": [
                result.workspace_clones for result in process_results[1:]
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(parity) and all(batch_parity) else 1


if __name__ == "__main__":
    raise SystemExit(main())
