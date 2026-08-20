from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from swb.rl.class_schedule import ALL_CLASS_IDS


SEARCH_METRICS = (
    "eligible_decisions",
    "completed_decisions",
    "fallback_decisions",
    "changed_actions",
    "simulations",
    "search_seconds",
    "evaluator_batches",
    "evaluated_leaves",
    "ipc_round_trips",
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _wilson(score: float, games: int) -> list[float]:
    z = 1.959963984540054
    p = score / games
    denominator = 1.0 + z * z / games
    center = (p + z * z / (2.0 * games)) / denominator
    margin = z * math.sqrt(
        (p * (1.0 - p) + z * z / (4.0 * games)) / games
    ) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _aggregate_shards(
    reports: list[dict[str, object]],
    *,
    elapsed_seconds: float,
    shard_paths: list[Path],
) -> dict[str, object]:
    if not reports:
        raise ValueError("at least one shard report is required")
    checkpoint_hashes = {
        str(report["checkpoint"]["sha256"]) for report in reports
    }
    if len(checkpoint_hashes) != 1:
        raise ValueError("shards did not evaluate the same checkpoint")
    games = [game for report in reports for game in report["games"]]
    fixture_keys = [
        (
            int(game["learner_class_id"]),
            int(game["opponent_class_id"]),
            int(game["deck_index"]),
            int(game["learner_player"]),
            int(game["engine_seed"]),
        )
        for game in games
    ]
    if len(fixture_keys) != len(set(fixture_keys)):
        raise ValueError("parallel evaluation produced duplicate fixtures")
    score = sum(float(game["score"]) for game in games)
    side_score_rates = {
        str(side): (
            sum(
                float(game["score"])
                for game in games
                if int(game["learner_player"]) == side
            )
            / sum(
                int(game["learner_player"]) == side for game in games
            )
        )
        for side in (0, 1)
    }
    search = {
        name: sum(
            float(report["metrics"]["opponent_search"].get(name, 0.0))
            for report in reports
        )
        for name in SEARCH_METRICS
    }
    search["maximum_evaluator_batch_size"] = max(
        float(report["metrics"]["opponent_search"].get(
            "maximum_evaluator_batch_size", 0.0
        ))
        for report in reports
    )
    completed = search["completed_decisions"]
    agent_steps = sum(int(game["agent_steps"]) for game in games)
    win_rate = score / len(games)
    return {
        "schema_version": 1,
        "report_kind": "parallel_mcts_evaluation",
        "checkpoint": reports[0]["checkpoint"],
        "configuration": {
            key: value
            for key, value in reports[0]["configuration"].items()
            if key not in {
                "matchup_count",
                "matchup_shard_index",
                "matchup_shard_count",
                "mirrored_games",
            }
        },
        "parallel_execution": {
            "processes": len(reports),
            "elapsed_seconds": elapsed_seconds,
            "agent_steps": agent_steps,
            "agent_steps_per_second": (
                agent_steps / elapsed_seconds if elapsed_seconds else 0.0
            ),
            "shards": [
                {
                    "index": index,
                    "report": str(path),
                    "games": int(report["metrics"]["games"]),
                    "matchups": int(report["configuration"]["matchup_count"]),
                }
                for index, (path, report) in enumerate(zip(shard_paths, reports))
            ],
        },
        "metrics": {
            "games": len(games),
            "score": score,
            "win_rate": win_rate,
            "confidence_interval_95": _wilson(score, len(games)),
            "side_win_rates": side_score_rates,
            "terminated": sum(bool(game["terminated"]) for game in games),
            "truncated": sum(bool(game["truncated"]) for game in games),
            "illegal_actions": sum(int(game["illegal_actions"]) for game in games),
            "action_mask_mismatches": sum(
                int(game["action_mask_mismatches"]) for game in games
            ),
            "opponent_search": search,
            "mcts_changed_action_rate_when_completed": (
                search["changed_actions"] / completed if completed else 0.0
            ),
        },
        "fixture_keys": [list(item) for item in sorted(fixture_keys)],
    }


def _child_command(args: argparse.Namespace, shard_index: int, output: Path) -> list[str]:
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "scripts.evaluate_ppo",
        str(args.checkpoint),
        "--database",
        str(args.database),
        "--device",
        args.device,
        "--master-seed",
        str(args.master_seed),
        "--seed-count",
        str(args.seed_count),
        "--max-agent-steps",
        str(args.max_agent_steps),
        "--classes",
        *(str(item) for item in args.classes),
        "--opponent",
        "mcts_current",
        "--opponent-search-determinizations",
        str(args.determinizations),
        "--opponent-search-simulations",
        str(args.simulations),
        "--opponent-search-max-depth",
        str(args.max_depth),
        "--opponent-search-c-puct",
        str(args.c_puct),
        "--opponent-search-root-uniform-prior-mix",
        str(args.root_uniform_prior_mix),
        "--opponent-search-leaf-batch-size",
        str(args.leaf_batch_size),
        "--opponent-search-tree-workers",
        str(args.tree_workers),
        "--opponent-search-process-workers",
        str(args.search_process_workers),
        "--matchup-shard-index",
        str(shard_index),
        "--matchup-shard-count",
        str(args.workers),
        "--output",
        str(output),
    ]
    if args.full_matchup_matrix:
        command.append("--full-matchup-matrix")
    if not args.reuse_determinized_environment:
        command.append("--opponent-search-no-reuse-determinized-environment")
    return command


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one checkpoint with MCTS by sharding independent "
            "class matchups across Python processes"
        )
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cuda-devices", nargs="*", default=None)
    parser.add_argument("--master-seed", type=int, default=20260721)
    parser.add_argument("--seed-count", type=int, default=1)
    parser.add_argument("--max-agent-steps", type=int, default=512)
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=list(ALL_CLASS_IDS),
    )
    parser.add_argument("--full-matchup-matrix", action="store_true")
    parser.add_argument("--determinizations", type=int, default=1)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--root-uniform-prior-mix", type=float, default=0.25)
    parser.add_argument("--leaf-batch-size", type=int, default=4)
    parser.add_argument("--tree-workers", type=int, default=1)
    parser.add_argument("--search-process-workers", type=int, default=0)
    parser.add_argument(
        "--no-reuse-determinized-environment",
        dest="reuse_determinized_environment",
        action="store_false",
    )
    parser.set_defaults(reuse_determinized_environment=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    matchup_count = (
        len(args.classes) ** 2
        if args.full_matchup_matrix
        else len(args.classes)
    )
    if not 1 <= args.workers <= matchup_count:
        raise SystemExit(
            f"--workers must be between 1 and the matchup count ({matchup_count})"
        )
    if args.cuda_devices == []:
        raise SystemExit("--cuda-devices requires at least one device index")

    shard_root = args.output.parent / f"{args.output.stem}_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    status_path = shard_root / "status.json"
    shard_paths = [
        shard_root / f"shard_{index:02d}.json" for index in range(args.workers)
    ]
    processes: dict[int, subprocess.Popen[bytes]] = {}
    log_handles = []
    started = time.time()
    state: dict[str, object] = {
        "state": "running",
        "started_at_epoch_seconds": started,
        "active_shards": list(range(args.workers)),
        "completed_shards": [],
        "failed_shards": [],
        "output": str(args.output),
    }
    _write_json(status_path, state)
    try:
        for index, shard_path in enumerate(shard_paths):
            log_handle = (shard_root / f"shard_{index:02d}.log").open("wb")
            log_handles.append(log_handle)
            environment = os.environ.copy()
            environment["OMP_NUM_THREADS"] = "1"
            environment["MKL_NUM_THREADS"] = "1"
            if args.cuda_devices:
                environment["CUDA_VISIBLE_DEVICES"] = args.cuda_devices[
                    index % len(args.cuda_devices)
                ]
            processes[index] = subprocess.Popen(
                _child_command(args, index, shard_path),
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            print(
                f"launched shard={index} pid={processes[index].pid}",
                flush=True,
            )

        completed: list[int] = []
        failed: list[dict[str, int]] = []
        while processes:
            for index, process in list(processes.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                del processes[index]
                if return_code == 0:
                    completed.append(index)
                else:
                    failed.append({"index": index, "return_code": return_code})
            state.update(
                active_shards=sorted(processes),
                completed_shards=sorted(completed),
                failed_shards=failed,
                elapsed_seconds=time.time() - started,
            )
            _write_json(status_path, state)
            if failed:
                raise RuntimeError(f"parallel evaluation shards failed: {failed}")
            if processes:
                time.sleep(1.0)

        reports = [
            json.loads(path.read_text(encoding="utf-8")) for path in shard_paths
        ]
        summary = _aggregate_shards(
            reports,
            elapsed_seconds=time.time() - started,
            shard_paths=shard_paths,
        )
        _write_json(args.output, summary)
        state.update(
            state="completed",
            active_shards=[],
            elapsed_seconds=time.time() - started,
            completed_at_epoch_seconds=time.time(),
        )
        _write_json(status_path, state)
        return 0
    except Exception as exc:
        state.update(
            state="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            elapsed_seconds=time.time() - started,
        )
        _write_json(status_path, state)
        for process in processes.values():
            process.terminate()
        return 1
    finally:
        for log_handle in log_handles:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
