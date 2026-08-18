from __future__ import annotations

import json
import math
import os
import subprocess
import time
import traceback
from pathlib import Path


RUNTIME_ROOT = Path("/home/hoo/.local/share/runtime-cache")
WORKSPACE = RUNTIME_ROOT / "workspace"
PYTHON = RUNTIME_ROOT / "envs/swb-py311/bin/python"
CHECKPOINT_ROOT = (
    WORKSPACE
    / "data/checkpoints/ppo_pfsp_cross_branch_10m_20260815"
    / "control_B60_long40/final_40m"
)
REPORT_ROOT = (
    WORKSPACE
    / "data/reports/known_deck_mcts/inference_ab_control_B40_20260818"
)
STATUS_PATH = REPORT_ROOT / "status.json"
SUMMARY_PATH = REPORT_ROOT / "summary.json"
SEEDS = (20261001, 20261002, 20261003, 20261004, 20261005, 20261006)
MASTER_SEED = 20269611
CUDA_COMPAT_LIBRARY_PATH = (
    "/home/hoo/opt/nvidia/hpc_sdk/Linux_x86_64/24.5/"
    "cuda/12.4/compat:/opt/cuda-12.4.1/lib64"
)
NVML_550_LIBRARY = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.550.54.15"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _wilson(score: float, games: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = score / games
    denominator = 1.0 + z * z / games
    center = (p + z * z / (2.0 * games)) / denominator
    margin = z * math.sqrt(
        (p * (1.0 - p) + z * z / (4.0 * games)) / games
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _command(seed: int, output: Path) -> list[str]:
    checkpoint = CHECKPOINT_ROOT / f"seed_{seed}/final.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return [
        str(PYTHON),
        "-X",
        "utf8",
        "-m",
        "scripts.evaluate_ppo",
        str(checkpoint),
        "--device",
        "cuda",
        "--master-seed",
        str(MASTER_SEED),
        "--seed-count",
        "1",
        "--max-agent-steps",
        "512",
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
        "mcts_current",
        "--opponent-search-determinizations",
        "1",
        "--opponent-search-simulations",
        "16",
        "--opponent-search-max-depth",
        "8",
        "--opponent-search-c-puct",
        "1.5",
        "--opponent-search-root-uniform-prior-mix",
        "1.0",
        "--opponent-search-leaf-batch-size",
        "4",
        "--opponent-search-tree-workers",
        "1",
        "--output",
        str(output),
    ]


def _build_summary() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    normal_score = 0.0
    games = 0
    search_totals: dict[str, float] = {}
    for seed in SEEDS:
        path = REPORT_ROOT / f"seed_{seed}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        row_games = int(metrics["games"])
        row_score = float(metrics["win_rate"])
        rows.append({
            "seed": seed,
            "games": row_games,
            "normal_score_rate": row_score,
            "mcts_score_rate": 1.0 - row_score,
            "normal_side_score_rates": metrics["side_win_rates"],
            "truncated": int(metrics["truncated"]),
            "illegal_actions": int(metrics["illegal_actions"]),
            "action_mask_mismatches": int(metrics["action_mask_mismatches"]),
            "opponent_search": metrics["opponent_search"],
            "report": str(path.relative_to(WORKSPACE)),
        })
        games += row_games
        normal_score += row_score * row_games
        for name, value in metrics["opponent_search"].items():
            search_totals[name] = search_totals.get(name, 0.0) + float(value)

    normal_rate = normal_score / games
    low, high = _wilson(normal_score, games)
    completed = search_totals.get("completed_decisions", 0.0)
    changed = search_totals.get("changed_actions", 0.0)
    return {
        "schema_version": 1,
        "report_kind": "same_checkpoint_mcts_inference_ab",
        "question": (
            "Does attaching known-deck MCTS at inference make the same frozen "
            "B-40M checkpoint stronger than raw argmax inference?"
        ),
        "orientation": "normal argmax policy score versus MCTS-assisted same policy",
        "configuration": {
            "checkpoint_family": "control_B60_long40 final_40m",
            "seeds": list(SEEDS),
            "master_seed": MASTER_SEED,
            "games_per_seed": 98,
            "full_7x7_matrix": True,
            "mirrored_player_positions": True,
            "max_agent_steps": 512,
            "mcts": {
                "scope": "every supported MCTS-side decision",
                "determinizations": 1,
                "simulations_per_determinization": 16,
                "max_depth": 8,
                "c_puct": 1.5,
                "root_uniform_prior_mix": 1.0,
                "leaf_batch_size": 4,
                "tree_workers": 1,
                "reuse_determinized_environment": True,
            },
        },
        "aggregate": {
            "games": games,
            "normal_score_rate": normal_rate,
            "mcts_score_rate": 1.0 - normal_rate,
            "normal_score_confidence_interval_95": [low, high],
            "mcts_changed_action_rate_when_completed": (
                changed / completed if completed else 0.0
            ),
            "opponent_search": search_totals,
        },
        "lineages": rows,
    }


def main() -> int:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = CUDA_COMPAT_LIBRARY_PATH
    environment["LD_PRELOAD"] = NVML_550_LIBRARY
    processes: dict[int, subprocess.Popen[bytes]] = {}
    log_handles = []
    started = time.time()
    state: dict[str, object] = {
        "state": "running",
        "started_at_epoch_seconds": started,
        "completed_seeds": [],
        "active_seeds": list(SEEDS),
        "failed_seeds": [],
        "expected_games": 98 * len(SEEDS),
    }
    _write_json(STATUS_PATH, state)
    try:
        for index, seed in enumerate(SEEDS):
            output = REPORT_ROOT / f"seed_{seed}.json"
            log_path = REPORT_ROOT / f"seed_{seed}.log"
            handle = log_path.open("wb")
            log_handles.append(handle)
            child_environment = environment.copy()
            child_environment["CUDA_VISIBLE_DEVICES"] = str(index // 3)
            child_environment["OMP_NUM_THREADS"] = "1"
            child_environment["MKL_NUM_THREADS"] = "1"
            processes[seed] = subprocess.Popen(
                _command(seed, output),
                cwd=WORKSPACE,
                env=child_environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )

        while processes:
            completed = list(state["completed_seeds"])
            failed = list(state["failed_seeds"])
            for seed, process in list(processes.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                del processes[seed]
                if return_code == 0:
                    completed.append(seed)
                else:
                    failed.append({"seed": seed, "return_code": return_code})
            state.update(
                completed_seeds=completed,
                failed_seeds=failed,
                active_seeds=sorted(processes),
                elapsed_seconds=time.time() - started,
            )
            _write_json(STATUS_PATH, state)
            if failed:
                raise RuntimeError(f"evaluation children failed: {failed}")
            if processes:
                time.sleep(2.0)

        summary = _build_summary()
        _write_json(SUMMARY_PATH, summary)
        state.update(
            state="completed",
            active_seeds=[],
            summary=str(SUMMARY_PATH.relative_to(WORKSPACE)),
            completed_at_epoch_seconds=time.time(),
            elapsed_seconds=time.time() - started,
        )
        _write_json(STATUS_PATH, state)
        return 0
    except Exception as exc:
        state.update(
            state="failed",
            active_seeds=sorted(processes),
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            elapsed_seconds=time.time() - started,
        )
        _write_json(STATUS_PATH, state)
        for process in processes.values():
            process.terminate()
        return 1
    finally:
        for handle in log_handles:
            handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
