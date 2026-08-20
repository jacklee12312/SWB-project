from __future__ import annotations

import json
import math
import os
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path


RUNTIME_ROOT = Path("/home/hoo/.local/share/runtime-cache")
WORKSPACE = RUNTIME_ROOT / "workspace"
PYTHON = RUNTIME_ROOT / "envs/swb-py311/bin/python"
CHECKPOINT_ROOT = (
    WORKSPACE
    / "data/checkpoints/ppo_pfsp_cross_branch_10m_20260815"
    / "control_B60_long40/final_40m"
)
RUN_ID = os.environ.get(
    "SWB_MCTS_SWEEP_RUN_ID",
    "overnight_scale_sweep_B40_20260818",
)
REPORT_ROOT = WORKSPACE / "data/reports/known_deck_mcts" / RUN_ID
STATUS_PATH = REPORT_ROOT / "status.json"
SUMMARY_PATH = REPORT_ROOT / "summary.json"
SEEDS = (20261001, 20261002, 20261003, 20261004, 20261005, 20261006)
MASTER_SEED = 20269621
CUDA_COMPAT_LIBRARY_PATH = (
    "/home/hoo/opt/nvidia/hpc_sdk/Linux_x86_64/24.5/"
    "cuda/12.4/compat:/opt/cuda-12.4.1/lib64"
)
NVML_550_LIBRARY = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.550.54.15"


@dataclass(frozen=True)
class SweepConfiguration:
    name: str
    determinizations: int
    simulations: int
    root_uniform_prior_mix: float
    tree_workers: int
    leaf_batch_size: int = 4
    max_depth: int = 8
    c_puct: float = 1.5


CONFIGURATIONS = (
    SweepConfiguration("b_1x16_p025", 1, 16, 0.25, 1),
    SweepConfiguration("c_1x64_p025", 1, 64, 0.25, 1),
    SweepConfiguration("d_4x64_p025", 4, 64, 0.25, 4),
    SweepConfiguration("e_8x128_p010", 8, 128, 0.10, 4),
)


def _log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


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


def _command(
    seed: int,
    configuration: SweepConfiguration,
    output: Path,
) -> list[str]:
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
        str(configuration.determinizations),
        "--opponent-search-simulations",
        str(configuration.simulations),
        "--opponent-search-max-depth",
        str(configuration.max_depth),
        "--opponent-search-c-puct",
        str(configuration.c_puct),
        "--opponent-search-root-uniform-prior-mix",
        str(configuration.root_uniform_prior_mix),
        "--opponent-search-leaf-batch-size",
        str(configuration.leaf_batch_size),
        "--opponent-search-tree-workers",
        str(configuration.tree_workers),
        "--output",
        str(output),
    ]


def _build_configuration_summary(
    configuration: SweepConfiguration,
    configuration_root: Path,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    normal_score = 0.0
    games = 0
    search_totals: dict[str, float] = {}
    for seed in SEEDS:
        path = configuration_root / f"seed_{seed}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        row_games = int(metrics["games"])
        row_score = float(metrics["win_rate"])
        search_metrics = metrics["opponent_search"]
        rows.append(
            {
                "seed": seed,
                "games": row_games,
                "normal_score_rate": row_score,
                "mcts_score_rate": 1.0 - row_score,
                "normal_side_score_rates": metrics["side_win_rates"],
                "truncated": int(metrics["truncated"]),
                "illegal_actions": int(metrics["illegal_actions"]),
                "action_mask_mismatches": int(
                    metrics["action_mask_mismatches"]
                ),
                "opponent_search": search_metrics,
                "report": str(path.relative_to(WORKSPACE)),
            }
        )
        games += row_games
        normal_score += row_score * row_games
        for name, value in search_metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                search_totals[name] = search_totals.get(name, 0.0) + float(value)

    normal_rate = normal_score / games
    low, high = _wilson(normal_score, games)
    completed = search_totals.get("completed_decisions", 0.0)
    changed = search_totals.get("changed_actions", 0.0)
    return {
        "schema_version": 1,
        "report_kind": "same_checkpoint_mcts_scale_sweep_configuration",
        "orientation": "normal argmax policy score versus MCTS-assisted same policy",
        "configuration": {
            **asdict(configuration),
            "checkpoint_family": "control_B60_long40 final_40m",
            "seeds": list(SEEDS),
            "master_seed": MASTER_SEED,
            "games_per_seed": 98,
            "full_7x7_matrix": True,
            "mirrored_player_positions": True,
            "max_agent_steps": 512,
            "reuse_determinized_environment": True,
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


def _run_configuration(
    configuration: SweepConfiguration,
    environment: dict[str, str],
    state: dict[str, object],
) -> dict[str, object]:
    configuration_root = REPORT_ROOT / configuration.name
    configuration_root.mkdir(parents=True, exist_ok=True)
    processes: dict[int, subprocess.Popen[bytes]] = {}
    log_handles = []
    started = time.time()
    state.update(
        current_configuration=configuration.name,
        current_configuration_started_at_epoch_seconds=started,
        active_seeds=list(SEEDS),
        completed_seeds=[],
        failed_seeds=[],
    )
    _write_json(STATUS_PATH, state)
    _log(
        f"starting {configuration.name}: "
        f"determinizations={configuration.determinizations}, "
        f"simulations={configuration.simulations}, "
        f"root_mix={configuration.root_uniform_prior_mix}"
    )
    try:
        for index, seed in enumerate(SEEDS):
            output = configuration_root / f"seed_{seed}.json"
            log_path = configuration_root / f"seed_{seed}.log"
            handle = log_path.open("wb")
            log_handles.append(handle)
            child_environment = environment.copy()
            child_environment["CUDA_VISIBLE_DEVICES"] = str(index // 3)
            child_environment["OMP_NUM_THREADS"] = "1"
            child_environment["MKL_NUM_THREADS"] = "1"
            processes[seed] = subprocess.Popen(
                _command(seed, configuration, output),
                cwd=WORKSPACE,
                env=child_environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            _log(
                f"launched {configuration.name} seed={seed} "
                f"gpu={index // 3} pid={processes[seed].pid}"
            )

        completed: list[int] = []
        failed: list[dict[str, int]] = []
        while processes:
            for seed, process in list(processes.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                del processes[seed]
                if return_code == 0:
                    completed.append(seed)
                    _log(f"completed {configuration.name} seed={seed}")
                else:
                    failed.append({"seed": seed, "return_code": return_code})
                    _log(
                        f"failed {configuration.name} seed={seed} "
                        f"return_code={return_code}"
                    )
            state.update(
                active_seeds=sorted(processes),
                completed_seeds=sorted(completed),
                failed_seeds=failed,
                elapsed_seconds=time.time()
                - float(state["started_at_epoch_seconds"]),
            )
            _write_json(STATUS_PATH, state)
            if failed:
                raise RuntimeError(f"evaluation children failed: {failed}")
            if processes:
                time.sleep(2.0)

        summary = _build_configuration_summary(
            configuration,
            configuration_root,
        )
        _write_json(configuration_root / "summary.json", summary)
        _log(
            f"finished {configuration.name}: "
            f"mcts_score={summary['aggregate']['mcts_score_rate']:.6f}"
        )
        return summary
    finally:
        for process in processes.values():
            process.terminate()
        for handle in log_handles:
            handle.close()


def main() -> int:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = CUDA_COMPAT_LIBRARY_PATH
    environment["LD_PRELOAD"] = NVML_550_LIBRARY
    started = time.time()
    state: dict[str, object] = {
        "state": "running",
        "run_id": RUN_ID,
        "started_at_epoch_seconds": started,
        "configuration_order": [item.name for item in CONFIGURATIONS],
        "completed_configurations": [],
        "pending_configurations": [item.name for item in CONFIGURATIONS],
        "current_configuration": None,
        "active_seeds": [],
        "completed_seeds": [],
        "failed_seeds": [],
        "expected_games_per_configuration": 98 * len(SEEDS),
    }
    _write_json(STATUS_PATH, state)
    _log(f"MCTS scale sweep started run_id={RUN_ID}")
    summaries: list[dict[str, object]] = []
    try:
        for index, configuration in enumerate(CONFIGURATIONS):
            state["pending_configurations"] = [
                item.name for item in CONFIGURATIONS[index:]
            ]
            summary = _run_configuration(configuration, environment, state)
            summaries.append(summary)
            completed = list(state["completed_configurations"])
            completed.append(configuration.name)
            state.update(
                completed_configurations=completed,
                pending_configurations=[
                    item.name for item in CONFIGURATIONS[index + 1 :]
                ],
                current_configuration=None,
                active_seeds=[],
                completed_seeds=[],
                failed_seeds=[],
                elapsed_seconds=time.time() - started,
            )
            _write_json(STATUS_PATH, state)

        combined = {
            "schema_version": 1,
            "report_kind": "same_checkpoint_mcts_scale_sweep",
            "run_id": RUN_ID,
            "question": (
                "Can larger known-deck MCTS with learned-policy root priors "
                "make the frozen B-40M checkpoints stronger at inference?"
            ),
            "configuration_order": [asdict(item) for item in CONFIGURATIONS],
            "results": [
                {
                    "name": summary["configuration"]["name"],
                    "aggregate": summary["aggregate"],
                    "summary": str(
                        (
                            REPORT_ROOT
                            / str(summary["configuration"]["name"])
                            / "summary.json"
                        ).relative_to(WORKSPACE)
                    ),
                }
                for summary in summaries
            ],
        }
        _write_json(SUMMARY_PATH, combined)
        state.update(
            state="completed",
            current_configuration=None,
            active_seeds=[],
            completed_at_epoch_seconds=time.time(),
            elapsed_seconds=time.time() - started,
            summary=str(SUMMARY_PATH.relative_to(WORKSPACE)),
        )
        _write_json(STATUS_PATH, state)
        _log("MCTS scale sweep completed")
        return 0
    except Exception as exc:
        state.update(
            state="failed",
            active_seeds=[],
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            elapsed_seconds=time.time() - started,
        )
        _write_json(STATUS_PATH, state)
        _log(f"MCTS scale sweep failed: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
