from __future__ import annotations

import importlib.util
import os
import time
import traceback
from pathlib import Path
from typing import Mapping


ROOT = Path("/home/hoo/.local/share/runtime-cache")
WORKSPACE = ROOT / "workspace"
BASE_EXPERIMENT = ROOT / "experiments/pfsp-cross-branch-10m-20260815"
BASE_RUNNER = BASE_EXPERIMENT / "run_pfsp_cross_branch_final_eval.py"
EXPERIMENT = ROOT / "experiments/ppo-mcts-opponent-eval-20260818"
REPORT_ROOT = (
    WORKSPACE
    / "data/reports/league_training/ppo_mcts_opponent_10m_20260816"
    / "search_sparse_2pct_1x16_d8_uniform_root/final_evaluation_vs_control"
)
STATUS_PATH = REPORT_ROOT / "status.json"
LOG_PATH = REPORT_ROOT / "queue.log"
SUMMARY_PATH = REPORT_ROOT / "summary.json"
CONTROL_ROOT = (
    WORKSPACE
    / "data/checkpoints/ppo_pfsp_cross_branch_10m_20260815"
    / "control_B60_long40/final_40m"
)
MCTS_ROOT = (
    WORKSPACE
    / "data/checkpoints/ppo_mcts_opponent_10m_20260816"
    / "search_sparse_2pct_1x16_d8_uniform_root/final_40m"
)
SEEDS = (20261001, 20261002, 20261003, 20261004, 20261005, 20261006)
CUDA_COMPAT_LIBRARY_PATH = (
    "/home/hoo/opt/nvidia/hpc_sdk/Linux_x86_64/24.5/"
    "cuda/12.4/compat:/opt/cuda-12.4.1/lib64"
)
NVML_550_LIBRARY = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.550.54.15"


def _load_base():
    spec = importlib.util.spec_from_file_location("swb_mcts_final_eval_base", BASE_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import final evaluation base: {BASE_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE_MODULE = _load_base()
BASE = BASE_MODULE.BASE


def _configure() -> None:
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    # The server has a 550 kernel driver alongside newer default user-space
    # libraries. Match the already validated training launcher environment
    # before starting MPS or importing CUDA in evaluation children.
    os.environ["LD_LIBRARY_PATH"] = CUDA_COMPAT_LIBRARY_PATH
    os.environ["LD_PRELOAD"] = NVML_550_LIBRARY
    BASE_MODULE.EXPERIMENT = EXPERIMENT
    BASE_MODULE.EVAL_ROOT = REPORT_ROOT
    BASE_MODULE.STATUS_PATH = STATUS_PATH
    BASE_MODULE.LOG_PATH = LOG_PATH
    BASE_MODULE.SUMMARY_PATH = SUMMARY_PATH
    BASE_MODULE.CROSS_MASTER_SEED = 20269601
    BASE_MODULE.PARENT_MASTER_SEED = 20269602
    BASE_MODULE.HEURISTIC_MASTER_SEED = 20269603
    BASE_MODULE.BRANCHES = {
        "control": "control_B60_long40",
        "cross": "search_sparse_2pct_1x16_d8_uniform_root",
    }
    BASE.EXPERIMENT = EXPERIMENT
    BASE.REPORT_ROOT = REPORT_ROOT
    BASE.STATUS_PATH = STATUS_PATH
    BASE.LOG_PATH = LOG_PATH
    BASE.MPS_ROOT = ROOT / "mps/mcts-final-eval"


def _final_entries() -> dict[str, list[dict[str, object]]]:
    roots = {"control": CONTROL_ROOT, "cross": MCTS_ROOT}
    return {
        branch: [
            BASE.checkpoint_entry(
                root / f"seed_{seed}/final.pt",
                generation=40,
                opponent_id=(
                    f"{'mcts' if branch == 'cross' else branch}_seed_{seed}_40m"
                ),
            )
            for seed in SEEDS
        ]
        for branch, root in roots.items()
    }


def _relabel_summary(
    active: Mapping[str, list[dict[str, object]]],
    parents: list[dict[str, object]],
    tactical_path: Path,
) -> dict[str, object]:
    payload = BASE_MODULE._ORIGINAL_BUILD_SUMMARY(
        active,
        parents,
        tactical_path,
    )
    cross = dict(payload.pop("cross_population"))
    rows = []
    for raw in cross["rows"]:
        row = dict(raw)
        row["mcts_seed"] = row.pop("cross_seed")
        rows.append(row)
    control_score = float(cross.pop("control_mean_score_rate"))
    control_same_seed = float(cross.pop("control_same_seed_mean_score_rate"))
    cross.update(
        control_mean_score_rate=control_score,
        mcts_mean_score_rate=1.0 - control_score,
        control_same_seed_mean_score_rate=control_same_seed,
        mcts_same_seed_mean_score_rate=1.0 - control_same_seed,
        rows=rows,
    )
    payload["report_kind"] = "ppo_sparse_mcts_opponent_40m_final_evaluation"
    payload["orientation"] = (
        "control B-40M learner versus sparse-MCTS-trained B-40M opponent; "
        "every report mirrors player side"
    )
    payload["control_vs_mcts"] = cross
    for key in ("vs_B30M_same_lineage", "vs_heuristic_v1", "tactical"):
        section = dict(payload[key])
        section["mcts"] = section.pop("cross")
        payload[key] = section
    payload["branches"] = {
        "control": "B-40M continuation without MCTS-controlled opponents",
        "mcts": (
            "same B-30M sources plus 10M steps with MCTS controlling 2% "
            "of eligible frozen-opponent decisions"
        ),
    }
    return payload


def main() -> int:
    _configure()
    BASE_MODULE.final_entries = _final_entries
    BASE_MODULE._ORIGINAL_BUILD_SUMMARY = BASE_MODULE.build_summary
    BASE_MODULE.build_summary = _relabel_summary
    return int(BASE_MODULE.main())


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        try:
            state = BASE.read_json(STATUS_PATH) if STATUS_PATH.is_file() else {}
            state.update(
                state="failed",
                active_stage="",
                active_jobs=[],
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
                failed_at_epoch_seconds=time.time(),
            )
            BASE.write_status(state)
            BASE.append_log(f"evaluation failed: {type(exc).__name__}: {exc}")
        finally:
            BASE.stop_mps()
        raise
