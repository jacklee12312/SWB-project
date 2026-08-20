from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


SEEDS = (20261001, 20261002, 20261003, 20261004, 20261005, 20261006)
SOURCE_GENERATION = 24
ADDITIONAL_STEPS = 10_000_000
CHECKPOINT_INTERVAL = 1_000_000
SEARCH_PROBABILITY = 0.02
SEARCH_DETERMINIZATIONS = 1
SEARCH_SIMULATIONS = 16
SEARCH_MAX_DEPTH = 8
SEARCH_C_PUCT = 1.5
SEARCH_ROOT_UNIFORM_MIX = 1.0
JOBS_PER_GPU = 3
CUDA_COMPAT_LIBRARY_PATH = (
    "/home/hoo/opt/nvidia/hpc_sdk/Linux_x86_64/24.5/"
    "cuda/12.4/compat:/opt/cuda-12.4.1/lib64"
)
NVML_550_LIBRARY = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.550.54.15"
RUNTIME_SOURCE_FILES = (
    "scripts/run_server_ppo_mcts_opponent_10m.py",
    "scripts/train_ppo.py",
    "scripts/train_ppo_gpu_group.py",
    "swb/rl/checkpoint.py",
    "swb/rl/ppo.py",
    "swb/rl/vector_rollout.py",
    "swb/search/determinization.py",
    "swb/search/global_mcts.py",
    "swb/search/mcts.py",
    "swb/search/multiprocess_mcts.py",
    "swb/search/ppo_evaluator.py",
)


def _load_base(runtime_root: Path) -> Any:
    path = (
        runtime_root
        / "experiments/pfsp-cross-branch-10m-20260815/base_runner_snapshot.py"
    )
    spec = importlib.util.spec_from_file_location("swb_mcts_experiment_base", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import server experiment base: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_by_seed(workspace: Path) -> dict[int, dict[str, object]]:
    path = (
        workspace
        / "data/reports/league_training/pfsp_cross_branch_10m_20260815/"
        "source_population.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {
        int(row["policy_seed"]): dict(row)
        for row in payload["B_30M"]
    }
    if set(rows) != set(SEEDS):
        raise RuntimeError("B-30M source population does not contain all six seeds")
    return rows


def _manifest(workspace: Path, seed: int) -> Path:
    return (
        workspace
        / "data/reports/league_training/pfsp_cross_branch_10m_20260815/"
        "control_B60_long40/source_30m/lineage_manifests"
        / f"seed_{seed}.json"
    )


def _command(
    *,
    python: Path,
    resume: Path,
    checkpoint: Path,
    metrics: Path,
    target_steps: int,
    manifest: Path | None,
    search_target: str,
    search_probability: float,
    search_determinizations: int,
    search_simulations: int,
    search_max_depth: int,
    search_root_uniform_mix: float,
    search_leaf_batch_size: int,
    search_process_workers: int,
    rollout_workers: int,
    central_inference_batch_wait_ms: float,
    search_batch_wait_ms: float,
) -> list[str]:
    command = [
        str(python),
        "-X",
        "utf8",
        "-m",
        "scripts.train_ppo",
        "--resume",
        str(resume),
        "--total-agent-steps",
        str(target_steps),
        "--device",
        "cuda",
        "--rollout-workers",
        str(rollout_workers),
        "--rollout-worker-threads",
        "1",
        "--central-inference-batch-wait-ms",
        str(central_inference_batch_wait_ms),
        "--opponent-model-cache-size",
        "19",
        "--opponent-model-cache-max-mib",
        "1536",
        "--checkpoint",
        str(checkpoint),
        "--checkpoint-interval-agent-steps",
        str(CHECKPOINT_INTERVAL),
        "--metrics-output",
        str(metrics),
        "--resume-runtime-overrides",
        "--resume-opponent-search-overrides",
        "--opponent-search-probability",
        str(search_probability if search_target == "opponent" else 0.0),
        "--learner-search-probability",
        str(search_probability if search_target == "learner" else 0.0),
        "--learner-search-temperature",
        "1.0",
        "--learner-search-policy-coefficient",
        "1.0",
        "--opponent-search-determinizations",
        str(search_determinizations),
        "--opponent-search-simulations",
        str(search_simulations),
        "--opponent-search-max-depth",
        str(search_max_depth),
        "--opponent-search-c-puct",
        str(SEARCH_C_PUCT),
        "--opponent-search-root-uniform-prior-mix",
        str(search_root_uniform_mix),
        "--opponent-search-leaf-batch-size",
        str(search_leaf_batch_size),
        "--opponent-search-tree-workers",
        "1",
        "--opponent-search-process-workers",
        str(search_process_workers),
        "--opponent-search-batch-wait-ms",
        str(search_batch_wait_ms),
        "--opponent-search-reuse-determinized-environment",
    ]
    if manifest is not None:
        command.extend([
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
            str(manifest),
            "--opponent-external-weight",
            "1",
            "--opponent-batching-mode",
            "episode_seed_clustered",
            "--opponent-max-history",
            "4",
            "--opponent-snapshot-interval-steps",
            "250000",
        ])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Continue the six server B-30M lineages with leakage-guarded "
            "MCTS acting on either frozen-opponent or learner decisions"
        )
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=Path("/home/hoo/.local/share/runtime-cache"),
    )
    parser.add_argument(
        "--smoke-steps",
        type=int,
        help="run only seed 20261001 for this many additional steps",
    )
    parser.add_argument(
        "--additional-steps",
        type=int,
        help="override the additional steps for all six seeds",
    )
    parser.add_argument(
        "--use-mps",
        action="store_true",
        help="use the pre-existing server MPS helper when its driver stack works",
    )
    parser.add_argument(
        "--experiment-name",
        default="ppo_mcts_opponent_10m_20260816",
    )
    parser.add_argument(
        "--slug",
        default="search_sparse_2pct_1x16_d8_uniform_root",
    )
    parser.add_argument("--search-probability", type=float, default=SEARCH_PROBABILITY)
    parser.add_argument(
        "--search-target",
        choices=("opponent", "learner"),
        default="opponent",
    )
    parser.add_argument(
        "--search-determinizations",
        type=int,
        default=SEARCH_DETERMINIZATIONS,
    )
    parser.add_argument(
        "--search-simulations",
        type=int,
        default=SEARCH_SIMULATIONS,
    )
    parser.add_argument("--search-max-depth", type=int, default=SEARCH_MAX_DEPTH)
    parser.add_argument(
        "--search-root-uniform-mix",
        type=float,
        default=SEARCH_ROOT_UNIFORM_MIX,
    )
    parser.add_argument("--search-leaf-batch-size", type=int, default=4)
    parser.add_argument("--search-process-workers", type=int, default=0)
    parser.add_argument("--rollout-workers", type=int, default=1)
    parser.add_argument(
        "--central-inference-batch-wait-ms",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--search-batch-wait-ms",
        type=float,
        default=2.0,
    )
    parser.add_argument("--jobs-per-gpu", type=int, default=JOBS_PER_GPU)
    parser.add_argument(
        "--shared-search-per-gpu",
        action="store_true",
        help=(
            "run all lineages assigned to one GPU in one process and share "
            "one multi-model CPU-tree/GPU-leaf MCTS service"
        ),
    )
    parser.add_argument(
        "--shared-search-process-workers",
        type=int,
        default=0,
        help=(
            "CPU tree processes in each per-GPU service; zero uses "
            "search-process-workers multiplied by jobs-per-gpu"
        ),
    )
    args = parser.parse_args()
    if args.smoke_steps is not None and args.additional_steps is not None:
        parser.error("--smoke-steps and --additional-steps are mutually exclusive")
    if args.smoke_steps is not None and args.smoke_steps <= 0:
        parser.error("--smoke-steps must be positive")
    if args.additional_steps is not None and args.additional_steps <= 0:
        parser.error("--additional-steps must be positive")
    if not 0.0 <= args.search_probability <= 1.0:
        parser.error("--search-probability must be between 0 and 1")
    for name in (
        "search_determinizations",
        "search_simulations",
        "search_max_depth",
        "search_leaf_batch_size",
        "jobs_per_gpu",
        "rollout_workers",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.search_process_workers < 0:
        parser.error("--search-process-workers cannot be negative")
    if args.shared_search_process_workers < 0:
        parser.error("--shared-search-process-workers cannot be negative")
    if args.shared_search_per_gpu and args.use_mps:
        parser.error("per-GPU shared search runs one process and cannot use MPS")
    if args.shared_search_per_gpu and args.rollout_workers <= 1:
        parser.error("per-GPU shared search requires --rollout-workers > 1")
    if (
        args.shared_search_per_gpu
        and args.shared_search_process_workers <= 0
        and args.search_process_workers <= 0
    ):
        parser.error(
            "per-GPU shared search requires positive shared or per-job "
            "search process workers"
        )
    if args.central_inference_batch_wait_ms < 0:
        parser.error("--central-inference-batch-wait-ms cannot be negative")
    if args.search_batch_wait_ms < 0:
        parser.error("--search-batch-wait-ms cannot be negative")

    runtime_root = args.runtime_root.resolve()
    workspace = runtime_root / "workspace"
    base = _load_base(runtime_root)
    base.MPS_ROOT = runtime_root / "mps/mcts10"
    base.MPS_PERCENTAGE = 33
    source = _source_by_seed(workspace)
    slug = args.slug
    report_root = (
        workspace
        / "data/reports/league_training"
        / args.experiment_name
        / slug
    )
    checkpoint_root = (
        workspace
        / "data/checkpoints"
        / args.experiment_name
        / slug
    )
    status_path = report_root / "status.json"
    contract_path = report_root / "experiment_contract.json"
    log_path = report_root / "queue.log"
    selected_seeds = (SEEDS[0],) if args.smoke_steps is not None else SEEDS
    additional_steps = (
        int(args.smoke_steps)
        if args.smoke_steps is not None
        else (
            int(args.additional_steps)
            if args.additional_steps is not None
            else ADDITIONAL_STEPS
        )
    )
    contract = {
        "schema_version": 1,
        "report_kind": "ppo_sparse_mcts_opponent_10m_contract",
        "source_generation": SOURCE_GENERATION,
        "source": "B-30M generation_024",
        "source_lineages": {
            str(seed): {
                "checkpoint_path": str(source[seed]["checkpoint_path"]),
                "checkpoint_sha256": str(source[seed]["checkpoint_sha256"]),
                "starting_training_steps": int(source[seed]["training_steps"]),
            }
            for seed in selected_seeds
        },
        "existing_control": "control_B60_long40 final_40m",
        "additional_steps_per_lineage": additional_steps,
        "seeds": list(selected_seeds),
        "ppo_semantics": (
            "learner search actions are excluded from PPO ratio loss and "
            "trained against the complete PUCT visit distribution"
            if args.search_target == "learner"
            else (
                "MCTS controls only frozen non-trainable opponent decisions; "
                "learner actions and PPO old log-probabilities remain on-policy"
            )
        ),
        "search": {
            "target": args.search_target,
            "probability_per_eligible_decision": args.search_probability,
            "determinizations": args.search_determinizations,
            "simulations": args.search_simulations,
            "max_depth": args.search_max_depth,
            "c_puct": SEARCH_C_PUCT,
            "root_uniform_prior_mix": args.search_root_uniform_mix,
            "leaf_batch_size": args.search_leaf_batch_size,
            "tree_workers": 1,
            "process_workers": args.search_process_workers,
            "batch_wait_ms": args.search_batch_wait_ms,
            "process_lifetime": "whole_training_run_with_hot_reconfiguration",
            "unsupported_hidden_state_policy": "fallback_to_raw_frozen_policy",
        },
        "runtime": {
            "jobs_per_gpu": args.jobs_per_gpu,
            "shared_search_per_gpu": args.shared_search_per_gpu,
            "shared_search_process_workers": (
                args.shared_search_process_workers
                if args.shared_search_process_workers > 0
                else args.search_process_workers * args.jobs_per_gpu
            ),
            "rollout_workers": args.rollout_workers,
            "central_inference_batch_wait_ms": (
                args.central_inference_batch_wait_ms
            ),
            "mps_active_thread_percentage": 33,
            "source_sha256": {
                relative: _sha256(workspace / relative)
                for relative in RUNTIME_SOURCE_FILES
            },
        },
        "stopping": "technical failures only; no quality gate",
    }
    _atomic_json(contract_path, contract)
    status: dict[str, object] = {
        "schema_version": 1,
        "state": "starting",
        "started_at_epoch_seconds": time.time(),
        "selected_seeds": list(selected_seeds),
        "additional_steps": additional_steps,
        "active_jobs": [],
        "completed_jobs": [],
    }
    _atomic_json(status_path, status)
    report_root.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")

    def job_environment(gpu: int) -> dict[str, str]:
        if args.use_mps:
            return base.mps_environment(gpu)
        environment = dict(os.environ)
        environment.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "LD_LIBRARY_PATH": CUDA_COMPAT_LIBRARY_PATH,
            "LD_PRELOAD": NVML_550_LIBRARY,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONPATH": str(workspace),
            "PYTHONUNBUFFERED": "1",
        })
        for key in (
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
        ):
            environment.pop(key, None)
        return environment

    jobs: list[dict[str, object]] = []
    for index, seed in enumerate(selected_seeds):
        row = source[seed]
        parent = workspace / str(row["checkpoint_path"])
        target_steps = int(row["training_steps"]) + additional_steps
        suffix = "smoke" if args.smoke_steps is not None else "final_40m"
        checkpoint = checkpoint_root / suffix / f"seed_{seed}/final.pt"
        metrics = report_root / "training" / f"seed_{seed}.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        metrics.parent.mkdir(parents=True, exist_ok=True)
        jobs.append({
            "seed": seed,
            "gpu": index // args.jobs_per_gpu,
            "parent": parent,
            "target_steps": target_steps,
            "checkpoint": checkpoint,
            "metrics": metrics,
            "manifest": _manifest(workspace, seed),
        })

    processes: list[dict[str, object]] = []
    try:
        if args.use_mps:
            os.environ["LD_LIBRARY_PATH"] = CUDA_COMPAT_LIBRARY_PATH
            os.environ["LD_PRELOAD"] = NVML_550_LIBRARY
            base.start_mps()
        if args.shared_search_per_gpu:
            jobs_by_gpu: dict[int, list[dict[str, object]]] = {}
            for job in jobs:
                jobs_by_gpu.setdefault(int(job["gpu"]), []).append(job)
            for gpu, gpu_jobs in sorted(jobs_by_gpu.items()):
                grouped_jobs = []
                for job in gpu_jobs:
                    command = _command(
                        python=runtime_root / "envs/swb-py311/bin/python",
                        resume=Path(job["parent"]),
                        checkpoint=Path(job["checkpoint"]),
                        metrics=Path(job["metrics"]),
                        target_steps=int(job["target_steps"]),
                        manifest=Path(job["manifest"]),
                        search_target=args.search_target,
                        search_probability=args.search_probability,
                        search_determinizations=args.search_determinizations,
                        search_simulations=args.search_simulations,
                        search_max_depth=args.search_max_depth,
                        search_root_uniform_mix=args.search_root_uniform_mix,
                        search_leaf_batch_size=args.search_leaf_batch_size,
                        search_process_workers=max(
                            1, args.search_process_workers
                        ),
                        rollout_workers=args.rollout_workers,
                        central_inference_batch_wait_ms=(
                            args.central_inference_batch_wait_ms
                        ),
                        search_batch_wait_ms=args.search_batch_wait_ms,
                    )
                    grouped_jobs.append({
                        "seed": int(job["seed"]),
                        "argv": command[5:],
                        "stdout": str(
                            Path(job["metrics"]).with_suffix(".log")
                        ),
                        "stderr": str(
                            Path(job["metrics"]).with_suffix(
                                ".stderr.log"
                            )
                        ),
                    })
                group_metrics = report_root / "training" / (
                    f"gpu_{gpu}_shared_search.json"
                )
                group_spec_path = report_root / "runtime" / (
                    f"gpu_{gpu}_shared_search_jobs.json"
                )
                shared_process_workers = (
                    args.shared_search_process_workers
                    if args.shared_search_process_workers > 0
                    else args.search_process_workers * len(gpu_jobs)
                )
                _atomic_json(group_spec_path, {
                    "schema_version": 1,
                    "gpu": gpu,
                    "metrics_output": str(group_metrics),
                    "search_service": {
                        "process_workers": shared_process_workers,
                        "start_method": "spawn",
                        "batch_wait_seconds": (
                            args.search_batch_wait_ms / 1000.0
                        ),
                        "max_batch_size": (
                            args.rollout_workers * len(gpu_jobs)
                        ),
                    },
                    "jobs": grouped_jobs,
                })
                stdout = group_metrics.with_suffix(".log").open(
                    "a", encoding="utf-8"
                )
                stderr = group_metrics.with_suffix(".stderr.log").open(
                    "a", encoding="utf-8"
                )
                process = subprocess.Popen(
                    [
                        str(runtime_root / "envs/swb-py311/bin/python"),
                        "-X",
                        "utf8",
                        "-m",
                        "scripts.train_ppo_gpu_group",
                        "--job-spec",
                        str(group_spec_path),
                    ],
                    cwd=workspace,
                    env=job_environment(gpu),
                    stdout=stdout,
                    stderr=stderr,
                )
                process_job: dict[str, object] = {
                    "seeds": [int(job["seed"]) for job in gpu_jobs],
                    "gpu": gpu,
                    "process": process,
                    "stdout": stdout,
                    "stderr": stderr,
                }
                processes.append(process_job)
                log(
                    f"started shared-search seeds={process_job['seeds']} "
                    f"pid={process.pid} gpu={gpu} "
                    f"tree_workers={shared_process_workers}"
                )
                time.sleep(2)
        else:
            for job in jobs:
                stdout = Path(job["metrics"]).with_suffix(".log").open(
                    "a", encoding="utf-8"
                )
                stderr = Path(job["metrics"]).with_suffix(
                    ".stderr.log"
                ).open("a", encoding="utf-8")
                process = subprocess.Popen(
                    _command(
                        python=runtime_root / "envs/swb-py311/bin/python",
                        resume=Path(job["parent"]),
                        checkpoint=Path(job["checkpoint"]),
                        metrics=Path(job["metrics"]),
                        target_steps=int(job["target_steps"]),
                        manifest=Path(job["manifest"]),
                        search_target=args.search_target,
                        search_probability=args.search_probability,
                        search_determinizations=args.search_determinizations,
                        search_simulations=args.search_simulations,
                        search_max_depth=args.search_max_depth,
                        search_root_uniform_mix=args.search_root_uniform_mix,
                        search_leaf_batch_size=args.search_leaf_batch_size,
                        search_process_workers=args.search_process_workers,
                        rollout_workers=args.rollout_workers,
                        central_inference_batch_wait_ms=(
                            args.central_inference_batch_wait_ms
                        ),
                        search_batch_wait_ms=args.search_batch_wait_ms,
                    ),
                    cwd=workspace,
                    env=job_environment(int(job["gpu"])),
                    stdout=stdout,
                    stderr=stderr,
                )
                job.update(
                    process=process,
                    stdout=stdout,
                    stderr=stderr,
                    seeds=[int(job["seed"])],
                )
                processes.append(job)
                log(
                    f"started seed={job['seed']} pid={process.pid} "
                    f"gpu={job['gpu']} target_steps={job['target_steps']}"
                )
                time.sleep(2)
        status["active_jobs"] = [
            seed for row in processes for seed in row["seeds"]
        ]
        status["state"] = "running"
        _atomic_json(status_path, status)

        while processes:
            time.sleep(5)
            for job in list(processes):
                process = job["process"]
                return_code = process.poll()
                if return_code is None:
                    continue
                job["stdout"].close()
                job["stderr"].close()
                processes.remove(job)
                if return_code != 0:
                    raise RuntimeError(
                        f"seeds {job['seeds']} failed with exit code "
                        f"{return_code}"
                    )
                log(f"completed seeds={job['seeds']}")
                status["completed_jobs"].extend(job["seeds"])
                status["active_jobs"] = [
                    seed for row in processes for seed in row["seeds"]
                ]
                _atomic_json(status_path, status)
        status["state"] = "completed"
        status["completed_at_epoch_seconds"] = time.time()
        _atomic_json(status_path, status)
    except BaseException as exc:
        status["state"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_json(status_path, status)
        for job in processes:
            process = job["process"]
            if process.poll() is None:
                process.terminate()
        raise
    finally:
        if args.use_mps:
            base.stop_mps()


if __name__ == "__main__":
    main()
