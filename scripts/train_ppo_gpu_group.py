from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from scripts import train_ppo
from swb.search.global_mcts import GlobalPPOKnownDeckMCTSService


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_job_spec(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported grouped PPO job schema")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("grouped PPO job spec requires at least one job")
    seeds: set[int] = set()
    for row in jobs:
        if not isinstance(row, dict):
            raise TypeError("grouped PPO jobs must be objects")
        seed = int(row["seed"])
        if seed in seeds:
            raise ValueError(f"duplicate grouped PPO seed {seed}")
        seeds.add(seed)
        argv = row.get("argv")
        if not isinstance(argv, list) or not all(
            isinstance(value, str) for value in argv
        ):
            raise TypeError("grouped PPO argv must be a list of strings")
        for key in ("stdout", "stderr"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise TypeError(f"grouped PPO {key} must be a path string")
    service = payload.get("search_service")
    if not isinstance(service, dict):
        raise TypeError("grouped PPO job spec requires search_service")
    if int(service.get("process_workers", 0)) <= 0:
        raise ValueError("shared search process_workers must be positive")
    if float(service.get("batch_wait_seconds", -1.0)) < 0:
        raise ValueError("shared search batch wait must be non-negative")
    if int(service.get("max_batch_size", 0)) <= 0:
        raise ValueError("shared search max_batch_size must be positive")
    if not isinstance(payload.get("metrics_output"), str):
        raise TypeError("grouped PPO metrics_output must be a path string")
    return payload


def run_group(spec: dict[str, Any]) -> dict[str, object]:
    jobs = tuple(spec["jobs"])
    service_config = spec["search_service"]
    stop_event = threading.Event()
    start_barrier = threading.Barrier(len(jobs))
    result_lock = threading.Lock()
    job_results: dict[str, dict[str, object]] = {}
    started = time.perf_counter()
    service = GlobalPPOKnownDeckMCTSService(
        process_workers=int(service_config["process_workers"]),
        start_method=str(service_config.get("start_method", "spawn")),
        batch_wait_seconds=float(service_config["batch_wait_seconds"]),
        max_batch_size=int(service_config["max_batch_size"]),
    )

    def run_job(row: dict[str, Any]) -> None:
        seed = int(row["seed"])
        stdout_path = Path(row["stdout"])
        stderr_path = Path(row["stderr"])
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        job_started = time.perf_counter()
        try:
            with (
                stdout_path.open("a", encoding="utf-8") as stdout,
                stderr_path.open("a", encoding="utf-8") as stderr,
            ):
                try:
                    report = train_ppo.main(
                        tuple(row["argv"]),
                        shared_search_service=service,
                        output_handle=stdout,
                        stop_event=stop_event,
                        start_barrier=start_barrier,
                    )
                except BaseException as exc:
                    stop_event.set()
                    try:
                        start_barrier.abort()
                    except threading.BrokenBarrierError:
                        pass
                    traceback.print_exc(file=stderr)
                    stderr.flush()
                    result = {
                        "state": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    result = {
                        "state": "completed",
                        "completed_agent_steps": int(
                            report["completed_agent_steps"]
                        ),
                        "agent_steps_per_second": float(
                            report["agent_steps_per_second"]
                        ),
                    }
        except BaseException as exc:
            stop_event.set()
            try:
                start_barrier.abort()
            except threading.BrokenBarrierError:
                pass
            result = {
                "state": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        result["elapsed_seconds"] = time.perf_counter() - job_started
        with result_lock:
            job_results[str(seed)] = result

    threads = [
        threading.Thread(
            target=run_job,
            args=(row,),
            name=f"swb-ppo-seed-{int(row['seed'])}",
        )
        for row in jobs
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        service.close(timeout_seconds=60.0)

    completed = all(
        row.get("state") == "completed" for row in job_results.values()
    ) and len(job_results) == len(jobs)
    report: dict[str, object] = {
        "schema_version": 1,
        "report_kind": "grouped_ppo_shared_gpu_search_service",
        "state": "completed" if completed else "failed",
        "gpu": spec.get("gpu"),
        "elapsed_seconds": time.perf_counter() - started,
        "search_service_config": dict(service_config),
        "search_service_metrics": service.metrics,
        "jobs": job_results,
    }
    _atomic_json(Path(spec["metrics_output"]), report)
    if not completed:
        failures = {
            seed: row.get("error", "missing result")
            for seed, row in job_results.items()
            if row.get("state") != "completed"
        }
        raise RuntimeError(f"grouped PPO training failed: {failures}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run multiple PPO lineages in one GPU process with one shared "
            "multi-model MCTS tree service"
        )
    )
    parser.add_argument("--job-spec", type=Path, required=True)
    args = parser.parse_args()
    spec = _load_job_spec(args.job_spec)
    report = run_group(spec)
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
