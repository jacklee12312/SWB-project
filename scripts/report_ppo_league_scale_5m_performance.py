from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

from scripts.report_ppo_league_baseline import ROOT, render_json
from scripts.report_ppo_league_scale_5m import (
    CENTRAL_INFERENCE_BATCH_WAIT_MS,
    OPPONENT_MODEL_CACHE_MAX_MIB,
    OPPONENT_MODEL_CACHE_SIZE,
    ROLLOUT_WORKERS,
    ROLLOUT_WORKER_THREADS,
)


RAW_ROOT = Path(
    "data/reports/league_training/scale_5m/performance/raw"
)
OUTPUT = Path(
    "data/reports/league_training/scale_5m/performance_summary.json"
)
SOURCES = {
    "short_baseline": RAW_ROOT / "baseline_7w2t_3ms.json",
    "short_finalist_before_validation_change": (
        RAW_ROOT / "candidate_18w1t_3ms.json"
    ),
    "short_finalist": (
        RAW_ROOT / "candidate_18w1t_3ms_validation_once.json"
    ),
    "formal_3ms": RAW_ROOT / "formal_18w1t_3ms_50k.json",
    "formal_5ms": RAW_ROOT / "formal_18w1t_5ms_50k.json",
    "system_safety": RAW_ROOT / "finalist_18w1t_3ms_system.json",
}


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _read(path: Path) -> dict[str, object]:
    payload = json.loads(_repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with _repo_path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sps(report: Mapping[str, object]) -> float:
    return float(report["result"]["agent_steps_per_second"])  # type: ignore[index]


def _field_total(
    report: Mapping[str, object],
    section: str,
    field: str,
) -> float:
    return float(
        report["steady_state"][section]["fields"][field]["total"]  # type: ignore[index]
    )


def _assert_runtime(
    report: Mapping[str, object],
    *,
    workers: int,
    threads: int,
    wait_ms: float,
) -> None:
    runtime = report["runtime_rollout_configuration"]
    if (
        int(runtime["rollout_workers"]) != workers
        or int(runtime["worker_torch_threads"]) != threads
        or abs(
            float(runtime["central_inference_batch_wait_seconds"])
            - wait_ms / 1000.0
        )
        > 1e-12
    ):
        raise ValueError("performance source runtime does not match its label")
    if not bool(report["checkpoint_unchanged"]):
        raise ValueError("performance source changed the frozen checkpoint")


def build_report() -> dict[str, object]:
    reports = {name: _read(path) for name, path in SOURCES.items()}
    _assert_runtime(
        reports["short_baseline"], workers=7, threads=2, wait_ms=3.0
    )
    for name, wait_ms in (
        ("short_finalist_before_validation_change", 3.0),
        ("short_finalist", 3.0),
        ("formal_3ms", 3.0),
        ("formal_5ms", 5.0),
        ("system_safety", 3.0),
    ):
        _assert_runtime(
            reports[name], workers=18, threads=1, wait_ms=wait_ms
        )

    baseline_sps = _sps(reports["short_baseline"])
    finalist_sps = _sps(reports["short_finalist"])
    formal_3ms_sps = _sps(reports["formal_3ms"])
    formal_5ms_sps = _sps(reports["formal_5ms"])
    validation_before = _field_total(
        reports["short_finalist_before_validation_change"],
        "update",
        "parameter_validation_seconds",
    )
    validation_after = _field_total(
        reports["short_finalist"],
        "update",
        "parameter_validation_seconds",
    )
    safety = reports["system_safety"]["system_monitor"]["summary"]  # type: ignore[index]
    if not bool(safety["passed"]):
        raise ValueError("18-worker system safety profile did not pass")

    return {
        "schema_version": 1,
        "report_kind": "ppo_league_scale_5m_performance_decision",
        "scope": (
            "same frozen G2 learner and 18-opponent scale manifest; "
            "profiling updates the model only in memory"
        ),
        "adopted_runtime": {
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
            "system_resource_monitor_during_scale": False,
        },
        "screen": {
            "baseline_7w2t_3ms_agent_steps_per_second": baseline_sps,
            "finalist_18w1t_3ms_agent_steps_per_second": finalist_sps,
            "relative_gain": (finalist_sps / baseline_sps) - 1.0,
        },
        "formal_wait_comparison": {
            "additional_agent_steps_requested_per_run": 51_200,
            "excluded_warmup_updates": 2,
            "fork_master_seed": 20_269_002,
            "three_ms_agent_steps_per_second": formal_3ms_sps,
            "five_ms_agent_steps_per_second": formal_5ms_sps,
            "three_ms_relative_gain": (
                formal_3ms_sps / formal_5ms_sps
            ) - 1.0,
            "decision": "adopt_3ms",
        },
        "parameter_validation_optimization": {
            "behavior": (
                "retain per-minibatch finite loss/gradient checks and run "
                "the complete model-parameter scan once before update returns"
            ),
            "steady_update_sample_count": 5,
            "before_seconds": validation_before,
            "after_seconds": validation_after,
            "relative_reduction": 1.0 - validation_after / validation_before,
        },
        "system_safety": {
            key: safety[key]
            for key in (
                "sample_count",
                "ram_used_peak_bytes",
                "pagefile_sin_change_bytes",
                "pagefile_sout_change_bytes",
                "gpu_memory_peak_mib",
                "gpu_utilization_median_percent",
                "gpu_utilization_p95_percent",
                "gpu_temperature_peak_celsius",
                "gpu_any_hardware_throttle",
                "no_page_in_or_page_out",
                "passed",
            )
        },
        "environment_limit": {
            "torch_version": reports["system_safety"]["hardware"][  # type: ignore[index]
                "torch_version"
            ],
            "cuda_version": reports["system_safety"]["hardware"][  # type: ignore[index]
                "cuda_version"
            ],
            "torch_compile_inductor": "not_adopted_missing_triton",
        },
        "sources": {
            name: {
                "path": path.as_posix(),
                "sha256": _sha256(path),
            }
            for name, path in SOURCES.items()
        },
        "passed": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize the measured 5M League runtime decision"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report()
    destination = _repo_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_json(report))
    print(json.dumps({
        "output": str(args.output),
        "adopted_runtime": report["adopted_runtime"],
        "screen_relative_gain": report["screen"]["relative_gain"],
        "passed": report["passed"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
