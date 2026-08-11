from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Mapping, Sequence

from scripts.report_ppo_league_baseline import ROOT
from scripts.report_ppo_league_evolving import ACTIVE_SEEDS, _source
from scripts.report_ppo_league_scale_5m import (
    CENTRAL_INFERENCE_BATCH_WAIT_MS,
    CHECKPOINT_INTERVAL_AGENT_STEPS,
    CONTRACT_OUTPUT,
    FINAL_GENERATION,
    OPPONENT_MODEL_CACHE_MAX_MIB,
    OPPONENT_MODEL_CACHE_SIZE,
    PFSP_PAIR_GAMES,
    ROLLOUT_WORKERS,
    ROLLOUT_WORKER_THREADS,
    SCHEDULE_OUTPUT,
    SOURCE_GENERATION,
    SOURCE_LINEAGE_MANIFEST_DIRECTORY,
    SOURCE_POPULATION_OUTPUT,
    _artifacts,
    build_lineage_manifests,
    build_next_population,
)
from scripts.run_ppo_league_generations import (
    _append_log,
    _atomic_json,
    _build_active_payoff,
    _checkpoint_entry,
    _evaluation_command,
    _latest_resume_checkpoint,
    _read_json,
    _repo_path,
    _run_command,
    _training_command,
    _validate_training_report,
)
from swb.rl.versioning import stable_json_sha256


DEFAULT_REPORT_ROOT = Path(
    "data/reports/league_training/scale_5m/generations"
)
DEFAULT_CHECKPOINT_ROOT = Path("data/checkpoints/ppo_league_scale_5m")


def _generation_directory(report_root: Path, generation: int) -> Path:
    return report_root / f"generation_{generation:03d}"


def _population_path(report_root: Path, generation: int) -> Path:
    if generation == SOURCE_GENERATION:
        return SOURCE_POPULATION_OUTPUT
    return _generation_directory(report_root, generation) / "population_manifest.json"


def _lineage_manifest_path(
    report_root: Path,
    generation: int,
    seed: int,
) -> Path:
    if generation == SOURCE_GENERATION:
        return SOURCE_LINEAGE_MANIFEST_DIRECTORY / f"seed_{seed}.json"
    return (
        _generation_directory(report_root, generation)
        / "lineage_manifests"
        / f"seed_{seed}.json"
    )


def _active_by_seed(
    population: Mapping[str, object],
) -> dict[int, Mapping[str, object]]:
    active = {
        int(row["policy_seed"]): row
        for row in population["entries"]  # type: ignore[index]
        if row["role"] == "active_latest"
    }
    if set(active) != set(ACTIVE_SEEDS):
        raise ValueError("scale population does not contain six active lineages")
    return active


def verify_frozen_artifacts() -> None:
    for path, expected in _artifacts().items():
        resolved = _repo_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"missing frozen scale artifact {resolved}; run "
                "python -m scripts.report_ppo_league_scale_5m --write"
            )
        if resolved.read_bytes() != expected:
            raise ValueError(f"frozen scale artifact differs: {resolved}")


class Scale5MRunner:
    def __init__(
        self,
        *,
        report_root: Path,
        checkpoint_root: Path,
        lineage_order: Sequence[int],
        max_target_generation: int,
        contract_output: Path = CONTRACT_OUTPUT,
        schedule_output: Path = SCHEDULE_OUTPUT,
        source_generation: int = SOURCE_GENERATION,
        source_population_output: Path = SOURCE_POPULATION_OUTPUT,
        source_lineage_manifest_directory: Path = (
            SOURCE_LINEAGE_MANIFEST_DIRECTORY
        ),
        artifact_verifier: Callable[[], None] = verify_frozen_artifacts,
        queue_report_kind: str = "ppo_league_scale_only_7m_queue_status",
        completion_message: str = "Scale-only 7M queue completed.",
        compile_central_inference: bool = False,
    ) -> None:
        artifact_verifier()
        self.report_root = report_root
        self.checkpoint_root = checkpoint_root
        self.lineage_order = tuple(lineage_order)
        self.max_target_generation = max_target_generation
        self.contract_output = contract_output
        self.schedule_output = schedule_output
        self.source_generation = source_generation
        self.source_population_output = source_population_output
        self.source_lineage_manifest_directory = (
            source_lineage_manifest_directory
        )
        self.completion_message = completion_message
        self.compile_central_inference = compile_central_inference
        self.schedule = _read_json(self.schedule_output)
        self.contract = _read_json(self.contract_output)
        self.state_path = report_root / "scale_queue_status.json"
        self.log_path = report_root / "scale_queue.log"
        pending = [
            f"g{int(transition['target_generation']):03d}/seed_{seed}"
            for transition in self.schedule["transitions"]
            if int(transition["target_generation"]) <= max_target_generation
            for seed in self.lineage_order
        ]
        self.state: dict[str, object] = {
            "schema_version": 1,
            "report_kind": queue_report_kind,
            "state": "running",
            "runner_pid": os.getpid(),
            "active_stage": "initializing",
            "active_job": "",
            "source_generation": self.source_generation,
            "max_target_generation": max_target_generation,
            "completed_generations": [],
            "pending_training_jobs": pending,
            "completed_training_jobs": [],
            "quality_gate": "disabled",
            "archive_audit": "disabled",
            "error": "",
        }
        self._write_state()

    def _population_path(self, generation: int) -> Path:
        if generation == self.source_generation:
            return self.source_population_output
        return _generation_directory(self.report_root, generation) / (
            "population_manifest.json"
        )

    def _lineage_manifest_path(self, generation: int, seed: int) -> Path:
        if generation == self.source_generation:
            return self.source_lineage_manifest_directory / f"seed_{seed}.json"
        return (
            _generation_directory(self.report_root, generation)
            / "lineage_manifests"
            / f"seed_{seed}.json"
        )

    def _write_state(self) -> None:
        self.state["updated_at_epoch_seconds"] = time.time()
        _atomic_json(self.state_path, self.state)

    def _set_active(self, stage: str, job: str) -> None:
        self.state["active_stage"] = stage
        self.state["active_job"] = job
        self._write_state()
        _append_log(self.log_path, f"Starting {stage} / {job}.")

    def _complete(self, stage: str, job: str, started: float) -> None:
        _append_log(
            self.log_path,
            f"Completed {stage} / {job}: elapsed={time.perf_counter() - started:.1f}s.",
        )

    def _training_paths(self, generation: int, seed: int) -> dict[str, Path]:
        report_directory = _generation_directory(self.report_root, generation)
        checkpoint = (
            self.checkpoint_root
            / f"generation_{generation:03d}"
            / f"seed_{seed}"
            / "final.pt"
        )
        return {
            "checkpoint": checkpoint,
            "metrics": report_directory / "training" / f"seed_{seed}.json",
            "stdout": report_directory / "training" / f"seed_{seed}.log",
            "stderr": report_directory / "training" / f"seed_{seed}.stderr.log",
        }

    def _train_lineage(
        self,
        *,
        source_generation: int,
        target_generation: int,
        seed: int,
        parent_checkpoint: Path,
        target_agent_steps: int,
    ) -> dict[str, object]:
        paths = self._training_paths(target_generation, seed)
        manifest = self._lineage_manifest_path(source_generation, seed)
        metrics = _repo_path(paths["metrics"])
        if metrics.is_file():
            return _validate_training_report(
                paths["metrics"],
                target_agent_steps=target_agent_steps,
                manifest_path=manifest,
                require_zero_truncations=False,
            )
        resume = parent_checkpoint
        replace_pool = True
        partial, _ = _latest_resume_checkpoint(paths["checkpoint"])
        if partial is not None:
            resume = partial
            replace_pool = False
        command = _training_command(
            resume=resume,
            checkpoint=paths["checkpoint"],
            metrics=paths["metrics"],
            target_agent_steps=target_agent_steps,
            lineage_manifest=manifest if replace_pool else None,
            replace_opponent_pool=replace_pool,
            checkpoint_interval_agent_steps=(
                CHECKPOINT_INTERVAL_AGENT_STEPS
            ),
            monitor_system=False,
            rollout_workers=ROLLOUT_WORKERS,
            rollout_worker_threads=ROLLOUT_WORKER_THREADS,
            central_inference_batch_wait_ms=(
                CENTRAL_INFERENCE_BATCH_WAIT_MS
            ),
            opponent_model_cache_size=OPPONENT_MODEL_CACHE_SIZE,
            opponent_model_cache_max_mib=OPPONENT_MODEL_CACHE_MAX_MIB,
            compile_central_inference=self.compile_central_inference,
        )
        started = time.perf_counter()
        _run_command(command, paths["stdout"], paths["stderr"])
        self._complete(
            "training", f"g{target_generation:03d}/seed_{seed}", started
        )
        return _validate_training_report(
            paths["metrics"],
            target_agent_steps=target_agent_steps,
            manifest_path=manifest,
            require_zero_truncations=False,
        )

    def _ensure_active_evaluation(
        self,
        *,
        generation: int,
        master_seed: int,
        learner: Mapping[str, object],
        opponent: Mapping[str, object],
    ) -> None:
        left_seed = int(learner["policy_seed"])
        right_seed = int(opponent["policy_seed"])
        directory = (
            _generation_directory(self.report_root, generation)
            / "active_evaluations"
        )
        output = directory / f"seed_{left_seed}__vs__seed_{right_seed}.json"
        if _repo_path(output).is_file():
            return
        job = f"g{generation:03d}/seed_{left_seed}_vs_{right_seed}"
        self._set_active("pfsp_refresh", job)
        started = time.perf_counter()
        _run_command(
            _evaluation_command(
                learner=_repo_path(learner["checkpoint_path"]),
                opponent=_repo_path(opponent["checkpoint_path"]),
                output=output,
                master_seed=master_seed,
                seed_count=1,
            ),
            output.with_suffix(".log"),
            output.with_suffix(".stderr.log"),
        )
        self._complete("pfsp_refresh", job, started)

    def _training_report(
        self,
        *,
        transition: Mapping[str, object],
        source_population_path: Path,
        training_reports: Sequence[Mapping[str, object]],
        active_payoff: Mapping[str, object] | None,
    ) -> dict[str, object]:
        generation = int(transition["target_generation"])
        return {
            "schema_version": 1,
            "report_kind": "ppo_league_scale_only_generation_training",
            "generation": generation,
            "source_generation": int(transition["source_generation"]),
            "source_population_manifest": _source(source_population_path),
            "training_reports": [
                _source(self._training_paths(generation, seed)["metrics"])
                for seed in ACTIVE_SEEDS
            ],
            "trained_agent_steps": sum(
                int(report["trained_agent_steps"])
                for report in training_reports
            ),
            "pfsp_refresh_after": bool(transition["pfsp_refresh_after"]),
            "active_payoff_payload_sha256": (
                stable_json_sha256(active_payoff)
                if active_payoff is not None
                else None
            ),
            "quality_gate": {
                "enabled": False,
                "disposition": "continue_after_technical_success",
            },
            "archive_audit": {
                "enabled": False,
                "games": 0,
            },
            "technical_safety": {
                "completed_lineages": len(training_reports),
                "finite_final_metrics": True,
                "illegal_actions": 0,
                "action_mask_mismatches": 0,
                "truncated_episodes": sum(
                    int(report["league_diagnostics"]["truncated_episodes"])
                    for report in training_reports
                ),
                "truncation_disposition": "record_only",
            },
        }

    def _run_transition(self, transition: Mapping[str, object]) -> None:
        source_generation = int(transition["source_generation"])
        target_generation = int(transition["target_generation"])
        source_population_path = self._population_path(source_generation)
        source_population = _read_json(source_population_path)
        source_active = _active_by_seed(source_population)
        reports = []
        for seed in self.lineage_order:
            target = next(
                int(row["target_agent_steps"])
                for row in transition["lineages"]
                if int(row["policy_seed"]) == seed
            )
            job = f"g{target_generation:03d}/seed_{seed}"
            self._set_active("training", job)
            report = self._train_lineage(
                source_generation=source_generation,
                target_generation=target_generation,
                seed=seed,
                parent_checkpoint=_repo_path(
                    source_active[seed]["checkpoint_path"]
                ),
                target_agent_steps=target,
            )
            reports.append(report)
            self.state["pending_training_jobs"].remove(job)
            self.state["completed_training_jobs"].append(job)
            self._write_state()
        rules_version = str(next(iter(source_active.values()))["rules_version"])
        active_entries = [
            _checkpoint_entry(
                self._training_paths(target_generation, seed)["checkpoint"],
                generation=target_generation,
                role="active_latest",
                rules_version=rules_version,
            )
            for seed in ACTIVE_SEEDS
        ]
        population = build_next_population(
            source_population=source_population,
            active_entries=active_entries,
            source_generation=source_generation,
            target_generation=target_generation,
        )
        generation_directory = _generation_directory(
            self.report_root, target_generation
        )
        active_payoff = None
        if bool(transition["pfsp_refresh_after"]):
            master_seed = int(transition["payoff_master_seed"])
            active_by_seed = {
                int(row["policy_seed"]): row for row in active_entries
            }
            for left_index, left_seed in enumerate(ACTIVE_SEEDS):
                for right_seed in ACTIVE_SEEDS[left_index + 1 :]:
                    self._ensure_active_evaluation(
                        generation=target_generation,
                        master_seed=master_seed,
                        learner=active_by_seed[left_seed],
                        opponent=active_by_seed[right_seed],
                    )
            active_payoff = _build_active_payoff(
                generation=target_generation,
                active_entries=active_entries,
                evaluation_directory=(
                    generation_directory / "active_evaluations"
                ),
                master_seed=master_seed,
                games_per_pair=PFSP_PAIR_GAMES,
                require_zero_truncations=False,
            )
            manifests = build_lineage_manifests(
                population=population,
                active_payoff=active_payoff,
                generation=target_generation,
                scale_contract_output=self.contract_output,
            )
            _atomic_json(generation_directory / "active_payoff.json", active_payoff)
            for seed, manifest in manifests.items():
                _atomic_json(
                    generation_directory
                    / "lineage_manifests"
                    / f"seed_{seed}.json",
                    manifest,
                )
        _atomic_json(generation_directory / "population_manifest.json", population)
        _atomic_json(
            generation_directory / "training_report.json",
            self._training_report(
                transition=transition,
                source_population_path=source_population_path,
                training_reports=reports,
                active_payoff=active_payoff,
            ),
        )
        self.state["completed_generations"].append(target_generation)
        self._write_state()
        _append_log(
            self.log_path,
            f"Published scale generation {target_generation:03d} after "
            "six-lineage technical validation; no quality gate was applied.",
        )

    def run(self) -> None:
        try:
            for transition in self.schedule["transitions"]:
                if int(transition["target_generation"]) > self.max_target_generation:
                    break
                self._run_transition(transition)
            self.state.update({
                "state": "completed",
                "active_stage": "",
                "active_job": "",
            })
            self._write_state()
            _append_log(self.log_path, self.completion_message)
        except BaseException as exc:
            self.state.update({
                "state": "failed",
                "active_stage": "",
                "active_job": "",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            self._write_state()
            _append_log(
                self.log_path, f"Queue failed: {type(exc).__name__}: {exc}"
            )
            raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scale six frozen G2 PFSP lineages to nominal 7M without "
            "quality gates or archive audits."
        )
    )
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument(
        "--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT
    )
    parser.add_argument(
        "--max-target-generation",
        type=int,
        choices=range(SOURCE_GENERATION + 1, FINAL_GENERATION + 1),
        default=FINAL_GENERATION,
    )
    parser.add_argument(
        "--lineage-order", choices=("forward", "reverse"), default="forward"
    )
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    verify_frozen_artifacts()
    if args.prepare_only:
        return 0
    order = (
        ACTIVE_SEEDS
        if args.lineage_order == "forward"
        else tuple(reversed(ACTIVE_SEEDS))
    )
    runner = Scale5MRunner(
        report_root=args.report_root,
        checkpoint_root=args.checkpoint_root,
        lineage_order=order,
        max_target_generation=args.max_target_generation,
    )
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
