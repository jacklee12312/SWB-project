from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from scripts.report_ppo_league_evolving import ACTIVE_SEEDS
from scripts.report_ppo_league_scale_5m import build_lineage_manifests
from scripts.report_ppo_league_scale_20m import (
    CONTRACT_OUTPUT,
    FINAL_GENERATION,
    PFSP_PAIR_GAMES,
    SCHEDULE_OUTPUT,
    SOURCE_ACTIVE_PAYOFF_OUTPUT,
    SOURCE_GENERATION,
    SOURCE_LINEAGE_MANIFEST_DIRECTORY,
    SOURCE_PAYOFF_MASTER_SEED,
    SOURCE_POPULATION_OUTPUT,
    _artifacts,
)
from scripts.run_ppo_league_generations import (
    _append_log,
    _atomic_json,
    _build_active_payoff,
    _read_json,
    _repo_path,
)
from scripts.run_ppo_league_scale_5m import (
    Scale5MRunner,
    _active_by_seed,
    _generation_directory,
)


DEFAULT_REPORT_ROOT = Path(
    "data/reports/league_training/scale_20m/generations"
)
DEFAULT_CHECKPOINT_ROOT = Path("data/checkpoints/ppo_league_scale_20m")


def verify_frozen_artifacts() -> None:
    for path, expected in _artifacts().items():
        resolved = _repo_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"missing frozen 20M artifact {resolved}; run "
                "python -m scripts.report_ppo_league_scale_20m --write"
            )
        if resolved.read_bytes() != expected:
            raise ValueError(f"frozen 20M artifact differs: {resolved}")


class Scale20MRunner(Scale5MRunner):
    def __init__(
        self,
        *,
        report_root: Path,
        checkpoint_root: Path,
        lineage_order: Sequence[int],
        max_target_generation: int,
    ) -> None:
        super().__init__(
            report_root=report_root,
            checkpoint_root=checkpoint_root,
            lineage_order=lineage_order,
            max_target_generation=max_target_generation,
            contract_output=CONTRACT_OUTPUT,
            schedule_output=SCHEDULE_OUTPUT,
            source_generation=SOURCE_GENERATION,
            source_population_output=SOURCE_POPULATION_OUTPUT,
            source_lineage_manifest_directory=(
                SOURCE_LINEAGE_MANIFEST_DIRECTORY
            ),
            artifact_verifier=verify_frozen_artifacts,
            queue_report_kind="ppo_league_scale_only_20m_queue_status",
            completion_message="Scale-only 20M queue completed.",
            compile_central_inference=True,
        )

    def _prepare_source_pfsp(self) -> None:
        population = _read_json(SOURCE_POPULATION_OUTPUT)
        active = _active_by_seed(population)
        for left_index, left_seed in enumerate(ACTIVE_SEEDS):
            for right_seed in ACTIVE_SEEDS[left_index + 1 :]:
                self._ensure_active_evaluation(
                    generation=SOURCE_GENERATION,
                    master_seed=SOURCE_PAYOFF_MASTER_SEED,
                    learner=active[left_seed],
                    opponent=active[right_seed],
                )
        generation_directory = _generation_directory(
            self.report_root, SOURCE_GENERATION
        )
        active_payoff = _build_active_payoff(
            generation=SOURCE_GENERATION,
            active_entries=[active[seed] for seed in ACTIVE_SEEDS],
            evaluation_directory=(
                generation_directory / "active_evaluations"
            ),
            master_seed=SOURCE_PAYOFF_MASTER_SEED,
            games_per_pair=PFSP_PAIR_GAMES,
            require_zero_truncations=False,
        )
        manifests = build_lineage_manifests(
            population=population,
            active_payoff=active_payoff,
            generation=SOURCE_GENERATION,
            scale_contract_output=CONTRACT_OUTPUT,
        )
        _atomic_json(SOURCE_ACTIVE_PAYOFF_OUTPUT, active_payoff)
        for seed, manifest in manifests.items():
            _atomic_json(
                SOURCE_LINEAGE_MANIFEST_DIRECTORY / f"seed_{seed}.json",
                manifest,
            )
        _append_log(
            self.log_path,
            "Published source G8 PFSP weights for the 7M-to-20M queue.",
        )

    def run(self) -> None:
        self._prepare_source_pfsp()
        super().run()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scale six frozen G8 PFSP lineages from nominal 7M to 20M "
            "without quality gates or archive audits."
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
    runner = Scale20MRunner(
        report_root=args.report_root,
        checkpoint_root=args.checkpoint_root,
        lineage_order=order,
        max_target_generation=args.max_target_generation,
    )
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
