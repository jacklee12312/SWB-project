from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.report_ppo_league_baseline import ROOT
from scripts.report_ppo_league_evolving import ACTIVE_SEEDS
from scripts.report_ppo_league_scale_20m import (
    CONTRACT_OUTPUT,
    FINAL_GENERATION,
    PFSP_PAIR_GAMES,
    SCHEDULE_OUTPUT,
    SOURCE_GENERATION,
    SOURCE_POPULATION_OUTPUT,
    _artifacts,
)
from scripts.run_ppo_league_scale_20m import (
    Scale20MRunner,
    verify_frozen_artifacts,
)


class PPOLeagueScale20MTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = json.loads(
            (ROOT / CONTRACT_OUTPUT).read_text(encoding="utf-8")
        )
        cls.schedule = json.loads(
            (ROOT / SCHEDULE_OUTPUT).read_text(encoding="utf-8")
        )
        cls.population = json.loads(
            (ROOT / SOURCE_POPULATION_OUTPUT).read_text(encoding="utf-8")
        )

    def test_frozen_artifacts_are_byte_stable(self) -> None:
        verify_frozen_artifacts()
        for path, expected in _artifacts().items():
            self.assertEqual((ROOT / path).read_bytes(), expected)

    def test_schedule_continues_all_lineages_from_7m_to_20m(self) -> None:
        transitions = self.schedule["transitions"]
        self.assertEqual(len(transitions), 13)
        self.assertEqual(
            [row["target_nominal_millions"] for row in transitions],
            [float(value) for value in range(8, 21)],
        )
        self.assertEqual(
            [row["target_generation"] for row in transitions],
            list(range(SOURCE_GENERATION + 1, FINAL_GENERATION + 1)),
        )
        self.assertEqual(
            [row["pfsp_refresh_after"] for row in transitions],
            [True] * 12 + [False],
        )
        for transition in transitions:
            self.assertEqual(
                {row["policy_seed"] for row in transition["lineages"]},
                set(ACTIVE_SEEDS),
            )

    def test_budget_is_exactly_thirteen_million_per_lineage(self) -> None:
        budget = self.schedule["budget"]
        self.assertEqual(
            budget["exact_additional_agent_steps_from_current_checkpoints"],
            6 * 13_000_000,
        )
        self.assertEqual(budget["pfsp_refreshes"], 13)
        self.assertEqual(
            budget["pfsp_refresh_games"],
            13 * 15 * PFSP_PAIR_GAMES,
        )

    def test_source_population_is_the_frozen_g8_population(self) -> None:
        self.assertEqual(self.population["generation"], SOURCE_GENERATION)
        active = [
            row for row in self.population["entries"]
            if row["role"] == "active_latest"
        ]
        self.assertEqual(len(active), 6)
        self.assertEqual(
            {row["policy_seed"] for row in active}, set(ACTIVE_SEEDS)
        )
        self.assertTrue(all(row["training_steps"] >= 7_000_000 for row in active))

    def test_runtime_enables_compiled_central_inference(self) -> None:
        runtime = self.contract["runtime_configuration"]
        self.assertEqual(runtime["rollout_workers"], 18)
        self.assertEqual(runtime["worker_torch_threads"], 1)
        self.assertEqual(runtime["central_inference_batch_wait_ms"], 3.0)
        self.assertTrue(runtime["compile_central_inference"])

    def test_runner_passes_compile_flag_to_each_training_job(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch(
                    "scripts.run_ppo_league_scale_5m._training_command",
                    return_value=["python", "train"],
                ) as command,
                patch("scripts.run_ppo_league_scale_5m._run_command"),
                patch(
                    "scripts.run_ppo_league_scale_5m."
                    "_validate_training_report",
                    return_value={"completed_agent_steps": 8_000_000},
                ),
            ):
                runner = Scale20MRunner(
                    report_root=root / "reports",
                    checkpoint_root=root / "checkpoints",
                    lineage_order=ACTIVE_SEEDS,
                    max_target_generation=SOURCE_GENERATION + 1,
                )
                runner._train_lineage(
                    source_generation=SOURCE_GENERATION,
                    target_generation=SOURCE_GENERATION + 1,
                    seed=ACTIVE_SEEDS[0],
                    parent_checkpoint=root / "parent.pt",
                    target_agent_steps=8_000_000,
                )
            self.assertTrue(
                command.call_args.kwargs["compile_central_inference"]
            )


if __name__ == "__main__":
    unittest.main()
