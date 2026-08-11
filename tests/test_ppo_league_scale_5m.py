from __future__ import annotations

import json
import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.report_ppo_league_baseline import ROOT
from scripts.report_ppo_league_evolving import ACTIVE_SEEDS
from scripts.report_ppo_league_evolving import _validate_evaluation
from scripts.report_ppo_league_scale_5m import (
    ACTIVE_MASS,
    CONTRACT_OUTPUT,
    FINAL_GENERATION,
    PFSP_PAIR_GAMES,
    RECENT_MASS,
    ROOT_MASS,
    SCHEDULE_OUTPUT,
    SOURCE_LINEAGE_MANIFEST_DIRECTORY,
    SOURCE_POPULATION_OUTPUT,
    _artifacts,
    build_next_population,
    build_source_population,
)
from scripts.report_ppo_league_scale_5m_performance import (
    OUTPUT as PERFORMANCE_OUTPUT,
)
from scripts.run_ppo_league_generations import (
    _training_command,
    _validate_training_report,
)
from scripts.run_ppo_league_scale_5m import verify_frozen_artifacts
from swb.rl.opponents import load_external_opponent_manifest


class PPOLeagueScale5MTests(unittest.TestCase):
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
        cls.performance = json.loads(
            (ROOT / PERFORMANCE_OUTPUT).read_text(encoding="utf-8")
        )

    def test_frozen_artifacts_are_byte_stable(self) -> None:
        verify_frozen_artifacts()
        for path, expected in _artifacts().items():
            self.assertEqual((ROOT / path).read_bytes(), expected)

    def test_schedule_scales_all_six_lineages_to_seven_million(self) -> None:
        transitions = self.schedule["transitions"]
        self.assertEqual(
            [row["target_nominal_millions"] for row in transitions],
            [2.5, 3.5, 4.5, 5.5, 6.5, 7.0],
        )
        self.assertEqual(
            [row["pfsp_refresh_after"] for row in transitions],
            [True, True, True, True, True, False],
        )
        self.assertEqual(
            [row["payoff_master_seed"] for row in transitions],
            [
                20261005,
                20261006,
                20261007,
                20261008,
                20261009,
                None,
            ],
        )
        self.assertEqual(
            self.schedule["budget"]["nominal_additional_agent_steps"],
            33_000_000,
        )
        self.assertEqual(
            self.schedule["budget"]["pfsp_refresh_games"],
            5 * 15 * PFSP_PAIR_GAMES,
        )
        self.assertEqual(len(transitions[-1]["lineages"]), 6)
        self.assertEqual(transitions[-1]["target_generation"], FINAL_GENERATION)

    def test_source_manifests_use_seventy_twenty_ten_without_sub_1m(self) -> None:
        for seed in ACTIVE_SEEDS:
            path = (
                ROOT
                / SOURCE_LINEAGE_MANIFEST_DIRECTORY
                / f"seed_{seed}.json"
            )
            raw = json.loads(path.read_text(encoding="utf-8"))
            positive = [
                row for row in raw["entries"]
                if float(row["sampling_weight"]) > 0
            ]
            by_role = {
                role: [row for row in positive if row["role"] == role]
                for role in ("active_latest", "recent_archive", "root_archive")
            }
            self.assertEqual(
                {role: len(rows) for role, rows in by_role.items()},
                {
                    "active_latest": 6,
                    "recent_archive": 6,
                    "root_archive": 6,
                },
            )
            for role, expected in (
                ("active_latest", ACTIVE_MASS),
                ("recent_archive", RECENT_MASS),
                ("root_archive", ROOT_MASS),
            ):
                self.assertTrue(math.isclose(
                    sum(float(row["sampling_weight"]) for row in by_role[role]),
                    expected,
                    abs_tol=1e-12,
                ))
            self.assertGreaterEqual(
                min(int(row["training_steps"]) for row in positive),
                1_000_000,
            )
            loaded = load_external_opponent_manifest(
                path,
                external_weight=1.0,
                repository_root=ROOT,
            )
            self.assertEqual(len(loaded.trainable_entries), 18)
            self.assertEqual(len(loaded.reference_entries), 3)

    def test_next_population_rolls_only_latest_generation_into_recent(self) -> None:
        source = build_source_population()
        old_active = [
            row for row in source["entries"]
            if row["role"] == "active_latest"
        ]
        new_active = []
        for row in old_active:
            updated = dict(row)
            updated["opponent_id"] = f"{row['opponent_id']}_next"
            updated["checkpoint_sha256"] = (
                "a" + str(row["checkpoint_sha256"])[1:]
            )
            updated["generation"] = 3
            new_active.append(updated)
        population = build_next_population(
            source_population=source,
            active_entries=new_active,
            source_generation=2,
            target_generation=3,
        )
        recent_hashes = {
            row["checkpoint_sha256"]
            for row in population["entries"]
            if row["role"] == "recent_archive"
        }
        self.assertEqual(
            recent_hashes,
            {row["checkpoint_sha256"] for row in old_active},
        )
        self.assertEqual(population["summary"]["recent_archive_count"], 6)
        self.assertEqual(population["summary"]["root_archive_count"], 6)

    def test_scale_training_command_disables_monitor_and_saves_250k(self) -> None:
        command = _training_command(
            resume=ROOT / "parent.pt",
            checkpoint=ROOT / "child.pt",
            metrics=ROOT / "metrics.json",
            target_agent_steps=2_500_000,
            lineage_manifest=ROOT / "manifest.json",
            replace_opponent_pool=True,
            checkpoint_interval_agent_steps=250_000,
            monitor_system=False,
        )
        self.assertNotIn("--monitor-system", command)
        interval = command.index("--checkpoint-interval-agent-steps")
        self.assertEqual(command[interval + 1], "250000")
        self.assertIn("--resume-opponent-pool-overrides", command)

    def test_scale_contract_uses_measured_league_runtime(self) -> None:
        runtime = self.contract["runtime_configuration"]
        self.assertEqual(runtime["rollout_workers"], 18)
        self.assertEqual(runtime["worker_torch_threads"], 1)
        self.assertEqual(runtime["central_inference_batch_wait_ms"], 3.0)
        self.assertEqual(runtime["opponent_model_cache_size"], 7)
        self.assertEqual(runtime["opponent_model_cache_max_mib"], 512)
        self.assertEqual(runtime, {
            key: value
            for key, value in self.performance["adopted_runtime"].items()
            if key != "system_resource_monitor_during_scale"
        })
        self.assertTrue(self.performance["passed"])

    def test_scale_training_records_truncation_without_stopping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            checkpoint = root / "checkpoint.pt"
            manifest.write_text("{}", encoding="utf-8")
            checkpoint.touch()
            manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
            payload = {
                "completed_agent_steps": 2_500_001,
                "checkpoint": str(checkpoint),
                "league_diagnostics": {
                    "completed_without_exception": True,
                    "truncated_episodes": 1,
                    "illegal_action_errors": 0,
                    "action_mask_mismatch_errors": 0,
                    "external_opponent_manifest": {
                        "file_sha256": manifest_sha256,
                    },
                },
                "final_metrics": {"policy_loss": 0.1},
            }
            with (
                patch(
                    "scripts.run_ppo_league_generations._read_json",
                    return_value=payload,
                ),
                patch(
                    "scripts.run_ppo_league_generations."
                    "_checkpoint_agent_steps",
                    return_value=2_500_001,
                ),
            ):
                with self.assertRaisesRegex(
                    ValueError, "truncated_episodes"
                ):
                    _validate_training_report(
                        root / "report.json",
                        target_agent_steps=2_500_000,
                        manifest_path=manifest,
                    )
                accepted = _validate_training_report(
                    root / "report.json",
                    target_agent_steps=2_500_000,
                    manifest_path=manifest,
                    require_zero_truncations=False,
                )
            self.assertIs(accepted, payload)

    def test_scale_evaluation_records_truncation_without_stopping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "evaluation.json"
            payload = {
                "configuration": {
                    "master_seed": 99,
                    "seed_count": 1,
                    "full_matchup_matrix": True,
                    "match_setup": "official",
                    "opponent_checkpoint_sha256": "opponent",
                },
                "metrics": {
                    "truncated": 1,
                    "terminated": 97,
                    "illegal_actions": 0,
                    "action_mask_mismatches": 0,
                    "win_rate": 0.5,
                    "confidence_interval_95": [0.4, 0.6],
                    "side_win_rates": {},
                    "average_turn": 10.0,
                    "average_agent_steps": 80.0,
                },
                "games": [{"score": 0.5} for _ in range(98)],
                "checkpoint": {"sha256": "learner"},
            }
            report.write_text(json.dumps(payload), encoding="utf-8")
            kwargs = {
                "learner_entry": {"checkpoint_sha256": "learner"},
                "opponent_entry": {"checkpoint_sha256": "opponent"},
                "master_seed": 99,
                "games": 98,
            }
            with patch(
                "scripts.report_ppo_league_evolving._source",
                return_value={"path": "evaluation.json"},
            ):
                with self.assertRaisesRegex(ValueError, "truncated"):
                    _validate_evaluation(report, **kwargs)
                accepted, _ = _validate_evaluation(
                    report,
                    **kwargs,
                    require_zero_truncations=False,
                )
            self.assertEqual(accepted["truncated"], 1)
            self.assertEqual(accepted["terminated"], 97)


if __name__ == "__main__":
    unittest.main()
