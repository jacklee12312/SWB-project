from __future__ import annotations

import hashlib
import pickle
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import torch

from swb.db.repository import CardRepository
from swb.rl.checkpoint import load_checkpoint, save_checkpoint_atomic
from swb.rl.evaluation import EvaluationConfig, evaluate
from swb.rl.fixed_decks import (
    OFFICIAL_QR_EVOLVE_HAVEN,
    get_fixed_training_deck,
)
from swb.rl.heuristic_policy import HEURISTIC_POLICY_VERSION
from swb.rl.ppo import PPOConfig, PPOTrainer
from swb.rl.policy import ENTITY_ACTION_POLICY_ARCHITECTURE
from swb.rl.runtime import WorkerAssetsSnapshot


DATABASE = Path("data/cards.sqlite3")


@unittest.skipUnless(DATABASE.exists(), "real card database is unavailable")
class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = WorkerAssetsSnapshot.build(CardRepository(DATABASE))

    def make_trainer(self) -> PPOTrainer:
        return PPOTrainer(
            self.snapshot,
            master_seed=1234,
            config=PPOConfig(
                rollout_steps=8,
                sequence_length=4,
                hidden_size=32,
                max_agent_steps_per_episode=8,
            ),
        )

    def test_fixed_seed_mirrored_evaluation_is_reproducible(self) -> None:
        trainer = self.make_trainer()
        config = EvaluationConfig(
            master_seed=55,
            seed_count=1,
            max_agent_steps=12,
            opponent_kind="random_legal",
            class_ids=(1,),
        )
        first = evaluate(trainer, self.snapshot, config)
        second = evaluate(trainer, self.snapshot, config)
        self.assertEqual(first, second)
        self.assertIn("terminated_rate", first["metrics"])
        self.assertIn("truncated_rate", first["metrics"])
        self.assertIn("card_coverage_rate", first["coverage"])
        self.assertIn("class_coverage_rate", first["coverage"])
        self.assertIn("mechanism_coverage_rate", first["coverage"])
        self.assertEqual(first["configuration"]["mirrored_games"], 2)
        self.assertEqual(first["schema_version"], 2)
        self.assertEqual(first["configuration"]["class_ids"], [1])
        self.assertEqual(set(first["metrics"]["per_class"]), {"1"})
        self.assertEqual(len(first["decks"]), 2)
        self.assertTrue(first["evaluation_suite_sha256"])
        self.assertIn("training_pool_sha256", first["versions"])
        self.assertEqual(set(first["metrics"]["side_win_rates"]), {"0", "1"})
        self.assertEqual(first["metrics"]["illegal_action_rate"], 0.0)
        self.assertEqual(first["metrics"]["action_mask_mismatches"], 0)
        self.assertTrue(first["coverage"]["card_ids"])
        self.assertTrue(first["coverage"]["classes"])
        self.assertTrue(first["coverage"]["mechanisms"])

    def test_heuristic_anchor_is_available_and_versioned(self) -> None:
        report = evaluate(
            self.make_trainer(),
            self.snapshot,
            EvaluationConfig(
                master_seed=57,
                seed_count=1,
                max_agent_steps=8,
                opponent_kind="heuristic_v1",
                class_ids=(1,),
            ),
        )

        self.assertEqual(
            report["configuration"]["heuristic_policy_version"],
            HEURISTIC_POLICY_VERSION,
        )
        self.assertEqual(report["metrics"]["illegal_actions"], 0)
        self.assertEqual(report["metrics"]["action_mask_mismatches"], 0)

    def test_mcts_current_searches_same_checkpoint_without_illegal_actions(self) -> None:
        report = evaluate(
            self.make_trainer(),
            self.snapshot,
            EvaluationConfig(
                master_seed=58,
                seed_count=1,
                max_agent_steps=4,
                opponent_kind="mcts_current",
                class_ids=(1,),
                opponent_search_determinizations=1,
                opponent_search_simulations=2,
                opponent_search_max_depth=1,
                opponent_search_leaf_batch_size=1,
                opponent_search_reuse_determinized_environment=True,
            ),
        )

        search = report["metrics"]["opponent_search"]
        self.assertGreater(search["eligible_decisions"], 0)
        self.assertEqual(
            search["eligible_decisions"],
            search["completed_decisions"] + search["fallback_decisions"],
        )
        self.assertEqual(report["metrics"]["illegal_actions"], 0)
        self.assertEqual(report["metrics"]["action_mask_mismatches"], 0)
        self.assertEqual(
            report["configuration"]["opponent_search"]["simulations_per_determinization"],
            2,
        )

    def test_mcts_process_workers_are_used_and_closed_after_each_game(self) -> None:
        report = evaluate(
            self.make_trainer(),
            self.snapshot,
            EvaluationConfig(
                master_seed=60,
                seed_count=1,
                max_agent_steps=4,
                opponent_kind="mcts_current",
                class_ids=(1,),
                opponent_search_determinizations=1,
                opponent_search_simulations=2,
                opponent_search_max_depth=1,
                opponent_search_leaf_batch_size=1,
                opponent_search_process_workers=1,
            ),
        )

        search = report["metrics"]["opponent_search"]
        self.assertGreater(search["completed_decisions"], 0)
        self.assertGreater(search["evaluator_batches"], 0)
        self.assertGreater(search["ipc_round_trips"], 0)
        self.assertEqual(
            report["configuration"]["opponent_search"]["process_workers"],
            1,
        )
        self.assertEqual(report["metrics"]["illegal_actions"], 0)

    def test_mcts_process_workers_reject_nested_tree_threads(self) -> None:
        with self.assertRaisesRegex(ValueError, "tree_workers must be 1"):
            EvaluationConfig(
                opponent_search_tree_workers=2,
                opponent_search_process_workers=2,
            )

    def test_full_matchup_matrix_reports_every_ordered_cell(self) -> None:
        trainer = self.make_trainer()
        report = evaluate(
            trainer,
            self.snapshot,
            EvaluationConfig(
                master_seed=56,
                seed_count=1,
                max_agent_steps=8,
                opponent_kind="fixed",
                class_ids=(1, 2),
                full_matchup_matrix=True,
            ),
        )
        self.assertTrue(report["configuration"]["full_matchup_matrix"])
        self.assertEqual(report["configuration"]["matchup_count"], 4)
        self.assertEqual(report["configuration"]["mirrored_games"], 8)
        self.assertNotIn("matchup_shard_count", report["configuration"])
        self.assertEqual(
            set(report["metrics"]["per_matchup"]),
            {"1_vs_1", "1_vs_2", "2_vs_1", "2_vs_2"},
        )
        self.assertEqual(
            {
                (
                    game["learner_class_id"],
                    game["opponent_class_id"],
                    game["learner_player"],
                )
                for game in report["games"]
            },
            {
                (learner, opponent, side)
                for learner in (1, 2)
                for opponent in (1, 2)
                for side in (0, 1)
            },
        )

    def test_matchup_shards_partition_full_matrix_reproducibly(self) -> None:
        trainer = self.make_trainer()
        common = {
            "master_seed": 59,
            "seed_count": 1,
            "max_agent_steps": 8,
            "opponent_kind": "fixed",
            "class_ids": (1, 2),
            "full_matchup_matrix": True,
            "matchup_shard_count": 2,
        }
        first = evaluate(
            trainer,
            self.snapshot,
            EvaluationConfig(**common, matchup_shard_index=0),
        )
        second = evaluate(
            trainer,
            self.snapshot,
            EvaluationConfig(**common, matchup_shard_index=1),
        )

        first_cells = set(first["metrics"]["per_matchup"])
        second_cells = set(second["metrics"]["per_matchup"])
        self.assertFalse(first_cells & second_cells)
        self.assertEqual(
            first_cells | second_cells,
            {"1_vs_1", "1_vs_2", "2_vs_1", "2_vs_2"},
        )
        for index, report in enumerate((first, second)):
            self.assertEqual(report["metrics"]["games"], 4)
            self.assertEqual(report["configuration"]["matchup_count"], 2)
            self.assertEqual(report["configuration"]["matchup_count_total"], 4)
            self.assertEqual(report["configuration"]["matchup_shard_index"], index)
            self.assertEqual(report["configuration"]["matchup_shard_count"], 2)

    def test_matchup_shard_contract_rejects_empty_or_invalid_shards(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive integer"):
            EvaluationConfig(class_ids=(1,), matchup_shard_count=0)
        with self.assertRaisesRegex(ValueError, "must be in"):
            EvaluationConfig(
                class_ids=(1, 2),
                matchup_shard_count=2,
                matchup_shard_index=2,
            )
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            EvaluationConfig(class_ids=(1,), matchup_shard_count=2)

    def test_evaluation_does_not_change_training_or_rng_state(self) -> None:
        trainer = self.make_trainer()
        model_before = {
            key: value.detach().clone()
            for key, value in trainer.model.state_dict().items()
        }
        optimizer_before = pickle.dumps(trainer.optimizer.state_dict())
        generator_before = trainer.torch_generator.get_state().clone()
        environment_before = trainer.env._core.deterministic_fingerprint()
        progress_before = (
            trainer.agent_steps,
            trainer.completed_episodes,
            trainer.next_episode_id,
            trainer.current_episode_id,
        )
        evaluate(
            trainer,
            self.snapshot,
            EvaluationConfig(
                seed_count=1,
                max_agent_steps=8,
                opponent_kind="fixed",
                class_ids=(1,),
            ),
        )
        for key, value in model_before.items():
            torch.testing.assert_close(value, trainer.model.state_dict()[key])
        self.assertEqual(optimizer_before, pickle.dumps(trainer.optimizer.state_dict()))
        torch.testing.assert_close(generator_before, trainer.torch_generator.get_state())
        self.assertEqual(environment_before, trainer.env._core.deterministic_fingerprint())
        self.assertEqual(
            progress_before,
            (
                trainer.agent_steps,
                trainer.completed_episodes,
                trainer.next_episode_id,
                trainer.current_episode_id,
            ),
        )

    def test_fixed_training_deck_is_mirrored_exactly_and_reported(self) -> None:
        trainer = self.make_trainer()
        recipe = get_fixed_training_deck(OFFICIAL_QR_EVOLVE_HAVEN)
        report = evaluate(
            trainer,
            self.snapshot,
            EvaluationConfig(
                master_seed=9876,
                seed_count=1,
                max_agent_steps=12,
                opponent_kind="random_legal",
                class_ids=(recipe.class_id,),
                training_deck=recipe.name,
            ),
        )
        self.assertEqual(
            report["configuration"]["training_deck"],
            recipe.manifest(),
        )
        self.assertEqual(report["configuration"]["class_ids"], [recipe.class_id])
        self.assertEqual(len(report["games"]), 2)
        self.assertEqual(len(report["decks"]), 2)
        for manifest in report["decks"]:
            self.assertEqual(
                Counter(manifest["card_ids"]),
                Counter(recipe.card_ids),
            )
            self.assertEqual(manifest["class_id"], recipe.class_id)
        self.assertEqual(
            report["decks"][0]["composition_sha256"],
            report["decks"][1]["composition_sha256"],
        )
        self.assertEqual(report["metrics"]["illegal_actions"], 0)
        self.assertEqual(report["metrics"]["action_mask_mismatches"], 0)

    def test_fixed_training_deck_rejects_wrong_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires class_ids"):
            EvaluationConfig(
                class_ids=(1,),
                training_deck=OFFICIAL_QR_EVOLVE_HAVEN,
            )

    def test_historical_opponent_checkpoint_is_hashed_into_suite(self) -> None:
        trainer = self.make_trainer()
        opponent = self.make_trainer()
        recipe = get_fixed_training_deck(OFFICIAL_QR_EVOLVE_HAVEN)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "opponent.pt"
            save_checkpoint_atomic(checkpoint, opponent)
            with mock.patch(
                "swb.rl.evaluation.load_checkpoint",
                wraps=load_checkpoint,
            ) as checkpoint_loader:
                report = evaluate(
                    trainer,
                    self.snapshot,
                    EvaluationConfig(
                        seed_count=1,
                        max_agent_steps=8,
                        opponent_kind="historical",
                        opponent_checkpoint=str(checkpoint),
                        class_ids=(recipe.class_id,),
                        training_deck=recipe.name,
                    ),
                )
            self.assertEqual(checkpoint_loader.call_count, 1)
            expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.assertEqual(
            report["configuration"]["opponent_checkpoint_sha256"],
            expected,
        )

    def test_historical_opponent_uses_its_own_observation_version(self) -> None:
        common = {
            "rollout_steps": 8,
            "sequence_length": 4,
            "hidden_size": 32,
            "card_embedding_dim": 16,
            "policy_architecture": ENTITY_ACTION_POLICY_ARCHITECTURE,
            "model_dim": 32,
            "transformer_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 64,
            "max_agent_steps_per_episode": 8,
        }
        learner = PPOTrainer(
            self.snapshot,
            master_seed=1234,
            config=PPOConfig(**common, observation_version="v4.1"),
        )
        opponent = PPOTrainer(
            self.snapshot,
            master_seed=5678,
            config=PPOConfig(**common, observation_version="v3"),
        )
        recipe = get_fixed_training_deck(OFFICIAL_QR_EVOLVE_HAVEN)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "v3-opponent.pt"
            save_checkpoint_atomic(checkpoint, opponent)
            report = evaluate(
                learner,
                self.snapshot,
                EvaluationConfig(
                    seed_count=1,
                    max_agent_steps=8,
                    opponent_kind="historical",
                    opponent_checkpoint=str(checkpoint),
                    class_ids=(recipe.class_id,),
                    training_deck=recipe.name,
                ),
            )
        self.assertEqual(report["metrics"]["games"], 2)
        self.assertEqual(report["metrics"]["illegal_actions"], 0)
        self.assertEqual(report["metrics"]["action_mask_mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
