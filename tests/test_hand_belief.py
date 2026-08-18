from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from swb.engine.environment import ShadowverseEnv
from swb.rl.ppo import ObservationFlattener
from swb.search.determinization import determinize_known_decks
from swb.search.hand_belief import (
    HandBeliefNetwork,
    HandBeliefPredictor,
    extract_training_hand_belief_example,
    uniform_presence_probabilities,
)
from tests.test_known_deck_mcts import card


def environment() -> ShadowverseEnv:
    deck_a = [card(1000 + index) for index in range(40)]
    deck_b = [card(2000 + index) for index in range(40)]
    env = ShadowverseEnv(
        deck_a,
        deck_b,
        class_a=1,
        class_b=1,
        seed=17,
        starting_player=0,
        enable_mulligan=False,
        observation_version="v4.1",
        card_vocabulary=tuple(
            [definition.card_id for definition in deck_a]
            + [definition.card_id for definition in deck_b]
        ),
        validate_invariants=True,
    )
    observation, _ = env.reset(seed=17)
    env._test_flattener = ObservationFlattener.from_observation(observation)
    return env


class HandBeliefFeatureTests(unittest.TestCase):
    def test_public_features_ignore_true_hidden_partition_but_labels_change(self) -> None:
        first = environment()
        second = first.clone()
        first_opponent = first._core.players[1]
        second_opponent = second._core.players[1]
        original_hand_id = first_opponent.hand[0].definition.card_id
        original_deck_id = first_opponent.deck[0].card_id
        hand_card = second_opponent.hand[0]
        deck_card = second_opponent.deck[0]
        second_opponent.hand[0] = second._core._make_hand_card(
            deck_card,
            hand_card.entity_id,
        )
        second_opponent.deck[0] = hand_card.definition
        second.invalidate_cache(reason="test hidden partition mutation")
        flattener = first._test_flattener

        first_example = extract_training_hand_belief_example(
            first,
            perspective=0,
            flattener=flattener,
        )
        second_example = extract_training_hand_belief_example(
            second,
            perspective=0,
            flattener=flattener,
        )

        np.testing.assert_array_equal(
            first_example.features.observation,
            second_example.features.observation,
        )
        np.testing.assert_array_equal(
            first_example.features.card_indices,
            second_example.features.card_indices,
        )
        np.testing.assert_array_equal(
            first_example.features.available_counts,
            second_example.features.available_counts,
        )
        self.assertNotEqual(original_hand_id, original_deck_id)
        self.assertFalse(
            np.array_equal(
                first_example.hand_presence,
                second_example.hand_presence,
            )
        )

    def test_uniform_presence_uses_hypergeometric_probability(self) -> None:
        counts = np.asarray([0, 3, 1], dtype=np.uint8)

        probabilities = uniform_presence_probabilities(counts, hand_size=2)

        np.testing.assert_allclose(probabilities, [0.0, 1.0, 0.5])

    def test_network_masks_unavailable_card_types(self) -> None:
        model = HandBeliefNetwork(
            observation_size=4,
            card_slot_count=2,
            vocabulary_size=5,
            hidden_size=8,
            card_embedding_dim=4,
        )

        logits = model(
            torch.zeros((1, 4)),
            torch.tensor([[1, 2]]),
            torch.tensor([[0, 2, 0, 1, 0]]),
            torch.tensor([3.0]),
        )

        self.assertEqual(tuple(logits.shape), (1, 5))
        self.assertEqual(logits[0, 0].item(), -20.0)
        self.assertEqual(logits[0, 2].item(), -20.0)
        self.assertGreater(logits[0, 1].item(), -20.0)

    def test_predictor_requires_admission_before_producing_weights(self) -> None:
        env = environment()
        flattener = env._test_flattener
        model = HandBeliefNetwork(
            observation_size=flattener.size,
            card_slot_count=flattener.card_slots,
            vocabulary_size=len(env.card_vocabulary) + 1,
            hidden_size=8,
            card_embedding_dim=4,
        )
        payload = {
            "schema_version": 1,
            "model_state": model.state_dict(),
            "dimensions": {
                "observation_size": flattener.size,
                "card_slot_count": flattener.card_slots,
                "vocabulary_size": len(env.card_vocabulary) + 1,
                "hidden_size": 8,
                "card_embedding_dim": 4,
            },
            "card_vocabulary": list(env.card_vocabulary),
            "validation": {"beats_uniform": False},
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "rejected.pt"
            torch.save(payload, checkpoint)

            with self.assertRaisesRegex(ValueError, "not admitted"):
                HandBeliefPredictor.load(
                    checkpoint,
                    flattener=flattener,
                    device="cpu",
                )

            payload["validation"]["beats_uniform"] = True
            torch.save(payload, checkpoint)
            predictor = HandBeliefPredictor.load(
                checkpoint,
                flattener=flattener,
                device="cpu",
            )
            weights = predictor.card_id_weights(env, perspective=0)
            self.assertEqual(set(weights), set(env.card_vocabulary))
            self.assertTrue(all(weight > 0 for weight in weights.values()))


class WeightedDeterminizationTests(unittest.TestCase):
    def test_card_weights_bias_the_sampled_hidden_hand(self) -> None:
        env = environment()
        target_card_id = env._core.players[1].deck[0].card_id

        sampled, audit = determinize_known_decks(
            env,
            perspective=0,
            seed=77,
            opponent_hand_weights={target_card_id: 1.0},
        )

        sampled_hand_ids = {
            hand_card.definition.card_id
            for hand_card in sampled._core.players[1].hand
        }
        self.assertIn(target_card_id, sampled_hand_ids)
        self.assertEqual(audit.opponent_hand_sampling, "weighted")


if __name__ == "__main__":
    unittest.main()
