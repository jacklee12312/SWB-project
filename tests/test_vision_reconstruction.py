from __future__ import annotations

import unittest
from pathlib import Path

from swb.db.repository import CardDefinition, CardRepository
from swb.engine.card_rules import RuleBook
from swb.integration.vision_reconstruction import (
    VisionMatchEvidence,
    validate_reconstructed_candidate,
)


def card(card_id: int, *, cost: int = 2) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        card_set_id=10000,
        class_id=1,
        class_name="精灵",
        name=f"vision-reconstruction-{card_id}",
        cost=cost,
        card_type="随从",
        attack=2,
        life=2,
        keywords=frozenset(),
        support_level="basic",
        is_collectible=True,
    )


class InMemoryCardRepository(CardRepository):
    def __init__(self, definitions: list[CardDefinition]) -> None:
        self.definitions = {definition.card_id: definition for definition in definitions}

    def get(self, card_id: int) -> CardDefinition:
        try:
            return self.definitions[card_id]
        except KeyError as error:
            raise KeyError(card_id) from error


class VisionReconstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.deck = [card(12000000 + index) for index in range(40)]
        self.repository = InMemoryCardRepository(self.deck)
        self.evidence = VisionMatchEvidence(
            evidence_id="synthetic-evidence",
            source_path=Path("evidence.json"),
            source_video=Path("recording.mp4"),
            first_player_side="player",
            side_to_player_index={"player": 0, "opponent": 1},
            class_ids={"player": 1, "opponent": 1},
            deck_definitions={
                "player": tuple(self.deck),
                "opponent": tuple(self.deck),
            },
            deck_hashes={"player": "synthetic", "opponent": "synthetic"},
            deck_image_paths={
                "player": Path("player.png"),
                "opponent": Path("opponent.png"),
            },
            deck_image_hashes={"player": "a", "opponent": "b"},
        )
        self.previous = {
            "timestamp_seconds": 9.0,
            "confirmed_state": {
                "player.pp.current": 3,
                "player.pp.maximum": 5,
                "player.hand_count": 5,
                "player.deck_count": 31,
                "player.graveyard_count": 4,
                "player.evolution_points": 1,
                "player.super_evolution_points": 2,
                "opponent.pp.current": 0,
                "opponent.pp.maximum": 4,
                "opponent.hand_count": 5,
                "opponent.deck_count": 32,
                "opponent.graveyard_count": 3,
                "opponent.evolution_points": 0,
                "opponent.super_evolution_points": 2,
            },
            "zone_snapshot": {"cards": []},
        }

    def _transition(self, card_id: int, *, pp_delta: int = -2) -> dict[str, object]:
        return {
            "timestamp_seconds": 10.0,
            "state_deltas": {
                "player.pp.current": {
                    "old_value": 3,
                    "value": 3 + pp_delta,
                    "delta": pp_delta,
                }
            },
            "action_candidates": [
                {
                    "candidate_id": "candidate-1",
                    "kind": "play_card",
                    "engine_command_kind": "play_card",
                    "actor": "player",
                    "card_hypotheses": [
                        {
                            "canonical_card_id": str(card_id),
                            "name_zh_cn": f"vision-reconstruction-{card_id}",
                        },
                        {
                            "canonical_card_id": "99999999",
                            "name_zh_cn": "off-deck",
                        },
                    ],
                }
            ],
        }

    def test_unique_deck_identity_and_visible_pp_delta_pass_engine(self) -> None:
        played = self.deck[0]
        transition = self._transition(played.card_id)

        result = validate_reconstructed_candidate(
            self.evidence,
            self.previous,
            transition,
            transition["action_candidates"][0],
            repository=self.repository,
            rulebook=RuleBook(),
        )

        self.assertTrue(result["local_engine_validation_passed"])
        self.assertEqual(
            result["accepted_identity"]["card_id"],
            played.card_id,
        )
        self.assertEqual(
            result["accepted_identity"]["command"]["command_kind"],
            "play_card",
        )
        self.assertFalse(result["training_eligible"])
        self.assertIn(
            "hidden_hand_order_reconstructed",
            result["training_blockers"],
        )
        self.assertEqual(
            result["identity_branches"][1]["status"],
            "identity_not_in_actor_deck",
        )

    def test_visible_delta_mismatch_is_not_accepted(self) -> None:
        played = self.deck[0]
        transition = self._transition(played.card_id, pp_delta=-3)

        result = validate_reconstructed_candidate(
            self.evidence,
            self.previous,
            transition,
            transition["action_candidates"][0],
            repository=self.repository,
            rulebook=RuleBook(),
        )

        self.assertFalse(result["local_engine_validation_passed"])
        self.assertEqual(result["status"], "no_deck_consistent_engine_match")
        self.assertEqual(
            result["identity_branches"][0]["status"],
            "legal_match_checkpoint_mismatch",
        )

    def test_impossible_visible_pp_checkpoint_is_rejected(self) -> None:
        played = self.deck[0]
        transition = self._transition(played.card_id)
        self.previous["confirmed_state"]["player.pp.current"] = 7
        self.previous["confirmed_state"]["player.pp.maximum"] = 5

        result = validate_reconstructed_candidate(
            self.evidence,
            self.previous,
            transition,
            transition["action_candidates"][0],
            repository=self.repository,
            rulebook=RuleBook(),
        )

        self.assertFalse(result["local_engine_validation_passed"])
        self.assertEqual(
            result["identity_branches"][0]["status"],
            "checkpoint_reconstruction_failed",
        )
        self.assertIn(
            "exceeds maximum PP",
            result["identity_branches"][0]["error"],
        )


if __name__ == "__main__":
    unittest.main()
