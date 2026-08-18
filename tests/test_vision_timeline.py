from __future__ import annotations

import unittest

from swb.db.repository import CardDefinition
from swb.engine.resolution import GameEngine
from swb.engine.state import Unit
from swb.integration.vision_timeline import validate_action_candidate


def card(card_id: int, *, cost: int = 2) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        card_set_id=10000,
        class_id=1,
        class_name="精灵",
        name=f"vision-{card_id}",
        cost=cost,
        card_type="随从",
        attack=2,
        life=2,
        keywords=frozenset(),
        support_level="basic",
        is_collectible=True,
    )


def action_candidate(card_id: int) -> dict[str, object]:
    return {
        "candidate_id": "candidate-test",
        "kind": "play_card",
        "engine_command_kind": "play_card",
        "actor": "player",
        "card_hypotheses": [
            {
                "canonical_card_id": str(card_id),
                "best_rank": 1,
                "best_score": 0.8,
            }
        ],
    }


class VisionTimelineValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        deck = [card(10000000 + index) for index in range(40)]
        self.engine = GameEngine(
            deck,
            deck,
            class_a=1,
            class_b=1,
            seed=9,
        )
        self.engine.reset(seed=9)
        self.engine.players[0].mana = 10
        self.engine.players[0].max_mana = 10
        self.side_map = {"player": 0, "opponent": 1}

    def _transition(self, *, pp_delta: int = -2) -> dict[str, object]:
        hand_count = len(self.engine.players[0].hand)
        return {
            "timestamp_seconds": 10.0,
            "state_deltas": {
                "player.pp.current": {
                    "old_value": 10,
                    "value": 10 + pp_delta,
                    "delta": pp_delta,
                },
                "player.hand_count": {
                    "old_value": hand_count,
                    "value": hand_count - 1,
                    "delta": -1,
                },
            },
        }

    def test_unique_legal_play_and_visible_deltas_are_accepted_read_only(self) -> None:
        played_card_id = self.engine.players[0].hand[0].card_id
        before = self.engine.snapshot()

        result = validate_action_candidate(
            self.engine,
            self._transition(),
            action_candidate(played_card_id),
            side_to_player_index=self.side_map,
        )

        self.assertTrue(result["accepted"])
        self.assertTrue(result["training_eligible"])
        self.assertEqual(result["status"], "unique_consistent_legal_match")
        self.assertEqual(result["matches"][0]["command"]["hand_index"], 0)
        after = self.engine.snapshot()
        self.assertEqual(after.compatibility, before.compatibility)
        self.assertEqual(after.payload, before.payload)

    def test_legal_identity_is_rejected_when_checkpoint_delta_disagrees(self) -> None:
        played_card_id = self.engine.players[0].hand[0].card_id

        result = validate_action_candidate(
            self.engine,
            self._transition(pp_delta=-3),
            action_candidate(played_card_id),
            side_to_player_index=self.side_map,
        )

        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"], "legal_match_checkpoint_mismatch")
        self.assertIn("visible_state_delta_mismatch", result["blockers"])
        comparison = next(
            item
            for item in result["matches"][0]["visible_delta_comparisons"]
            if item["field"] == "player.pp.current"
        )
        self.assertFalse(comparison["matches"])

    def test_duplicate_legal_copies_remain_ambiguous(self) -> None:
        duplicate = self.engine.players[0].hand[0].definition
        self.engine.players[0].hand[1].definition = duplicate

        result = validate_action_candidate(
            self.engine,
            self._transition(),
            action_candidate(duplicate.card_id),
            side_to_player_index=self.side_map,
        )

        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"], "ambiguous_legal_match")
        self.assertEqual(result["matched_command_count"], 2)
        self.assertIn(
            "multiple_legal_commands_match_identity",
            result["blockers"],
        )

    def test_wrong_actor_side_cannot_match_the_active_player(self) -> None:
        candidate = action_candidate(self.engine.players[0].hand[0].card_id)
        candidate["actor"] = "opponent"

        result = validate_action_candidate(
            self.engine,
            self._transition(),
            candidate,
            side_to_player_index=self.side_map,
        )

        self.assertFalse(result["accepted"])
        self.assertEqual(result["status"], "no_legal_match")
        self.assertIn(
            "candidate_actor_is_not_active_player",
            result["blockers"],
        )

    def test_evolution_matches_board_identity_and_ep_delta(self) -> None:
        definition = card(10999999)
        self.engine.players[0].board = [Unit.summon(definition)]
        self.engine.players[0].turns_started = 10
        candidate = {
            "candidate_id": "candidate-evolve",
            "kind": "evolve",
            "engine_command_kind": "evolve",
            "actor": "player",
            "card_hypothesis": {
                "canonical_card_id": str(definition.card_id),
            },
        }
        transition = {
            "state_deltas": {
                "player.evolution_points": {
                    "old_value": 2,
                    "value": 1,
                    "delta": -1,
                }
            }
        }

        result = validate_action_candidate(
            self.engine,
            transition,
            candidate,
            side_to_player_index=self.side_map,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(result["matches"][0]["command"]["card_id"], 10999999)
        self.assertFalse(self.engine.players[0].board[0].evolved)


if __name__ == "__main__":
    unittest.main()
