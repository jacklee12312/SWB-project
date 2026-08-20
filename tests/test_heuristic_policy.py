from __future__ import annotations

import unittest

from swb.db.repository import CardDefinition
from swb.engine.commands import Attack, EndTurn, Evolve, PlayCard, UseExtraPP
from swb.engine.environment import ShadowverseEnv
from swb.engine.state import HandCard, Phase, Unit
from swb.rl.heuristic_policy import select_heuristic_action


def card(
    card_id: int,
    *,
    cost: int = 1,
    attack: int = 1,
    life: int = 1,
    keywords: frozenset[str] = frozenset(),
) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        card_set_id=10000,
        class_id=1,
        class_name="精灵",
        name=f"heuristic-{card_id}",
        cost=cost,
        card_type="随从",
        attack=attack,
        life=life,
        keywords=keywords,
        support_level="basic",
        is_collectible=True,
    )


def deck(offset: int = 0) -> list[CardDefinition]:
    return [card(offset + index + 1) for index in range(40)]


class HeuristicPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = ShadowverseEnv(
            deck(),
            deck(100),
            class_a=1,
            class_b=1,
            seed=17,
            starting_player=0,
            enable_mulligan=False,
            validate_invariants=True,
        )
        self.env.reset(seed=17)
        self._prepare_main_phase(0)

    def _prepare_main_phase(self, player_index: int) -> None:
        game = self.env._core
        game.state.phase = Phase.MAIN
        game.state.pending_choice = None
        game.state.active_player = player_index
        for player in game.players:
            player.hand = []
            player.hand_entity_ids = []
            player.board = []
            player.mana = 0
            player.max_mana = 0
            player.evolved_this_turn = False
            player.super_evolved_this_turn = False
        self.env.invalidate_cache(reason="heuristic test fixture")

    def _unit(
        self,
        player_index: int,
        definition: CardDefinition,
        *,
        can_attack: bool,
    ) -> Unit:
        unit = Unit.summon(
            definition,
            entity_id=self.env._core.state.allocate_entity_id(),
        )
        unit.can_attack = can_attack
        unit.summoned_this_turn = not can_attack
        self.env._core.players[player_index].board.append(unit)
        self.env.invalidate_cache(reason="heuristic test unit")
        return unit

    def _hand_card(self, player_index: int, definition: CardDefinition) -> None:
        player = self.env._core.players[player_index]
        hand_card = HandCard(
            definition=definition,
            entity_id=self.env._core.state.allocate_entity_id(),
        )
        player.hand.append(hand_card)
        player.hand_entity_ids.append(hand_card.entity_id)
        self.env.invalidate_cache(reason="heuristic test hand")

    def _selected_command(self):
        mask = self.env.action_mask()
        before = self.env._core.deterministic_fingerprint()
        first = select_heuristic_action(self.env, mask)
        second = select_heuristic_action(self.env, mask)
        self.assertTrue(mask[first])
        self.assertEqual(first, second)
        self.assertEqual(before, self.env._core.deterministic_fingerprint())
        return self.env._decode_action(first)

    def test_attacks_leader_when_damage_is_lethal(self):
        self._unit(0, card(1001, attack=5, life=5), can_attack=True)
        self.env._core.players[1].health = 5
        self.env.invalidate_cache(reason="heuristic lethal fixture")

        command = self._selected_command()

        self.assertIsInstance(command, Attack)
        self.assertIsNone(command.target_id)

    def test_prefers_a_favorable_trade_over_nonlethal_face_damage(self):
        self._unit(0, card(1002, attack=2, life=3), can_attack=True)
        target = self._unit(
            1,
            card(1003, cost=5, attack=5, life=2),
            can_attack=False,
        )

        command = self._selected_command()

        self.assertIsInstance(command, Attack)
        self.assertEqual(command.target_id, target.entity_id)

    def test_evolves_an_attack_ready_unit_to_create_lethal(self):
        unit = self._unit(0, card(1004, attack=1, life=2), can_attack=True)
        player = self.env._core.players[0]
        player.turns_started = 5
        player.evolution_points = 1
        self.env._core.players[1].health = 3
        self.env.invalidate_cache(reason="heuristic evolve lethal fixture")

        command = self._selected_command()

        self.assertEqual(command, Evolve(0, unit.entity_id))

    def test_banks_extra_pp_on_early_turn_without_immediate_danger(self):
        self._prepare_main_phase(1)
        player = self.env._core.players[1]
        player.max_mana = 1
        player.mana = 1
        player.extra_pp_available = True
        self._hand_card(1, card(1005, cost=2, attack=2, life=2))

        mask = self.env.action_mask()
        self.assertTrue(mask[self.env.USE_EXTRA_PP])
        command = self._selected_command()

        self.assertEqual(command, EndTurn(1))

    def test_uses_extra_pp_later_when_it_unlocks_a_play(self):
        self._prepare_main_phase(1)
        player = self.env._core.players[1]
        player.max_mana = 4
        player.mana = 4
        player.extra_pp_available = True
        self._hand_card(1, card(1006, cost=5, attack=6, life=6))

        command = self._selected_command()

        self.assertEqual(command, UseExtraPP(1))

    def test_plays_an_affordable_card_instead_of_ending_turn(self):
        player = self.env._core.players[0]
        player.max_mana = 1
        player.mana = 1
        self._hand_card(0, card(1007, cost=1, attack=1, life=2))

        command = self._selected_command()

        self.assertEqual(command, PlayCard(0, 0))


class HeuristicMulliganTests(unittest.TestCase):
    def test_replaces_only_opening_cards_above_three_cost(self):
        costs = (1, 2, 4, 5, 3)
        opening_deck = [
            card(2000 + index, cost=costs[index % len(costs)])
            for index in range(40)
        ]
        env = ShadowverseEnv(
            opening_deck,
            deck(3000),
            class_a=1,
            class_b=1,
            seed=23,
            match_setup="official",
        )
        _, info = env.reset(seed=23)
        hand = env._core.players[env.decision_player].hand
        expected_mask = sum(
            1 << index
            for index, hand_card in enumerate(hand[: env.STARTING_HAND])
            if hand_card.definition.cost > 3
        )

        action = select_heuristic_action(env, info["action_mask"])

        self.assertEqual(action, env.CHOICE_OFFSET + expected_mask)
        self.assertTrue(info["action_mask"][action])


if __name__ == "__main__":
    unittest.main()
