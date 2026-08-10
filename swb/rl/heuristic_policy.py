from __future__ import annotations

from typing import Sequence

import numpy as np

from swb.engine.commands import (
    ActivateAmulet,
    Attack,
    BeginFusion,
    Choose,
    ChoiceKind,
    EndTurn,
    Evolve,
    GameCommand,
    PlayCard,
    SuperEvolve,
    UseExtraPP,
)
from swb.engine.environment import ShadowverseEnv
from swb.engine.state import Amulet, HandCard, Phase, Unit


HEURISTIC_POLICY_VERSION = "heuristic-v1"
HEURISTIC_CURVE_KEEP_COST = 3


_KEYWORD_VALUES = {
    "守护": 5.0,
    "疾驰": 5.0,
    "突进": 3.0,
    "屏障": 4.0,
    "潜行": 2.0,
    "吸血": 2.0,
    "必杀": 3.0,
}


def _card_value(card) -> float:
    attack = 0 if card.attack is None else card.attack
    health = 0 if card.life is None else card.life
    keyword_value = sum(
        _KEYWORD_VALUES.get(keyword, 0.5) for keyword in card.keywords
    )
    type_value = {
        "随从": 4.0,
        "法术": 3.0,
        "护符": 2.5,
    }.get(card.card_type, 1.0)
    return (
        type_value
        + card.cost * 1.5
        + attack * 1.8
        + health
        + keyword_value
        + len(card.fanfare_effects) * 1.5
    )


def _unit_value(unit: Unit) -> float:
    keyword_value = sum(
        _KEYWORD_VALUES.get(keyword, 0.5)
        for keyword in unit.effective_keywords
    )
    return (
        unit.attack * 2.0
        + unit.health
        + keyword_value
        + unit.barrier_charges * 4.0
        + int(unit.evolved) * 2.0
        + int(unit.super_evolved) * 2.0
    )


def _entity_value(env: ShadowverseEnv, entity_id: int) -> float:
    for player in env._core.players:
        for entity in player.board:
            if entity.entity_id == entity_id:
                if isinstance(entity, Unit):
                    return _unit_value(entity)
                return _card_value(entity.definition)
        for card in player.hand:
            if card.entity_id == entity_id:
                return _card_value(card.definition)
        for card in player.graveyard:
            if card.entity_id == entity_id:
                return _card_value(card.definition)
    return 0.0


def _find_unit(env: ShadowverseEnv, player_id: int, entity_id: int) -> Unit:
    for entity in env._core.players[player_id].board:
        if isinstance(entity, Unit) and entity.entity_id == entity_id:
            return entity
    raise ValueError(f"unit {entity_id} is not on player {player_id}'s board")


def _mulligan_action(
    env: ShadowverseEnv,
    legal_actions: Sequence[int],
) -> int | None:
    if env._core.state.phase is not Phase.MULLIGAN:
        return None
    player = env._core.players[env.decision_player]
    replace_mask = sum(
        1 << index
        for index, card in enumerate(player.hand[: env.STARTING_HAND])
        if card.definition.cost > HEURISTIC_CURVE_KEEP_COST
    )
    action = env.CHOICE_OFFSET + replace_mask
    return action if action in legal_actions else None


def _choice_score(
    env: ShadowverseEnv,
    command: Choose,
) -> float:
    request = env._core.state.pending_choice
    if request is None:
        return -10_000.0
    option = next(
        (
            candidate
            for candidate in request.options
            if candidate.option_id == command.option_id
        ),
        None,
    )
    if option is None:
        return -10_000.0

    if request.choice_kind is ChoiceKind.FUSION:
        if option.option_id == "fusion:confirm":
            return 9_000.0 if request.selected_options else -200.0
        if option.option_id == "fusion:cancel":
            return -100.0
        if option.entity_id is not None:
            # Preserve valuable cards when a material choice is unavoidable.
            return 3_000.0 - _entity_value(env, option.entity_id) * 10.0

    if option.leader_player_index is not None:
        return (
            3_500.0
            if option.leader_player_index != command.player_index
            else 1_500.0
        )
    if option.entity_id is not None:
        for owner, player in enumerate(env._core.players):
            if any(
                entity.entity_id == option.entity_id
                for entity in player.board
            ):
                base = 4_000.0 if owner != command.player_index else 2_000.0
                return base + _entity_value(env, option.entity_id) * 10.0
        return 2_000.0 + _entity_value(env, option.entity_id) * 10.0
    return 1_000.0


def _attack_score(
    env: ShadowverseEnv,
    command: Attack,
) -> float:
    player_id = command.player_index
    opponent_id = 1 - player_id
    attacker = _find_unit(env, player_id, command.attacker_id)
    if command.target_id is None:
        if attacker.attack >= env._core.players[opponent_id].health:
            return 100_000.0 + attacker.attack
        return 3_000.0 + attacker.attack * 25.0

    target = _find_unit(env, opponent_id, command.target_id)
    target_has_barrier = target.barrier_charges > 0
    attacker_has_barrier = attacker.barrier_charges > 0
    kills_target = not target_has_barrier and attacker.attack >= target.health
    loses_attacker = not attacker_has_barrier and target.attack >= attacker.health
    target_value = _unit_value(target)
    attacker_value = _unit_value(attacker)
    score = 1_000.0 + min(attacker.attack, target.health) * 20.0
    if target_has_barrier:
        score += 1_200.0
    if kills_target:
        score += 4_000.0 + target_value * 30.0
    if loses_attacker:
        score -= attacker_value * 25.0
    else:
        score += 700.0
    if target.has_guard:
        score += 600.0
    return score


def _evolution_score(
    env: ShadowverseEnv,
    command: Evolve | SuperEvolve,
    face_attackers: frozenset[int],
) -> float:
    player_id = command.player_index
    opponent = env._core.players[1 - player_id]
    unit_id = command.unit_id
    unit = _find_unit(env, player_id, unit_id)
    bonus = 3 if isinstance(command, SuperEvolve) else 2
    if unit_id in face_attackers and unit.attack + bonus >= opponent.health:
        return 95_000.0 + unit.attack
    enemy_units = [entity for entity in opponent.board if isinstance(entity, Unit)]
    if enemy_units:
        killable_value = max(
            (
                _unit_value(target)
                for target in enemy_units
                if target.barrier_charges == 0
                and unit.attack + bonus >= target.health
            ),
            default=0.0,
        )
        return (
            5_500.0
            + killable_value * 20.0
            + unit.attack * 15.0
            + bonus * 100.0
        )
    if unit_id in face_attackers:
        return 3_700.0 + unit.attack * 20.0 + bonus * 100.0
    return 800.0 + _unit_value(unit) * 5.0


def _play_score(
    env: ShadowverseEnv,
    command: PlayCard,
) -> float:
    player = env._core.players[command.player_index]
    if not 0 <= command.hand_index < len(player.hand):
        return -10_000.0
    hand_card: HandCard = player.hand[command.hand_index]
    card = hand_card.definition
    opponent_health = env._core.players[1 - command.player_index].health
    if (
        card.card_type == "随从"
        and "疾驰" in card.keywords
        and (card.attack or 0) >= opponent_health
    ):
        return 80_000.0 + (card.attack or 0)
    base = {
        "随从": 2_300.0,
        "法术": 2_150.0,
        "护符": 1_900.0,
    }.get(card.card_type, 1_500.0)
    mode_bonus = 150.0 if command.mode_id != "normal" else 0.0
    return base + _card_value(card) * 20.0 + card.cost * 25.0 + mode_bonus


def _extra_pp_score(env: ShadowverseEnv, command: UseExtraPP) -> float:
    player = env._core.players[command.player_index]
    opponent = env._core.players[1 - command.player_index]
    unlocked = env._core.extra_pp_unlocked_payment_commands(
        command.player_index
    )
    if not unlocked:
        return -10_000.0
    for unlocked_command in unlocked:
        if not isinstance(unlocked_command, PlayCard):
            continue
        card = player.hand[unlocked_command.hand_index].definition
        if (
            card.card_type == "随从"
            and "疾驰" in card.keywords
            and (card.attack or 0) >= opponent.health
        ):
            return 90_000.0 + (card.attack or 0)

    incoming_attack = sum(
        entity.attack
        for entity in opponent.board
        if isinstance(entity, Unit)
    )
    under_immediate_pressure = (
        player.health <= 5 or incoming_attack >= player.health
    )
    # V1 deliberately banks the one-shot resource on the first three mana
    # turns unless it finds lethal or faces immediate lethal pressure.
    if player.max_mana < 4 and not under_immediate_pressure:
        return -100.0
    return 6_000.0 + max(
        (
            _play_score(env, unlocked_command)
            if isinstance(unlocked_command, PlayCard)
            else 2_500.0
            for unlocked_command in unlocked
        ),
        default=0.0,
    ) * 0.1


def _score_command(
    env: ShadowverseEnv,
    command: GameCommand,
    *,
    face_attackers: frozenset[int],
) -> float:
    if isinstance(command, Attack):
        return _attack_score(env, command)
    if isinstance(command, (Evolve, SuperEvolve)):
        return _evolution_score(env, command, face_attackers)
    if isinstance(command, PlayCard):
        return _play_score(env, command)
    if isinstance(command, UseExtraPP):
        return _extra_pp_score(env, command)
    if isinstance(command, Choose):
        return _choice_score(env, command)
    if isinstance(command, ActivateAmulet):
        return 2_400.0 + _entity_value(env, command.amulet_id) * 10.0
    if isinstance(command, BeginFusion):
        # Generic V1 cannot value the future fused state reliably. It may
        # complete a forced pending fusion choice, but does not initiate one.
        return -50.0
    if isinstance(command, EndTurn):
        return 0.0
    return -1_000.0


def select_heuristic_action(
    env: ShadowverseEnv,
    action_mask: Sequence[bool] | np.ndarray,
) -> int:
    """Select one deterministic legal action using generic public tactics.

    The policy is a stable evaluation anchor, not a claim of optimal play. It
    never simulates or mutates the environment and deliberately avoids card-ID
    branches so new structured cards remain usable without policy rewrites.
    """

    mask = np.asarray(action_mask, dtype=np.bool_)
    if mask.shape != (env.ACTION_SIZE,):
        raise ValueError(
            f"heuristic action mask must have shape ({env.ACTION_SIZE},)"
        )
    legal_actions = tuple(int(action) for action in np.flatnonzero(mask))
    if not legal_actions:
        raise RuntimeError("heuristic policy received an empty legal-action mask")

    mulligan = _mulligan_action(env, legal_actions)
    if mulligan is not None:
        return mulligan

    page_actions = {env.GRAVEYARD_PREV_PAGE, env.GRAVEYARD_NEXT_PAGE}
    decoded: list[tuple[int, GameCommand]] = []
    for action in legal_actions:
        if action in page_actions:
            continue
        decoded.append((action, env._decode_action(action)))
    if not decoded:
        # A graveyard page always contains a visible choice when it is legal;
        # this fallback keeps a malformed external mask deterministic.
        return min(legal_actions)

    face_attackers = frozenset(
        command.attacker_id
        for _, command in decoded
        if isinstance(command, Attack) and command.target_id is None
    )
    return max(
        decoded,
        key=lambda item: (
            _score_command(
                env,
                item[1],
                face_attackers=face_attackers,
            ),
            -item[0],
        ),
    )[0]
