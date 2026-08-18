from __future__ import annotations

from typing import Any, Mapping

from swb.engine.commands import Evolve, GameCommand, PlayCard, SuperEvolve
from swb.engine.resolution import GameEngine


_COMMAND_TYPES = {
    "play_card": PlayCard,
    "evolve": Evolve,
    "super_evolve": SuperEvolve,
}


def _candidate_card_ids(candidate: Mapping[str, Any]) -> tuple[int, ...]:
    hypotheses: list[Mapping[str, Any]] = []
    single = candidate.get("card_hypothesis")
    if isinstance(single, Mapping):
        hypotheses.append(single)
    many = candidate.get("card_hypotheses")
    if isinstance(many, list):
        hypotheses.extend(item for item in many if isinstance(item, Mapping))
    result: list[int] = []
    for hypothesis in hypotheses:
        value = str(hypothesis.get("canonical_card_id") or "").strip()
        if not value.isdigit():
            continue
        card_id = int(value)
        if card_id not in result:
            result.append(card_id)
    return tuple(result)


def _command_card(engine: GameEngine, command: GameCommand) -> tuple[int, str] | None:
    if isinstance(command, PlayCard):
        player = engine.players[command.player_index]
        if not 0 <= command.hand_index < len(player.hand):
            return None
        card = player.hand[command.hand_index]
        return int(card.card_id), str(card.name)
    if isinstance(command, (Evolve, SuperEvolve)):
        player = engine.players[command.player_index]
        entity = next(
            (
                item
                for item in player.board
                if item.entity_id == command.unit_id
            ),
            None,
        )
        if entity is None:
            return None
        return int(entity.definition.card_id), str(entity.definition.name)
    return None


def _serialize_command(engine: GameEngine, command: GameCommand) -> dict[str, Any]:
    card = _command_card(engine, command)
    payload: dict[str, Any] = {
        "command_kind": command.type.value,
        "player_index": command.player_index,
    }
    if card is not None:
        payload["card_id"], payload["card_name"] = card
    if isinstance(command, PlayCard):
        payload.update(
            {
                "hand_index": command.hand_index,
                "mode_id": command.mode_id,
                "hand_entity_id": engine.players[command.player_index]
                .hand[command.hand_index]
                .entity_id,
            }
        )
    elif isinstance(command, (Evolve, SuperEvolve)):
        payload["unit_id"] = command.unit_id
    return payload


def _visible_checkpoint(
    engine: GameEngine,
    side_to_player_index: Mapping[str, int],
) -> dict[str, int]:
    checkpoint: dict[str, int] = {}
    for side, player_index in side_to_player_index.items():
        player = engine.players[player_index]
        checkpoint.update(
            {
                f"{side}.health": player.health,
                f"{side}.pp.current": player.mana,
                f"{side}.pp.maximum": player.max_mana,
                f"{side}.evolution_points": player.evolution_points,
                f"{side}.super_evolution_points": player.super_evolution_points,
                f"{side}.hand_count": len(player.hand),
                f"{side}.deck_count": len(player.deck),
                f"{side}.graveyard_count": len(player.graveyard),
            }
        )
    return checkpoint


def _compare_visible_deltas(
    before: Mapping[str, int],
    after: Mapping[str, int],
    observed: Mapping[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    comparisons: list[dict[str, Any]] = []
    for field in sorted(set(before) & set(after) & set(observed)):
        reading = observed[field]
        if not isinstance(reading, Mapping):
            continue
        engine_old = before[field]
        engine_value = after[field]
        engine_delta = engine_value - engine_old
        observed_old = reading.get("old_value")
        observed_value = reading.get("value")
        observed_delta = reading.get("delta")
        matches = (
            observed_old == engine_old
            and observed_value == engine_value
            and observed_delta == engine_delta
        )
        comparisons.append(
            {
                "field": field,
                "matches": matches,
                "observed": {
                    "old_value": observed_old,
                    "value": observed_value,
                    "delta": observed_delta,
                },
                "engine": {
                    "old_value": engine_old,
                    "value": engine_value,
                    "delta": engine_delta,
                },
            }
        )
    if not comparisons:
        return "not_observed", []
    if all(item["matches"] for item in comparisons):
        return "consistent", comparisons
    return "inconsistent", comparisons


def validate_action_candidate(
    engine: GameEngine,
    transition: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    side_to_player_index: Mapping[str, int],
) -> dict[str, Any]:
    """Match one Vision action candidate against a cloned engine checkpoint.

    The supplied engine is never advanced. A unique legal command is accepted
    only when every comparable visible state delta agrees with the projected
    one-command branch.
    """

    side_map = dict(side_to_player_index)
    if set(side_map.values()) != {0, 1} or len(side_map) != 2:
        raise ValueError("side_to_player_index must bijectively map two sides to 0 and 1")
    actor = str(candidate.get("actor") or "")
    if actor not in side_map:
        raise ValueError("candidate actor is absent from side_to_player_index")
    command_kind = str(candidate.get("engine_command_kind") or "")
    command_type = _COMMAND_TYPES.get(command_kind)
    card_ids = _candidate_card_ids(candidate)
    blockers: list[str] = []
    if command_type is None:
        blockers.append("unsupported_engine_command_kind")
    if not card_ids:
        blockers.append("missing_card_identity_hypothesis")

    branch = engine.clone()
    actor_player_index = side_map[actor]
    if branch.current_player != actor_player_index:
        blockers.append("candidate_actor_is_not_active_player")
    legal_commands = branch.legal_commands()
    matches: list[GameCommand] = []
    if command_type is not None and card_ids:
        for command in legal_commands:
            if not isinstance(command, command_type):
                continue
            if command.player_index != actor_player_index:
                continue
            command_card = _command_card(branch, command)
            if command_card is not None and command_card[0] in card_ids:
                matches.append(command)
    if not matches:
        blockers.append("no_legal_command_matches_identity")
    elif len(matches) > 1:
        blockers.append("multiple_legal_commands_match_identity")

    observed_deltas = transition.get("state_deltas")
    if not isinstance(observed_deltas, Mapping):
        observed_deltas = {}
    before = _visible_checkpoint(branch, side_map)
    match_results: list[dict[str, Any]] = []
    for command in matches:
        trial = branch.clone()
        trial.apply(command)
        after = _visible_checkpoint(trial, side_map)
        checkpoint_status, comparisons = _compare_visible_deltas(
            before,
            after,
            observed_deltas,
        )
        match_results.append(
            {
                "command": _serialize_command(branch, command),
                "checkpoint_status": checkpoint_status,
                "visible_delta_comparisons": comparisons,
                "awaiting_choice": trial.state.pending_choice is not None,
                "terminated": trial.terminated,
            }
        )

    if len(match_results) == 1:
        checkpoint_status = match_results[0]["checkpoint_status"]
        if checkpoint_status == "not_observed":
            blockers.append("visible_state_delta_not_observed")
        elif checkpoint_status == "inconsistent":
            blockers.append("visible_state_delta_mismatch")
        if match_results[0]["awaiting_choice"]:
            blockers.append("matching_command_requires_unresolved_choice")

    accepted = (
        len(match_results) == 1
        and match_results[0]["checkpoint_status"] == "consistent"
        and not blockers
    )
    if accepted:
        status = "unique_consistent_legal_match"
    elif len(match_results) > 1:
        status = "ambiguous_legal_match"
    elif len(match_results) == 1:
        status = (
            "legal_match_without_visible_delta"
            if match_results[0]["checkpoint_status"] == "not_observed"
            else "legal_match_checkpoint_mismatch"
        )
    elif command_type is None:
        status = "unsupported_candidate"
    else:
        status = "no_legal_match"
    return {
        "schema_version": 1,
        "candidate_id": candidate.get("candidate_id"),
        "candidate_kind": candidate.get("kind"),
        "engine_command_kind": command_kind or None,
        "actor": actor,
        "actor_player_index": actor_player_index,
        "engine_active_player": branch.current_player,
        "identity_hypotheses": list(card_ids),
        "legal_command_count": len(legal_commands),
        "matched_command_count": len(match_results),
        "status": status,
        "accepted": accepted,
        "matches": match_results,
        "blockers": blockers,
        "engine_state_mutated": False,
        "training_eligible": accepted,
    }


def validate_transition_candidates(
    engine: GameEngine,
    transition: Mapping[str, Any],
    *,
    side_to_player_index: Mapping[str, int],
) -> dict[str, Any]:
    candidates = transition.get("action_candidates")
    if not isinstance(candidates, list):
        raise ValueError("transition.action_candidates must be an array")
    results = [
        validate_action_candidate(
            engine,
            transition,
            candidate,
            side_to_player_index=side_to_player_index,
        )
        for candidate in candidates
        if isinstance(candidate, Mapping)
    ]
    return {
        "schema_version": 1,
        "timestamp_seconds": transition.get("timestamp_seconds"),
        "candidate_results": results,
        "accepted_count": sum(result["accepted"] for result in results),
        "engine_state_mutated": False,
    }
