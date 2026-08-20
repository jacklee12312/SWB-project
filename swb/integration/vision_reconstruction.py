from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from swb.db.repository import CardDefinition, CardRepository
from swb.deck_import import audit_official_deck_payload
from swb.engine.card_rules import RuleBook
from swb.engine.resolution import GameConfig, GameEngine
from swb.engine.state import Amulet, GraveyardCard, Phase, Unit
from swb.integration.vision_timeline import validate_action_candidate


VISION_RECONSTRUCTION_SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"invalid JSONL row at {path}:{line_number}")
            rows.append(value)
    return rows


@dataclass(frozen=True)
class VisionMatchEvidence:
    evidence_id: str
    source_path: Path
    source_video: Path
    first_player_side: str
    side_to_player_index: Mapping[str, int]
    class_ids: Mapping[str, int]
    deck_definitions: Mapping[str, tuple[CardDefinition, ...]]
    deck_hashes: Mapping[str, str]
    deck_image_paths: Mapping[str, Path]
    deck_image_hashes: Mapping[str, str]

    @classmethod
    def load(
        cls,
        path: str | Path,
        repository: CardRepository,
    ) -> VisionMatchEvidence:
        source = Path(path).resolve()
        payload = _load_json(source)
        if int(payload.get("schema_version") or 0) != 1:
            raise ValueError("unsupported match-evidence schema version")
        evidence_id = str(payload.get("match_evidence_id") or "").strip()
        if not evidence_id:
            raise ValueError("match_evidence_id is required")
        source_video = Path(str(payload.get("source_video") or "")).resolve()
        if not source_video.is_file():
            raise FileNotFoundError(source_video)
        side_map_payload = payload.get("side_to_player_index")
        if not isinstance(side_map_payload, Mapping):
            raise ValueError("side_to_player_index is required")
        side_map = {
            str(side): int(player_index)
            for side, player_index in side_map_payload.items()
        }
        if set(side_map) != {"player", "opponent"} or set(side_map.values()) != {
            0,
            1,
        }:
            raise ValueError(
                "side_to_player_index must bijectively map player/opponent to 0/1"
            )
        first_player_side = str(payload.get("first_player_side") or "")
        if first_player_side not in side_map:
            raise ValueError("first_player_side is absent from side_to_player_index")
        sides = payload.get("sides")
        if not isinstance(sides, Mapping) or set(sides) != set(side_map):
            raise ValueError("sides must define player and opponent")
        deck_definitions: dict[str, tuple[CardDefinition, ...]] = {}
        class_ids: dict[str, int] = {}
        deck_hashes: dict[str, str] = {}
        deck_image_paths: dict[str, Path] = {}
        deck_image_hashes: dict[str, str] = {}
        for side in side_map:
            side_payload = sides[side]
            if not isinstance(side_payload, Mapping):
                raise ValueError(f"sides.{side} must be an object")
            deck_hash = str(side_payload.get("official_deck_hash") or "").strip()
            audit = audit_official_deck_payload(deck_hash, repository)
            if not audit.trainable:
                raise ValueError(
                    f"sides.{side} deck is not exact-rule complete: {audit.issues}"
                )
            class_id = int(side_payload.get("class_id") or 0)
            if class_id != audit.deck.class_id:
                raise ValueError(f"sides.{side}.class_id disagrees with its deck hash")
            image_path = Path(
                str(side_payload.get("deck_source_image") or "")
            ).resolve()
            expected_image_hash = str(
                side_payload.get("deck_source_image_sha256") or ""
            ).lower()
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            actual_image_hash = _sha256(image_path)
            if expected_image_hash != actual_image_hash:
                raise ValueError(f"sides.{side} deck image SHA-256 mismatch")
            deck_definitions[side] = tuple(
                repository.get(card_id) for card_id in audit.deck.card_ids
            )
            class_ids[side] = audit.deck.class_id
            deck_hashes[side] = audit.deck.source_hash
            deck_image_paths[side] = image_path
            deck_image_hashes[side] = actual_image_hash
        return cls(
            evidence_id=evidence_id,
            source_path=source,
            source_video=source_video,
            first_player_side=first_player_side,
            side_to_player_index=side_map,
            class_ids=class_ids,
            deck_definitions=deck_definitions,
            deck_hashes=deck_hashes,
            deck_image_paths=deck_image_paths,
            deck_image_hashes=deck_image_hashes,
        )


def _candidate_identity_rows(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    single = candidate.get("card_hypothesis")
    if isinstance(single, Mapping):
        rows.append(dict(single))
    many = candidate.get("card_hypotheses")
    if isinstance(many, list):
        rows.extend(dict(item) for item in many if isinstance(item, Mapping))
    unique: dict[int, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get("canonical_card_id") or "").strip()
        if value.isdigit():
            unique.setdefault(int(value), row)
    return list(unique.values())


def _repeat_definitions(
    definitions: Sequence[CardDefinition],
    count: int,
) -> list[CardDefinition]:
    if count <= 0:
        return []
    if not definitions:
        raise ValueError("cannot reconstruct a non-empty zone without definitions")
    return list(islice(cycle(definitions), count))


def _visible_integer(
    state: Mapping[str, Any],
    field: str,
    default: int,
) -> int:
    value = state.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def _visible_board_definitions(
    previous_row: Mapping[str, Any],
    side: str,
    repository: CardRepository,
) -> list[tuple[CardDefinition, str]]:
    snapshot = previous_row.get("zone_snapshot")
    if not isinstance(snapshot, Mapping):
        return []
    cards = snapshot.get("cards")
    if not isinstance(cards, list):
        return []
    result: list[tuple[CardDefinition, str]] = []
    for card in cards:
        if not isinstance(card, Mapping):
            continue
        zone = card.get("zone")
        if not isinstance(zone, Mapping):
            continue
        if zone.get("side") != side or zone.get("semantic") != "board":
            continue
        card_id = str(card.get("canonical_card_id") or "")
        if not card_id.isdigit():
            continue
        try:
            definition = repository.get(int(card_id))
        except KeyError:
            continue
        if definition.card_type not in {"随从", "护符"}:
            continue
        result.append((definition, str(card.get("variant") or "base")))
    return result


def reconstruct_visible_checkpoint(
    evidence: VisionMatchEvidence,
    previous_row: Mapping[str, Any],
    *,
    actor_side: str,
    forced_card_id: int,
    command_kind: str = "play_card",
    repository: CardRepository,
    rulebook: RuleBook,
) -> GameEngine:
    """Build a deck-consistent branch for local action legality checks.

    Visible counters and visible board identities are copied from the frame.
    Hidden hand/deck/graveyard identities are deterministic placeholders from
    the QR-proven deck. The result must therefore not be treated as a full
    replay checkpoint or as training truth.
    """

    side_map = dict(evidence.side_to_player_index)
    if actor_side not in side_map:
        raise ValueError("actor side is absent from match evidence")
    player_zero_side = next(side for side, index in side_map.items() if index == 0)
    player_one_side = next(side for side, index in side_map.items() if index == 1)
    deck_zero = evidence.deck_definitions[player_zero_side]
    deck_one = evidence.deck_definitions[player_one_side]

    def resolve_card(card_id: int) -> CardDefinition | None:
        try:
            return repository.get(card_id)
        except KeyError:
            return None

    first_player_index = side_map[evidence.first_player_side]
    engine = GameEngine(
        deck_zero,
        deck_one,
        class_a=evidence.class_ids[player_zero_side],
        class_b=evidence.class_ids[player_one_side],
        seed=0,
        config=GameConfig(
            starting_player=first_player_index,
            validate_invariants=False,
        ),
        rulebook=rulebook,
        card_resolver=resolve_card,
    )
    engine.reset(seed=0)
    state = previous_row.get("confirmed_state")
    if not isinstance(state, Mapping):
        raise ValueError("previous timeline row has no confirmed_state")
    actor_index = side_map[actor_side]
    engine.state.active_player = actor_index
    engine.state.phase = Phase.MAIN
    engine.state.pending_choice = None
    engine.state.first_player = first_player_index
    for side, player_index in side_map.items():
        player = engine.players[player_index]
        definitions = list(evidence.deck_definitions[side])
        player.health = _visible_integer(state, f"{side}.health", player.health)
        player.max_health = max(player.max_health, player.health)
        player.mana = _visible_integer(state, f"{side}.pp.current", player.mana)
        player.max_mana = _visible_integer(
            state, f"{side}.pp.maximum", player.max_mana
        )
        player.evolution_points = _visible_integer(
            state, f"{side}.evolution_points", player.evolution_points
        )
        player.super_evolution_points = _visible_integer(
            state,
            f"{side}.super_evolution_points",
            player.super_evolution_points,
        )
        player.turns_started = max(player.turns_started, player.max_mana)
        hand_count = _visible_integer(state, f"{side}.hand_count", len(player.hand))
        deck_count = _visible_integer(state, f"{side}.deck_count", len(player.deck))
        graveyard_count = _visible_integer(
            state, f"{side}.graveyard_count", len(player.graveyard)
        )
        if side == actor_side:
            if not 0 <= player.max_mana <= 10:
                raise ValueError("actor maximum PP is outside 0..10")
            if not 0 <= player.mana <= player.max_mana + 1:
                raise ValueError("actor current PP exceeds maximum PP plus Extra PP")
            if not 0 <= hand_count <= 9:
                raise ValueError("actor hand count is outside 0..9")
        force_in_hand = side == actor_side and command_kind == "play_card"
        excluded = {forced_card_id} if force_in_hand else set()
        fillers = [
            definition
            for definition in definitions
            if definition.card_id not in excluded
        ]
        if force_in_hand:
            if hand_count < 1:
                raise ValueError("actor has no visible hand slot for a play candidate")
            forced = repository.get(forced_card_id)
            player.hand = [forced, *_repeat_definitions(fillers, hand_count - 1)]
        else:
            player.hand = _repeat_definitions(fillers, hand_count)
        player.hand_entity_ids = [0] * len(player.hand)
        player.deck = _repeat_definitions(definitions, deck_count)
        player.graveyard = [
            GraveyardCard(
                definition=definition,
                entity_id=engine.state.allocate_entity_id(),
                owner=player_index,
                entered_sequence=index + 1,
                entry_cause="vision_reconstruction_placeholder",
            )
            for index, definition in enumerate(
                _repeat_definitions(definitions, graveyard_count)
            )
        ]
        player.board = []
        for definition, variant in _visible_board_definitions(
            previous_row, side, repository
        ):
            if definition.card_type == "随从":
                unit = Unit.summon(definition)
                if variant in {"evolved", "super_evolved"}:
                    unit.evolved = True
                if variant == "super_evolved":
                    unit.super_evolved = True
                player.board.append(unit)
            elif definition.card_type == "护符":
                player.board.append(Amulet(definition=definition))
    return engine


def _candidate_for_identity(
    candidate: Mapping[str, Any],
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    result = dict(candidate)
    result["card_hypothesis"] = dict(identity)
    result.pop("card_hypotheses", None)
    return result


def validate_reconstructed_candidate(
    evidence: VisionMatchEvidence,
    previous_row: Mapping[str, Any],
    transition: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    repository: CardRepository,
    rulebook: RuleBook,
) -> dict[str, Any]:
    actor = str(candidate.get("actor") or "")
    if actor not in evidence.side_to_player_index:
        raise ValueError("candidate actor is absent from match evidence")
    deck_card_ids = {
        definition.card_id for definition in evidence.deck_definitions[actor]
    }
    branch_results: list[dict[str, Any]] = []
    for identity in _candidate_identity_rows(candidate):
        card_id = int(identity["canonical_card_id"])
        if card_id not in deck_card_ids:
            branch_results.append(
                {
                    "card_id": card_id,
                    "card_name": identity.get("name_zh_cn"),
                    "deck_consistent": False,
                    "accepted": False,
                    "status": "identity_not_in_actor_deck",
                }
            )
            continue
        try:
            engine = reconstruct_visible_checkpoint(
                evidence,
                previous_row,
                actor_side=actor,
                forced_card_id=card_id,
                command_kind=str(candidate.get("engine_command_kind") or ""),
                repository=repository,
                rulebook=rulebook,
            )
        except (KeyError, ValueError) as error:
            branch_results.append(
                {
                    "card_id": card_id,
                    "card_name": identity.get("name_zh_cn"),
                    "deck_consistent": True,
                    "accepted": False,
                    "status": "checkpoint_reconstruction_failed",
                    "error": str(error),
                }
            )
            continue
        try:
            result = validate_action_candidate(
                engine,
                transition,
                _candidate_for_identity(candidate, identity),
                side_to_player_index=evidence.side_to_player_index,
            )
        except Exception as error:
            branch_results.append(
                {
                    "card_id": card_id,
                    "card_name": identity.get("name_zh_cn"),
                    "deck_consistent": True,
                    "accepted": False,
                    "status": "engine_execution_failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            continue
        result["training_eligible"] = False
        result["training_blockers"] = [
            "engine_checkpoint_contains_reconstructed_hidden_zones"
        ]
        branch_results.append(
            {
                "card_id": card_id,
                "card_name": identity.get("name_zh_cn"),
                "deck_consistent": True,
                "accepted": bool(result["accepted"]),
                "status": result["status"],
                "engine_result": result,
            }
        )
    accepted = [result for result in branch_results if result["accepted"]]
    local_engine_validation_passed = len(accepted) == 1
    return {
        "schema_version": VISION_RECONSTRUCTION_SCHEMA_VERSION,
        "candidate_id": candidate.get("candidate_id"),
        "timestamp_seconds": transition.get("timestamp_seconds"),
        "card_frame_index": transition.get("card_frame_index"),
        "state_frame_index": transition.get("state_frame_index"),
        "actor": actor,
        "status": (
            "unique_deck_consistent_engine_match"
            if local_engine_validation_passed
            else (
                "ambiguous_deck_consistent_engine_match"
                if len(accepted) > 1
                else "no_deck_consistent_engine_match"
            )
        ),
        "local_engine_validation_passed": local_engine_validation_passed,
        "accepted_identity": (
            {
                "card_id": accepted[0]["card_id"],
                "card_name": accepted[0].get("card_name"),
                "command": accepted[0]["engine_result"]["matches"][0]["command"],
            }
            if local_engine_validation_passed
            else None
        ),
        "identity_branches": branch_results,
        "checkpoint_scope": "visible_state_plus_qr_deck_reconstruction",
        "full_hidden_state_known": False,
        "engine_state_mutated": False,
        "training_eligible": False,
        "training_blockers": [
            "hidden_hand_order_reconstructed",
            "hidden_deck_order_reconstructed",
            "graveyard_identities_reconstructed",
            "full_match_replay_not_yet_proven",
        ],
    }


def validate_timeline_rows(
    evidence: VisionMatchEvidence,
    rows: Iterable[Mapping[str, Any]],
    *,
    repository: CardRepository,
    rulebook: RuleBook,
) -> list[dict[str, Any]]:
    previous: Mapping[str, Any] | None = None
    results: list[dict[str, Any]] = []
    for row in rows:
        candidates = row.get("action_candidates")
        if previous is not None and isinstance(candidates, list):
            for candidate in candidates:
                if isinstance(candidate, Mapping):
                    results.append(
                        validate_reconstructed_candidate(
                            evidence,
                            previous,
                            row,
                            candidate,
                            repository=repository,
                            rulebook=rulebook,
                        )
                    )
        previous = row
    return results


def validate_timeline_file(
    evidence: VisionMatchEvidence,
    timeline_path: str | Path,
    *,
    repository: CardRepository,
    rulebook: RuleBook,
) -> list[dict[str, Any]]:
    return validate_timeline_rows(
        evidence,
        _load_jsonl(Path(timeline_path).resolve()),
        repository=repository,
        rulebook=rulebook,
    )
