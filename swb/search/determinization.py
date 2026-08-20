from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from swb.db.repository import CardDefinition
from swb.engine.environment import ShadowverseEnv
from swb.engine.origin import CardOrigin
from swb.engine.state import DeckCard, HandCard


class KnownDeckDeterminizationError(ValueError):
    """Raised when a hidden state cannot yet be sampled without leakage."""


@dataclass(frozen=True)
class KnownDeckDeterminizationPreflight:
    """Cheap, non-mutating eligibility check run before snapshot transfer."""

    eligible: bool
    reason: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class KnownDeckDeterminizationAudit:
    """Non-private facts proving how one search world was constructed."""

    perspective: int
    opponent_hand_count: int
    own_deck_count: int
    opponent_deck_count: int
    opponent_runtime_hand_slots_reset: int
    runtime_deck_cards_reset: int
    root_legal_action_count: int
    public_observation_unchanged: bool
    root_action_mask_unchanged: bool
    opponent_hand_sampling: str


def _plain_deck_definition(
    card: CardDefinition | DeckCard,
    *,
    label: str,
) -> tuple[CardDefinition, bool]:
    if isinstance(card, CardDefinition):
        return card, False
    del label
    return card.definition, bool(card.cost_modifiers or card.stat_modifiers)


def _validate_hidden_hand_card(card: HandCard, *, index: int) -> bool:
    if card.origin is not CardOrigin.DECK or card.source_origin is not None:
        raise KnownDeckDeterminizationError(
            "opponent hidden hand slot "
            f"{index} has unsupported private runtime state: non_deck_origin"
        )
    if card.fused_material_ids or card.fusion_used_turn is not None:
        raise KnownDeckDeterminizationError(
            "opponent hidden hand slot "
            f"{index} has unsupported private runtime state: fusion"
        )
    return bool(
        card.cost_modifiers
        or card.stat_modifiers
        or card.spellboost_count
        or card.evolutions_while_in_hand
        or card.union_burst_gauge_bonus
        or card.permanent_keywords
        or card.temporary_keywords
        or card.removed_keywords
        or card.temporary_keyword_removals
        or card.granted_last_words
        or card.effect_destroy_immunity
    )


def known_deck_determinization_preflight(
    env: ShadowverseEnv,
    *,
    perspective: int,
) -> KnownDeckDeterminizationPreflight:
    """Reject V1-ineligible private states without cloning or serializing.

    This deliberately checks only deterministic structural blockers. Public
    observation and root-mask invariance are still verified on each sampled
    world by :func:`determinize_known_decks`.
    """

    if perspective not in (0, 1):
        raise ValueError("perspective must be player 0 or 1")

    def blocked(reason: str, message: str) -> KnownDeckDeterminizationPreflight:
        return KnownDeckDeterminizationPreflight(
            eligible=False,
            reason=reason,
            message=message,
        )

    if env.terminated or env.truncated:
        return blocked("finished_game", "cannot search a finished game")
    if env.decision_player != perspective:
        return blocked(
            "wrong_decision_player",
            "known-deck search must start at the perspective player's decision",
        )

    blocked_deck_events = {
        "card_added_to_deck",
        "card_returned_to_deck",
        "deck_card_transformed",
        "deck_replaced",
    }
    for event in env._core.event_history:
        event_type = event.type.value
        if event_type in blocked_deck_events:
            return blocked(
                "deck_content_mutation",
                "known-deck determinization v1 does not yet reconstruct "
                f"deck-content mutation event {event_type}",
            )

    opponent_state = env._core.players[1 - perspective]
    if opponent_state.fusion_materials:
        return blocked(
            "opponent_fusion_materials",
            "known-deck determinization v1 does not yet reconstruct "
            "opponent fusion materials",
        )
    for index, card in enumerate(opponent_state.hand):
        if card.origin is not CardOrigin.DECK or card.source_origin is not None:
            return blocked(
                "opponent_hidden_non_deck_origin",
                "opponent hidden hand slot "
                f"{index} has unsupported private runtime state: non_deck_origin",
            )
        if card.fused_material_ids or card.fusion_used_turn is not None:
            return blocked(
                "opponent_hidden_fusion",
                "opponent hidden hand slot "
                f"{index} has unsupported private runtime state: fusion",
            )
    return KnownDeckDeterminizationPreflight(eligible=True)


def _card_sort_key(card: CardDefinition) -> tuple[int, str, int, str]:
    return (card.card_id, card.name, card.cost, card.card_type)


def _observations_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except (TypeError, ValueError):
            return False
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(_observations_equal(left[key], right[key]) for key in left)
    if (
        isinstance(left, Sequence)
        and isinstance(right, Sequence)
        and not isinstance(left, (str, bytes))
        and not isinstance(right, (str, bytes))
    ):
        return len(left) == len(right) and all(
            _observations_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float) or isinstance(right, float):
        try:
            return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=0.0)
        except (TypeError, ValueError):
            return False
    return left == right


def _make_plain_hand_card(
    definition: CardDefinition,
    entity_id: int,
    *,
    env: ShadowverseEnv,
) -> HandCard:
    core = env._core
    return HandCard(
        definition=definition,
        entity_id=entity_id,
        spellboost_cost_reduction=core.rulebook.spellboost_cost_reduction(
            definition.card_id
        ),
        cannot_be_played=core.rulebook.cannot_be_played(definition.card_id),
        origin=CardOrigin.DECK,
        printed_keyword_overrides=set(
            core.rulebook.non_intrinsic_keywords(definition.card_id)
        ),
    )


def determinize_known_decks(
    env: ShadowverseEnv,
    *,
    perspective: int,
    seed: int,
    verify_public_invariance: bool = True,
    opponent_hand_weights: Mapping[int, float] | None = None,
) -> tuple[ShadowverseEnv, KnownDeckDeterminizationAudit]:
    """Sample hidden hand allocation and deck order from exact known decks.

    The visible player's hand is preserved.  Their unknown future deck order is
    resampled.  The opponent's plain deck-origin hand plus remaining deck is
    canonicalized before shuffling, so the result cannot depend on the true
    hidden hand/deck partition or true deck order.

    V1 deliberately rejects hidden generated/fused cards and deck-content
    mutations. Per-copy hidden progress and buffs are reset to printed state
    and counted in the audit rather than copied from the live private state.
    """

    if perspective not in (0, 1):
        raise ValueError("perspective must be player 0 or 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    preflight = known_deck_determinization_preflight(
        env,
        perspective=perspective,
    )
    if not preflight.eligible:
        assert preflight.message is not None
        raise KnownDeckDeterminizationError(preflight.message)

    root_mask = env.action_mask()
    root_observation = (
        env.observation(perspective=perspective, action_mask=root_mask)
        if verify_public_invariance
        else None
    )
    branch = env.clone()
    rng = random.Random(seed)
    opponent = 1 - perspective

    own_state = branch._core.players[perspective]
    opponent_state = branch._core.players[opponent]
    own_deck_rows = [
        _plain_deck_definition(card, label="own deck") for card in own_state.deck
    ]
    opponent_deck_rows = [
        _plain_deck_definition(card, label="opponent deck")
        for card in opponent_state.deck
    ]
    own_deck = [definition for definition, _ in own_deck_rows]
    opponent_deck = [definition for definition, _ in opponent_deck_rows]
    runtime_deck_cards_reset = sum(
        int(reset) for _, reset in (*own_deck_rows, *opponent_deck_rows)
    )
    runtime_hand_slots_reset = 0
    for index, card in enumerate(opponent_state.hand):
        runtime_hand_slots_reset += int(
            _validate_hidden_hand_card(card, index=index)
        )

    # Sorting before shuffling is the central anti-leak invariant: two live
    # states with the same information set but different true hidden orders
    # produce the same sampled world for the same search seed.
    own_deck.sort(key=_card_sort_key)
    rng.shuffle(own_deck)

    hidden_pool = [card.definition for card in opponent_state.hand]
    hidden_pool.extend(opponent_deck)
    hidden_pool.sort(key=_card_sort_key)
    opponent_hand_count = len(opponent_state.hand)
    sampling_mode = "uniform"
    if opponent_hand_weights is None:
        rng.shuffle(hidden_pool)
        sampled_hand = hidden_pool[:opponent_hand_count]
        sampled_deck = hidden_pool[opponent_hand_count:]
    else:
        resolved_weights: list[float] = []
        for definition in hidden_pool:
            weight = float(opponent_hand_weights.get(definition.card_id, 0.0))
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(
                    "opponent_hand_weights must contain finite non-negative values"
                )
            resolved_weights.append(weight)
        if not any(weight > 0 for weight in resolved_weights):
            rng.shuffle(hidden_pool)
            sampled_hand = hidden_pool[:opponent_hand_count]
            sampled_deck = hidden_pool[opponent_hand_count:]
        else:
            # Exponential keys give deterministic weighted sampling without
            # replacement while preserving duplicate copies as separate items.
            keyed = [
                (
                    -math.log(max(rng.random(), 1e-12))
                    / max(weight, 1e-12),
                    index,
                    definition,
                )
                for index, (definition, weight) in enumerate(
                    zip(hidden_pool, resolved_weights)
                )
            ]
            keyed.sort(key=lambda row: (row[0], row[1]))
            selected_indices = {
                index for _, index, _ in keyed[:opponent_hand_count]
            }
            sampled_hand = [
                definition
                for index, definition in enumerate(hidden_pool)
                if index in selected_indices
            ]
            sampled_deck = [
                definition
                for index, definition in enumerate(hidden_pool)
                if index not in selected_indices
            ]
            rng.shuffle(sampled_hand)
            rng.shuffle(sampled_deck)
            sampling_mode = "weighted"

    hand_entity_ids = sorted(card.entity_id for card in opponent_state.hand)
    opponent_state.hand = [
        _make_plain_hand_card(definition, entity_id, env=branch)
        for definition, entity_id in zip(sampled_hand, hand_entity_ids)
    ]
    opponent_state.hand_entity_ids = hand_entity_ids
    own_state.deck = own_deck
    opponent_state.deck = sampled_deck

    # Future random effects are part of the sampled world too; keeping the live
    # engine RNG would leak its already-fixed future sequence.
    branch._core.random.seed(seed ^ 0x5A17_C0DE)
    branch.invalidate_cache(reason="known-deck determinization")
    branch._core.assert_invariants()

    sampled_mask = branch.action_mask()
    mask_unchanged = sampled_mask == root_mask
    if not mask_unchanged:
        raise KnownDeckDeterminizationError(
            "root legal actions changed after hidden-state sampling"
        )
    observation_unchanged = True
    if verify_public_invariance:
        sampled_observation = branch.observation(
            perspective=perspective,
            action_mask=sampled_mask,
        )
        observation_unchanged = _observations_equal(
            root_observation,
            sampled_observation,
        )
        if not observation_unchanged:
            raise KnownDeckDeterminizationError(
                "public observation changed after hidden-state sampling"
            )

    return branch, KnownDeckDeterminizationAudit(
        perspective=perspective,
        opponent_hand_count=opponent_hand_count,
        own_deck_count=len(own_state.deck),
        opponent_deck_count=len(opponent_state.deck),
        opponent_runtime_hand_slots_reset=runtime_hand_slots_reset,
        runtime_deck_cards_reset=runtime_deck_cards_reset,
        root_legal_action_count=sum(bool(value) for value in root_mask),
        public_observation_unchanged=observation_unchanged,
        root_action_mask_unchanged=mask_unchanged,
        opponent_hand_sampling=sampling_mode,
    )
