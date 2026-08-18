from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from swb.engine.environment import ShadowverseEnv
from swb.engine.origin import CardOrigin
from swb.search.determinization import KnownDeckDeterminizationError


HAND_BELIEF_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class HandBeliefFeatures:
    observation: np.ndarray
    card_indices: np.ndarray
    available_counts: np.ndarray
    opponent_hand_size: int


@dataclass(frozen=True)
class HandBeliefExample:
    features: HandBeliefFeatures
    hand_presence: np.ndarray


def _definition(entry: Any) -> Any:
    return entry.definition if hasattr(entry, "definition") else entry


def known_deck_available_counts(
    env: ShadowverseEnv,
    *,
    perspective: int,
) -> np.ndarray:
    """Return the partition-invariant opponent hidden card multiset.

    Reading hand and deck separately would leak the answer. Their union is
    determined by an exact known deck plus public zone changes, so it is a
    valid belief-model feature while v1 deck mutations remain unsupported.
    """

    if perspective not in (0, 1):
        raise ValueError("perspective must be player 0 or 1")
    opponent = env._core.players[1 - perspective]
    blocked_deck_events = {
        "card_added_to_deck",
        "card_returned_to_deck",
        "deck_card_transformed",
        "deck_replaced",
    }
    for event in env._core.event_history:
        if event.type.value in blocked_deck_events:
            raise KnownDeckDeterminizationError(
                "hand belief v1 does not reconstruct deck-content mutation "
                f"event {event.type.value}"
            )
    if opponent.fusion_materials:
        raise KnownDeckDeterminizationError(
            "hand belief v1 does not reconstruct opponent fusion materials"
        )
    for index, card in enumerate(opponent.hand):
        if card.origin is not CardOrigin.DECK or card.source_origin is not None:
            raise KnownDeckDeterminizationError(
                f"opponent hidden hand slot {index} is not an original deck card"
            )
        if card.fused_material_ids or card.fusion_used_turn is not None:
            raise KnownDeckDeterminizationError(
                f"opponent hidden hand slot {index} contains fusion state"
            )
    counts = np.zeros(len(env.card_vocabulary) + 1, dtype=np.uint8)
    for entry in (*opponent.hand, *opponent.deck):
        definition = _definition(entry)
        card_index = env._v2_card_index.get(definition.card_id, 0)
        if card_index <= 0:
            raise KnownDeckDeterminizationError(
                f"hidden card {definition.card_id} is outside the vocabulary"
            )
        if counts[card_index] == np.iinfo(np.uint8).max:
            raise OverflowError("hidden card count exceeds uint8 capacity")
        counts[card_index] += 1
    return counts


def extract_public_hand_belief_features(
    env: ShadowverseEnv,
    *,
    perspective: int,
    flattener: Any,
) -> HandBeliefFeatures:
    if env.observation_version != "v4.1":
        raise ValueError("hand belief v1 requires observation_version='v4.1'")
    mask = env.action_mask() if env.decision_player == perspective else [False] * env.ACTION_SIZE
    observation = env.observation(
        perspective=perspective,
        action_mask=mask,
    )
    opponent = env._core.players[1 - perspective]
    return HandBeliefFeatures(
        observation=flattener.encode(observation).astype(np.float32, copy=False),
        card_indices=flattener.encode_cards(observation).astype(
            np.int32, copy=False
        ),
        available_counts=known_deck_available_counts(
            env, perspective=perspective
        ),
        opponent_hand_size=len(opponent.hand),
    )


def extract_training_hand_belief_example(
    env: ShadowverseEnv,
    *,
    perspective: int,
    flattener: Any,
) -> HandBeliefExample:
    features = extract_public_hand_belief_features(
        env,
        perspective=perspective,
        flattener=flattener,
    )
    presence = np.zeros_like(features.available_counts, dtype=np.uint8)
    opponent = env._core.players[1 - perspective]
    for card in opponent.hand:
        card_index = env._v2_card_index.get(card.definition.card_id, 0)
        if card_index <= 0:
            raise KnownDeckDeterminizationError(
                f"hand label card {card.definition.card_id} is outside the vocabulary"
            )
        presence[card_index] = 1
    if np.any(presence > (features.available_counts > 0)):
        raise AssertionError("hand labels must be contained in the hidden pool")
    return HandBeliefExample(features=features, hand_presence=presence)


def uniform_presence_probabilities(
    available_counts: np.ndarray,
    hand_size: int,
) -> np.ndarray:
    counts = np.asarray(available_counts, dtype=np.int64)
    total = int(counts.sum())
    hand_size = max(0, min(int(hand_size), total))
    probabilities = np.zeros(counts.shape, dtype=np.float32)
    if total == 0 or hand_size == 0:
        return probabilities
    denominator = math.comb(total, hand_size)
    for index, count in enumerate(counts):
        if count <= 0:
            continue
        without = total - int(count)
        miss = 0.0 if without < hand_size else math.comb(without, hand_size) / denominator
        probabilities[index] = float(1.0 - miss)
    return probabilities


class HandBeliefNetwork(nn.Module):
    """Predict marginal opponent-hand presence from public v4.1 state."""

    def __init__(
        self,
        *,
        observation_size: int,
        card_slot_count: int,
        vocabulary_size: int,
        hidden_size: int = 256,
        card_embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        if observation_size <= 0 or card_slot_count < 0 or vocabulary_size <= 1:
            raise ValueError("invalid hand-belief model dimensions")
        self.observation_size = observation_size
        self.card_slot_count = card_slot_count
        self.vocabulary_size = vocabulary_size
        self.hidden_size = hidden_size
        self.card_embedding_dim = card_embedding_dim
        self.observation_encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
        )
        self.card_embedding = nn.Embedding(
            vocabulary_size,
            card_embedding_dim,
            padding_idx=0,
        )
        self.head = nn.Sequential(
            nn.Linear(
                hidden_size + card_embedding_dim * 2 + 1,
                hidden_size,
            ),
            nn.SiLU(),
            nn.Linear(hidden_size, vocabulary_size),
        )

    def forward(
        self,
        observation: torch.Tensor,
        card_indices: torch.Tensor,
        available_counts: torch.Tensor,
        hand_size: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.observation_encoder(observation)
        card_embeddings = self.card_embedding(card_indices.long())
        card_mask = card_indices.ne(0).unsqueeze(-1)
        public_card_context = (card_embeddings * card_mask).sum(dim=1) / (
            card_mask.sum(dim=1).clamp_min(1)
        )
        weights = available_counts.float().unsqueeze(-1)
        pool_context = (self.card_embedding.weight.unsqueeze(0) * weights).sum(
            dim=1
        ) / weights.sum(dim=1).clamp_min(1.0)
        scale = hand_size.float().reshape(-1, 1) / 10.0
        logits = self.head(
            torch.cat((encoded, public_card_context, pool_context, scale), dim=-1)
        )
        return logits.masked_fill(available_counts.le(0), -20.0)


@dataclass
class HandBeliefPredictor:
    model: HandBeliefNetwork
    flattener: Any
    device: torch.device
    card_vocabulary: tuple[int, ...]

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        flattener: Any,
        device: str | torch.device = "cpu",
    ) -> "HandBeliefPredictor":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema_version") != HAND_BELIEF_SCHEMA_VERSION:
            raise ValueError("unsupported hand-belief checkpoint schema")
        validation = payload.get("validation", {})
        if validation.get("beats_uniform") is not True:
            raise ValueError(
                "hand-belief checkpoint is not admitted: held-out Brier score "
                "and log loss must both beat uniform sampling"
            )
        dimensions = payload["dimensions"]
        if int(dimensions["observation_size"]) != flattener.size:
            raise ValueError("hand-belief observation size does not match flattener")
        if int(dimensions["card_slot_count"]) != flattener.card_slots:
            raise ValueError("hand-belief card slot count does not match flattener")
        model = HandBeliefNetwork(
            observation_size=int(dimensions["observation_size"]),
            card_slot_count=int(dimensions["card_slot_count"]),
            vocabulary_size=int(dimensions["vocabulary_size"]),
            hidden_size=int(dimensions["hidden_size"]),
            card_embedding_dim=int(dimensions["card_embedding_dim"]),
        )
        model.load_state_dict(payload["model_state"])
        resolved_device = torch.device(device)
        model.to(resolved_device).eval()
        vocabulary = tuple(int(value) for value in payload["card_vocabulary"])
        if len(vocabulary) + 1 != model.vocabulary_size:
            raise ValueError("hand-belief checkpoint vocabulary size is inconsistent")
        return cls(
            model=model,
            flattener=flattener,
            device=resolved_device,
            card_vocabulary=vocabulary,
        )

    def probabilities(
        self,
        env: ShadowverseEnv,
        *,
        perspective: int,
    ) -> np.ndarray:
        if tuple(env.card_vocabulary) != self.card_vocabulary:
            raise ValueError("hand-belief card vocabulary does not match environment")
        features = extract_public_hand_belief_features(
            env,
            perspective=perspective,
            flattener=self.flattener,
        )
        with torch.no_grad():
            logits = self.model(
                torch.from_numpy(features.observation).to(self.device).unsqueeze(0),
                torch.from_numpy(features.card_indices).to(self.device).unsqueeze(0),
                torch.from_numpy(features.available_counts).to(self.device).unsqueeze(0),
                torch.tensor(
                    [features.opponent_hand_size],
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
        return torch.sigmoid(logits[0]).cpu().numpy()

    def card_id_weights(
        self,
        env: ShadowverseEnv,
        *,
        perspective: int,
    ) -> dict[int, float]:
        probabilities = self.probabilities(env, perspective=perspective)
        return {
            card_id: max(float(probabilities[index]), 1e-6)
            for index, card_id in enumerate(env.card_vocabulary, start=1)
        }
