from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from swb.engine.environment import ShadowverseEnv
from swb.search.mcts import PolicyValueEvaluation, PolicyValueRequest


@dataclass(frozen=True)
class RecurrentEvaluatorState:
    hidden_by_player: tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class NumpyRecurrentEvaluatorState:
    """Process-portable recurrent state retained by CPU search workers."""

    hidden_by_player: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class PPOEncodedLeafBatch:
    """Compact leaves sent from CPU tree workers to one model process."""

    observations: np.ndarray
    card_indices: np.ndarray
    legal_masks: np.ndarray
    hidden_inputs: np.ndarray
    players: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.players)


@dataclass(frozen=True)
class PPOEncodedLeafResults:
    """Dense model results returned to CPU tree workers."""

    probabilities: np.ndarray
    values: np.ndarray
    next_hidden: np.ndarray

    def __len__(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class PPOLeafBatchCodec:
    """Encode engine leaves without owning or invoking a policy model."""

    flattener: Any

    def encode(
        self,
        requests: Sequence[PolicyValueRequest],
    ) -> PPOEncodedLeafBatch:
        if not requests:
            raise ValueError("cannot encode an empty PPO leaf batch")
        observations: list[np.ndarray] = []
        card_rows: list[np.ndarray] = []
        legal_masks: list[np.ndarray] = []
        hidden_rows: list[np.ndarray] = []
        players: list[int] = []
        for request in requests:
            player = int(request.player)
            state = request.state
            if not isinstance(state, NumpyRecurrentEvaluatorState):
                raise TypeError(
                    "process leaf encoder requires NumpyRecurrentEvaluatorState"
                )
            if player not in (0, 1):
                raise ValueError("player must be 0 or 1")
            legal_mask = np.asarray(request.env.action_mask(), dtype=np.bool_)
            observation = request.env.observation(
                perspective=player,
                action_mask=legal_mask,
            )
            observations.append(self.flattener.encode(observation))
            card_rows.append(self.flattener.encode_cards(observation))
            legal_masks.append(legal_mask)
            hidden_rows.append(
                np.asarray(
                    state.hidden_by_player[player],
                    dtype=np.float32,
                ).reshape(1, -1)
            )
            players.append(player)
        return PPOEncodedLeafBatch(
            observations=np.stack(observations),
            card_indices=np.stack(card_rows),
            legal_masks=np.stack(legal_masks),
            hidden_inputs=np.concatenate(hidden_rows, axis=0),
            players=tuple(players),
        )

    def decode(
        self,
        requests: Sequence[PolicyValueRequest],
        results: PPOEncodedLeafResults,
    ) -> tuple[PolicyValueEvaluation, ...]:
        if len(requests) != len(results):
            raise RuntimeError(
                "encoded PPO result count does not match leaf requests"
            )
        evaluations: list[PolicyValueEvaluation] = []
        for index, request in enumerate(requests):
            state = request.state
            if not isinstance(state, NumpyRecurrentEvaluatorState):
                raise TypeError(
                    "process leaf decoder requires NumpyRecurrentEvaluatorState"
                )
            legal_actions = np.flatnonzero(
                np.asarray(request.env.action_mask(), dtype=np.bool_)
            ).tolist()
            next_hidden = [
                np.asarray(row, dtype=np.float32).copy()
                for row in state.hidden_by_player
            ]
            next_hidden[request.player] = (
                np.asarray(results.next_hidden[index], dtype=np.float32)
                .reshape(1, -1)
                .copy()
            )
            evaluations.append(
                PolicyValueEvaluation(
                    priors={
                        int(action): float(
                            results.probabilities[index, action]
                        )
                        for action in legal_actions
                    },
                    value=float(results.values[index]),
                    next_state=NumpyRecurrentEvaluatorState(
                        hidden_by_player=(next_hidden[0], next_hidden[1])
                    ),
                )
            )
        return tuple(evaluations)


def recurrent_state_to_numpy(
    state: RecurrentEvaluatorState,
) -> NumpyRecurrentEvaluatorState:
    return NumpyRecurrentEvaluatorState(
        hidden_by_player=tuple(
            tensor.detach().cpu().numpy().astype(np.float32, copy=True)
            for tensor in state.hidden_by_player
        )
    )


def concatenate_encoded_leaf_batches(
    batches: Sequence[PPOEncodedLeafBatch],
) -> PPOEncodedLeafBatch:
    if not batches:
        raise ValueError("at least one encoded PPO leaf batch is required")
    return PPOEncodedLeafBatch(
        observations=np.concatenate(
            [batch.observations for batch in batches], axis=0
        ),
        card_indices=np.concatenate(
            [batch.card_indices for batch in batches], axis=0
        ),
        legal_masks=np.concatenate(
            [batch.legal_masks for batch in batches], axis=0
        ),
        hidden_inputs=np.concatenate(
            [batch.hidden_inputs for batch in batches], axis=0
        ),
        players=tuple(
            player for batch in batches for player in batch.players
        ),
    )


def slice_encoded_leaf_batch(
    batch: PPOEncodedLeafBatch,
    start: int,
    stop: int,
) -> PPOEncodedLeafBatch:
    return PPOEncodedLeafBatch(
        observations=batch.observations[start:stop].copy(),
        card_indices=batch.card_indices[start:stop].copy(),
        legal_masks=batch.legal_masks[start:stop].copy(),
        hidden_inputs=batch.hidden_inputs[start:stop].copy(),
        players=batch.players[start:stop],
    )


def concatenate_encoded_leaf_results(
    results: Sequence[PPOEncodedLeafResults],
) -> PPOEncodedLeafResults:
    if not results:
        raise ValueError("at least one encoded PPO leaf result is required")
    return PPOEncodedLeafResults(
        probabilities=np.concatenate(
            [result.probabilities for result in results], axis=0
        ),
        values=np.concatenate([result.values for result in results], axis=0),
        next_hidden=np.concatenate(
            [result.next_hidden for result in results], axis=0
        ),
    )


def slice_encoded_leaf_results(
    results: PPOEncodedLeafResults,
    start: int,
    stop: int,
) -> PPOEncodedLeafResults:
    return PPOEncodedLeafResults(
        probabilities=results.probabilities[start:stop].copy(),
        values=results.values[start:stop].copy(),
        next_hidden=results.next_hidden[start:stop].copy(),
    )


@dataclass
class PPOPolicyValueEvaluator:
    """Adapt one recurrent masked PPO checkpoint for tree leaf evaluation."""

    model: Any
    flattener: Any
    device: torch.device
    inference_lock: Any | None = None

    def _inference_guard(self):
        return (
            nullcontext()
            if self.inference_lock is None
            else self.inference_lock
        )

    @classmethod
    def from_trainer(cls, trainer: Any) -> "PPOPolicyValueEvaluator":
        trainer.model.eval()
        return cls(
            model=trainer.model,
            flattener=trainer.flattener,
            device=trainer.device,
        )

    def initial_state(self) -> RecurrentEvaluatorState:
        return RecurrentEvaluatorState(
            hidden_by_player=(
                self.model.initial_state(1, device=self.device),
                self.model.initial_state(1, device=self.device),
            )
        )

    def evaluate(
        self,
        env: ShadowverseEnv,
        player: int,
        state: RecurrentEvaluatorState,
    ) -> PolicyValueEvaluation:
        return self.evaluate_batch(
            (PolicyValueRequest(env=env, player=player, state=state),)
        )[0]

    def evaluate_batch(
        self,
        requests: Sequence[PolicyValueRequest],
    ) -> tuple[PolicyValueEvaluation, ...]:
        """Evaluate many independent MCTS leaves in one GPU forward pass."""

        if not requests:
            return ()
        observations: list[np.ndarray] = []
        card_rows: list[np.ndarray] = []
        legal_masks: list[np.ndarray] = []
        hidden_rows: list[torch.Tensor] = []
        for request in requests:
            player = request.player
            state = request.state
            env = request.env
            if not isinstance(state, RecurrentEvaluatorState):
                raise TypeError("PPO evaluator requires RecurrentEvaluatorState")
            if player not in (0, 1):
                raise ValueError("player must be 0 or 1")
            legal_mask = np.asarray(env.action_mask(), dtype=np.bool_)
            observation = env.observation(
                perspective=player,
                action_mask=legal_mask,
            )
            observations.append(self.flattener.encode(observation))
            card_rows.append(self.flattener.encode_cards(observation))
            legal_masks.append(legal_mask)
            hidden_rows.append(state.hidden_by_player[player])

        vector = torch.from_numpy(np.stack(observations)).to(self.device)
        card_indices = torch.from_numpy(np.stack(card_rows)).to(self.device)
        mask = torch.from_numpy(np.stack(legal_masks)).to(self.device)
        hidden_input = torch.cat(hidden_rows, dim=0)
        with self._inference_guard(), torch.no_grad():
            logits, value, hidden = self.model.forward_step(
                vector,
                hidden_input,
                card_indices,
            )
            masked = self.model.masked_logits(logits, mask)
            probabilities = torch.softmax(masked, dim=-1)
        probability_rows = probabilities.detach().cpu().numpy()
        value_rows = value.reshape(-1).detach().cpu().numpy()
        results: list[PolicyValueEvaluation] = []
        for index, request in enumerate(requests):
            next_hidden = list(request.state.hidden_by_player)
            # Clone the slice so retained search nodes do not pin the full
            # batched output tensor in GPU memory.
            next_hidden[request.player] = hidden[index : index + 1].detach().clone()
            legal_actions = np.flatnonzero(legal_masks[index]).tolist()
            results.append(
                PolicyValueEvaluation(
                    priors={
                        int(action): float(probability_rows[index, action])
                        for action in legal_actions
                    },
                    value=float(value_rows[index]),
                    next_state=RecurrentEvaluatorState(
                        hidden_by_player=(next_hidden[0], next_hidden[1])
                    ),
                )
            )
        return tuple(results)

    def evaluate_encoded(
        self,
        batch: PPOEncodedLeafBatch,
    ) -> PPOEncodedLeafResults:
        """Run one central model call for leaves encoded in worker processes."""

        if len(batch) <= 0:
            raise ValueError("cannot evaluate an empty encoded PPO leaf batch")
        vector = torch.from_numpy(batch.observations).to(self.device)
        card_indices = torch.from_numpy(batch.card_indices).to(self.device)
        mask = torch.from_numpy(batch.legal_masks).to(self.device)
        hidden_input = torch.from_numpy(batch.hidden_inputs).to(self.device)
        with self._inference_guard(), torch.no_grad():
            logits, value, hidden = self.model.forward_step(
                vector,
                hidden_input,
                card_indices,
            )
            masked = self.model.masked_logits(logits, mask)
            probabilities = torch.softmax(masked, dim=-1)
        return PPOEncodedLeafResults(
            probabilities=probabilities.detach().cpu().numpy(),
            values=value.reshape(-1).detach().cpu().numpy(),
            next_hidden=hidden.detach().cpu().numpy(),
        )

    def _evaluate_legacy(
        self,
        env: ShadowverseEnv,
        player: int,
        state: RecurrentEvaluatorState,
    ) -> PolicyValueEvaluation:
        """Retained temporarily as a direct numerical-parity test oracle."""

        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        legal_mask = np.asarray(env.action_mask(), dtype=np.bool_)
        observation = env.observation(
            perspective=player,
            action_mask=legal_mask,
        )
        vector = torch.from_numpy(self.flattener.encode(observation)).to(
            self.device
        ).unsqueeze(0)
        card_indices = torch.from_numpy(
            self.flattener.encode_cards(observation)
        ).to(self.device).unsqueeze(0)
        mask = torch.from_numpy(legal_mask).to(self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value, hidden = self.model.forward_step(
                vector,
                state.hidden_by_player[player],
                card_indices,
            )
            masked = self.model.masked_logits(logits, mask)
            probabilities = torch.softmax(masked, dim=-1)
        next_hidden = list(state.hidden_by_player)
        next_hidden[player] = hidden.detach()
        legal_actions = np.flatnonzero(legal_mask).tolist()
        return PolicyValueEvaluation(
            priors={
                int(action): float(probabilities[0, action].item())
                for action in legal_actions
            },
            value=float(value.reshape(-1)[0].item()),
            next_state=RecurrentEvaluatorState(
                hidden_by_player=(next_hidden[0], next_hidden[1])
            ),
        )
