from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from swb.engine.environment import ShadowverseEnv
from swb.search.mcts import PolicyValueEvaluation, PolicyValueRequest


@dataclass(frozen=True)
class RecurrentEvaluatorState:
    hidden_by_player: tuple[torch.Tensor, torch.Tensor]


@dataclass
class PPOPolicyValueEvaluator:
    """Adapt one recurrent masked PPO checkpoint for tree leaf evaluation."""

    model: Any
    flattener: Any
    device: torch.device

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
        with torch.no_grad():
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
