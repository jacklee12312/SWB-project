from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from swb.rl.tactical_suite import (
    TacticalCaseError,
    load_tactical_case,
    resolve_action_selector,
)
from swb.rl.versioning import stable_json_sha256
from swb.search.mcts import MCTSConfig, run_known_deck_mcts
from swb.search.hand_belief import HandBeliefPredictor
from swb.search.ppo_evaluator import PPOPolicyValueEvaluator
from swb.simulator.service import MatchSimulator


class _SearchReplaySimulator(MatchSimulator):
    """Teacher-force a tactical prefix without checkpoint auto-actions."""

    def _advance_ai(self, max_actions: int = 512) -> None:
        del max_actions


def _source_projection(cards: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "entity_id": card.entity_id,
            "card_id": card.definition.card_id,
            "name": card.definition.name,
        }
        for card in cards
    ]


def _selector_action_ids(
    selectors: list[Mapping[str, Any]],
    *,
    legal_actions: list[Mapping[str, Any]],
    own_board: list[Mapping[str, Any]],
    own_hand: list[Mapping[str, Any]],
) -> list[int]:
    return [
        int(
            resolve_action_selector(
                selector,
                legal_actions=legal_actions,
                own_board=own_board,
                own_hand=own_hand,
            )["id"]
        )
        for selector in selectors
    ]


def search_case(
    case: Mapping[str, Any],
    *,
    checkpoint: Path,
    database: Path,
    card_catalog: Path,
    image_directory: Path,
    device: str,
    config: MCTSConfig,
    hand_belief_checkpoint: Path | None = None,
) -> dict[str, Any]:
    setup = case["setup"]
    prefix = case["prefix"]
    decision = case["decision"]
    evaluated_player = int(setup["evaluated_player"])
    with tempfile.TemporaryDirectory(prefix="swb-known-deck-mcts-") as directory:
        simulator = _SearchReplaySimulator(
            database=database,
            checkpoint=checkpoint,
            checkpoint_directory=checkpoint.parent,
            card_catalog=card_catalog,
            image_directory=image_directory,
            history_directory=directory,
            device=device,
        )
        simulator.new_match(
            seed=int(setup["seed"]),
            human_player=int(setup["human_player"]),
            human_deck=str(setup["human_deck"]),
            ai_deck=str(setup["ai_deck"]),
        )
        evaluator = PPOPolicyValueEvaluator.from_trainer(simulator.trainer)
        hand_belief = (
            None
            if hand_belief_checkpoint is None
            else HandBeliefPredictor.load(
                hand_belief_checkpoint,
                flattener=simulator.trainer.flattener,
                device=device,
            )
        )
        evaluator_state = evaluator.initial_state()

        for record in prefix["actions"]:
            env = simulator._require_env()
            expected_player = int(record["player_index"])
            action = int(record["action_id"])
            if env.decision_player != expected_player:
                raise TacticalCaseError(
                    f"sequence {record['sequence']} expected player "
                    f"{expected_player}, got {env.decision_player}"
                )
            mask = env.action_mask()
            if action >= len(mask) or not mask[action]:
                raise TacticalCaseError(
                    f"sequence {record['sequence']} action {action} is no longer legal"
                )
            # Only the evaluated player's recurrent history is public to that
            # player.  Consuming the opponent's true private observation here
            # would leak their hand into every sampled search world.
            if expected_player == evaluated_player:
                evaluation = evaluator.evaluate(
                    env,
                    evaluated_player,
                    evaluator_state,
                )
                evaluator_state = evaluation.next_state
            env.step(action)

        actual_state_hash = stable_json_sha256(simulator._history_snapshot())
        expected_state_hash = str(prefix["expected_state_sha256"])
        if actual_state_hash != expected_state_hash:
            raise TacticalCaseError(
                "tactical prefix state hash mismatch: "
                f"expected {expected_state_hash}, got {actual_state_hash}"
            )
        env = simulator._require_env()
        if env.decision_player != evaluated_player:
            raise TacticalCaseError(
                f"target belongs to player {env.decision_player}, "
                f"not evaluated player {evaluated_player}"
            )

        raw_root = evaluator.evaluate(
            env,
            evaluated_player,
            evaluator_state,
        )
        raw_policy_top = max(
            raw_root.priors,
            key=lambda action: (raw_root.priors[action], -action),
        )
        opponent_hand_weights = (
            None
            if hand_belief is None
            else hand_belief.card_id_weights(
                env,
                perspective=evaluated_player,
            )
        )
        result = run_known_deck_mcts(
            env,
            root_player=evaluated_player,
            evaluator=evaluator,
            evaluator_state=evaluator_state,
            config=config,
            opponent_hand_weights=opponent_hand_weights,
        )
        legal_actions = simulator._legal_actions()
        labels = {int(action["id"]): str(action["label"]) for action in legal_actions}
        player = env._core.players[evaluated_player]
        own_board = _source_projection(player.board)
        own_hand = _source_projection(player.hand)
        preferred_ids = _selector_action_ids(
            list(decision["preferred"]),
            legal_actions=legal_actions,
            own_board=own_board,
            own_hand=own_hand,
        )
        disfavored_ids = _selector_action_ids(
            list(decision["disfavored"]),
            legal_actions=legal_actions,
            own_board=own_board,
            own_hand=own_hand,
        )
        payload = result.as_dict()
        for row in payload["actions"]:
            row["label"] = labels.get(int(row["action"]), "")
        best_mean_value = max(
            result.actions,
            key=lambda row: (row.mean_value, row.visits, -row.action),
        ).action
        return {
            "schema_version": 1,
            "report_kind": "known_deck_mcts_tactical_case",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "case": {
                "case_id": case["case_id"],
                "title": case["title"],
                "evaluated_player": evaluated_player,
                "preferred_action_ids": preferred_ids,
                "disfavored_action_ids": disfavored_ids,
            },
            "checkpoint": {
                "path": checkpoint.as_posix(),
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            },
            "search": payload,
            "hand_belief": {
                "checkpoint": (
                    None
                    if hand_belief_checkpoint is None
                    else hand_belief_checkpoint.as_posix()
                ),
                "sampling": (
                    "uniform" if hand_belief is None else "learned_weighted"
                ),
            },
            "comparison": {
                "raw_policy_top_action": raw_policy_top,
                "raw_policy_top_label": labels.get(raw_policy_top, ""),
                "raw_policy_top_probability": raw_root.priors[raw_policy_top],
                "mcts_selected_action": result.selected_action,
                "mcts_selected_label": labels.get(result.selected_action, ""),
                "mcts_changed_top_action": (
                    result.selected_action != raw_policy_top
                ),
                "highest_mean_value_action": best_mean_value,
                "highest_mean_value_label": labels.get(best_mean_value, ""),
                "mcts_selected_preferred": result.selected_action in preferred_ids,
                "highest_mean_value_preferred": best_mean_value in preferred_ids,
                "raw_policy_top_preferred": raw_policy_top in preferred_ids,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run leakage-guarded known-deck MCTS at one checked-in tactical case"
        )
    )
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument(
        "--card-catalog",
        type=Path,
        default=Path("shadowverse_cards.json"),
    )
    parser.add_argument("--images", type=Path, default=Path("data/card_images"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--hand-belief-checkpoint",
        type=Path,
        help=(
            "optional admitted hand-belief checkpoint used to weight hidden "
            "hand determinizations"
        ),
    )
    parser.add_argument("--determinizations", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--root-uniform-prior-mix", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument(
        "--leaf-batch-size",
        type=int,
        default=1,
        help="number of virtual-visit leaves prepared per tree and GPU batch",
    )
    parser.add_argument(
        "--tree-workers",
        type=int,
        default=1,
        help="CPU threads used to advance independent determinization trees",
    )
    parser.add_argument(
        "--reuse-determinized-environment",
        action="store_true",
        help="reuse sampled worlds as search workspaces instead of cloning again",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/reports/known_deck_mcts/tactical_case.json"),
    )
    args = parser.parse_args()

    report = search_case(
        load_tactical_case(args.case),
        checkpoint=args.checkpoint,
        database=args.database,
        card_catalog=args.card_catalog,
        image_directory=args.images,
        device=args.device,
        hand_belief_checkpoint=args.hand_belief_checkpoint,
        config=MCTSConfig(
            determinizations=args.determinizations,
            simulations_per_determinization=args.simulations,
            max_depth=args.max_depth,
            c_puct=args.c_puct,
            root_uniform_prior_mix=args.root_uniform_prior_mix,
            seed=args.seed,
            leaf_batch_size=args.leaf_batch_size,
            tree_workers=args.tree_workers,
            reuse_determinized_environment=(
                args.reuse_determinized_environment
            ),
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
