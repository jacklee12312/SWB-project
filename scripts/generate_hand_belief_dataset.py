from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from swb.db.repository import CardRepository
from swb.engine.card_rules import RuleBook
from swb.engine.environment import MATCH_SETUP_OFFICIAL, ShadowverseEnv
from swb.rl.action_guard import FusionCancelActionGuard
from swb.rl.baseline_policy import select_baseline_action
from swb.rl.catalog import TrainableCardCatalog
from swb.rl.checkpoint import load_checkpoint
from swb.rl.ppo import ObservationFlattener
from swb.rl.runtime import WorkerAssetsSnapshot
from swb.search.determinization import KnownDeckDeterminizationError
from swb.search.hand_belief import (
    HAND_BELIEF_SCHEMA_VERSION,
    extract_training_hand_belief_example,
)


def _policy_action(
    *,
    trainer,
    env: ShadowverseEnv,
    flattener: ObservationFlattener,
    hidden_by_player: dict[int, torch.Tensor],
    generator: torch.Generator,
    policy_mask: np.ndarray,
) -> int:
    player = env.decision_player
    observation = env.observation(
        perspective=player,
        action_mask=policy_mask,
    )
    vector = torch.from_numpy(flattener.encode(observation)).to(
        trainer.device
    ).unsqueeze(0)
    card_indices = torch.from_numpy(flattener.encode_cards(observation)).to(
        trainer.device
    ).unsqueeze(0)
    mask = torch.from_numpy(policy_mask).to(trainer.device).unsqueeze(0)
    with torch.no_grad():
        logits, _, hidden = trainer.model.forward_step(
            vector,
            hidden_by_player[player],
            card_indices,
        )
        masked = trainer.model.masked_logits(logits, mask)
        action = torch.multinomial(
            torch.softmax(masked, dim=-1),
            1,
            generator=generator,
        )
    hidden_by_player[player] = hidden.detach()
    return int(action.item())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate leakage-safe public-state / true-hidden-hand labels from "
            "seeded self-play"
        )
    )
    parser.add_argument("--database", type=Path, default=Path("data/cards.sqlite3"))
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--sample-every-decisions", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--policy-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/hand_belief/self_play_v1.npz"),
    )
    args = parser.parse_args()
    if args.games <= 0:
        parser.error("--games must be positive")
    if args.sample_every_decisions <= 0:
        parser.error("--sample-every-decisions must be positive")
    if args.max_samples < 0:
        parser.error("--max-samples must be non-negative")

    repository = CardRepository(args.database)
    catalog = TrainableCardCatalog.from_repository(repository)
    rulebook = RuleBook.from_directory(ShadowverseEnv.DEFAULT_RULE_DIRECTORY)
    snapshot = WorkerAssetsSnapshot.build(repository)
    trainer = (
        None
        if args.policy_checkpoint is None
        else load_checkpoint(
            args.policy_checkpoint,
            snapshot,
            device=args.device,
            restore_rng_state=False,
        )
    )
    if trainer is not None and trainer.config.observation_version != "v4.1":
        raise ValueError("policy checkpoint must use observation v4.1")
    rng = random.Random(args.seed)
    policy_generator = torch.Generator(
        device="cpu" if trainer is None else trainer.device
    )
    policy_generator.manual_seed(args.seed)
    observations: list[np.ndarray] = []
    card_indices: list[np.ndarray] = []
    available_counts: list[np.ndarray] = []
    hand_sizes: list[int] = []
    hand_presence: list[np.ndarray] = []
    game_ids: list[int] = []
    decision_indices: list[int] = []
    skipped_unsupported = 0
    games_completed = 0
    flattener: ObservationFlattener | None = (
        None if trainer is None else trainer.flattener
    )
    try:
        for game in range(args.games):
            class_a = rng.randint(1, 7)
            class_b = rng.randint(1, 7)
            deck_a = catalog.sample_deck(class_a, rng)
            deck_b = catalog.sample_deck(class_b, rng)
            env = ShadowverseEnv(
                deck_a,
                deck_b,
                class_a=class_a,
                class_b=class_b,
                seed=args.seed + game,
                rulebook=rulebook,
                card_resolver=catalog.resolve,
                observation_version="v4.1",
                card_vocabulary=catalog.card_vocabulary,
                max_agent_steps=512,
                match_setup=MATCH_SETUP_OFFICIAL,
            )
            _, info = env.reset(seed=args.seed + game)
            if flattener is None:
                initial = env.observation(
                    perspective=env.decision_player,
                    action_mask=info["action_mask"],
                )
                flattener = ObservationFlattener.from_observation(initial)
            hidden_by_player = (
                {}
                if trainer is None
                else {
                    player: trainer.model.initial_state(
                        1, device=trainer.device
                    )
                    for player in (0, 1)
                }
            )
            guard = FusionCancelActionGuard()
            public_decision_index = 0
            while not (env.terminated or env.truncated):
                player = env.decision_player
                legal_mask = np.asarray(info["action_mask"], dtype=np.bool_)
                policy_mask = guard.policy_mask(env, player, legal_mask)
                if (
                    info["phase"] != "mulligan"
                    and public_decision_index % args.sample_every_decisions == 0
                ):
                    try:
                        example = extract_training_hand_belief_example(
                            env,
                            perspective=player,
                            flattener=flattener,
                        )
                    except KnownDeckDeterminizationError:
                        skipped_unsupported += 1
                    else:
                        observations.append(example.features.observation.copy())
                        card_indices.append(example.features.card_indices.copy())
                        available_counts.append(
                            example.features.available_counts.copy()
                        )
                        hand_sizes.append(example.features.opponent_hand_size)
                        hand_presence.append(example.hand_presence.copy())
                        game_ids.append(game)
                        decision_indices.append(public_decision_index)
                if trainer is None:
                    action = select_baseline_action(env, policy_mask, rng)
                else:
                    action = _policy_action(
                        trainer=trainer,
                        env=env,
                        flattener=flattener,
                        hidden_by_player=hidden_by_player,
                        generator=policy_generator,
                        policy_mask=policy_mask,
                    )
                guard.record_selected_action(env, player, action)
                result = env.step(action)
                info = result.info
                if info["phase"] != "mulligan":
                    public_decision_index += 1
                if args.max_samples and len(observations) >= args.max_samples:
                    break
            games_completed += 1
            if args.max_samples and len(observations) >= args.max_samples:
                break
    finally:
        if trainer is not None:
            trainer.close()

    if not observations or flattener is None:
        raise RuntimeError("no supported hand-belief examples were generated")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        observations=np.stack(observations).astype(np.float32),
        card_indices=np.stack(card_indices).astype(np.int32),
        available_counts=np.stack(available_counts).astype(np.uint8),
        hand_sizes=np.asarray(hand_sizes, dtype=np.uint8),
        hand_presence=np.stack(hand_presence).astype(np.uint8),
        game_ids=np.asarray(game_ids, dtype=np.int32),
        decision_indices=np.asarray(decision_indices, dtype=np.int32),
        card_vocabulary=np.asarray(catalog.card_vocabulary, dtype=np.int64),
    )
    metadata = {
        "schema_version": HAND_BELIEF_SCHEMA_VERSION,
        "report_kind": "hand_belief_self_play_dataset",
        "dataset": str(args.output),
        "games_requested": args.games,
        "games_completed": games_completed,
        "sample_count": len(observations),
        "skipped_unsupported_states": skipped_unsupported,
        "sample_every_decisions": args.sample_every_decisions,
        "seed": args.seed,
        "policy_checkpoint": (
            None
            if args.policy_checkpoint is None
            else str(args.policy_checkpoint)
        ),
        "observation_version": "v4.1",
        "public_history_source": (
            "v4.1 sanitized history_event_* fields; raw private action IDs are "
            "not recorded"
        ),
        "known_deck_feature": (
            "opponent hand+deck multiset only; hidden partition and order omitted"
        ),
        "dimensions": {
            "observation_size": flattener.size,
            "card_slot_count": flattener.card_slots,
            "vocabulary_size": len(catalog.card_vocabulary) + 1,
        },
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
