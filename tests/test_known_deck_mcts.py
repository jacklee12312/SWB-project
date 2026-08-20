from __future__ import annotations

import copy
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch

from swb.db.repository import CardDefinition
from swb.engine.environment import ShadowverseEnv
from swb.engine.origin import CardOrigin
from swb.rl.ppo import ObservationFlattener, RecurrentMaskedActorCritic
from swb.search.determinization import (
    KnownDeckDeterminizationError,
    determinize_known_decks,
    known_deck_determinization_preflight,
)
from swb.search.global_mcts import GlobalPPOKnownDeckMCTSService
from swb.search.mcts import (
    MCTSActionStats,
    MCTSConfig,
    MCTSResult,
    PolicyValueEvaluation,
    PolicyValueRequest,
    run_known_deck_mcts,
    run_mcts,
)
from swb.search.multiprocess_mcts import (
    PPOKnownDeckMCTSRequest,
    PersistentPPOKnownDeckMCTSExecutor,
    _SearchCommand,
    _workspace_pool_for,
)
from swb.search.ppo_evaluator import (
    NumpyRecurrentEvaluatorState,
    PPOLeafBatchCodec,
    PPOPolicyValueEvaluator,
    recurrent_state_to_numpy,
)


def card(card_id: int) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        card_set_id=10000,
        class_id=1,
        class_name="精灵",
        name=f"card-{card_id}",
        cost=1,
        card_type="随从",
        attack=1,
        life=1,
        keywords=frozenset(),
        support_level="basic",
        is_collectible=True,
    )


def environment() -> ShadowverseEnv:
    deck_a = [card(1000 + index) for index in range(40)]
    deck_b = [card(2000 + index) for index in range(40)]
    env = ShadowverseEnv(
        deck_a,
        deck_b,
        class_a=1,
        class_b=1,
        seed=17,
        starting_player=0,
        enable_mulligan=False,
        observation_version="v3",
        card_vocabulary=tuple(
            [card.card_id for card in deck_a]
            + [card.card_id for card in deck_b]
        ),
        validate_invariants=True,
    )
    env.reset(seed=17)
    return env


def hidden_ids(env: ShadowverseEnv) -> tuple[tuple[int, ...], tuple[int, ...]]:
    opponent = env._core.players[1]
    return (
        tuple(card.definition.card_id for card in opponent.hand),
        tuple(
            raw.definition.card_id
            if hasattr(raw, "definition")
            else raw.card_id
            for raw in opponent.deck
        ),
    )


class MCTSVisitPolicyTests(unittest.TestCase):
    def test_visit_policy_is_soft_normalized_and_temperature_controlled(self) -> None:
        result = MCTSResult(
            selected_action=7,
            root_player=0,
            actions=(
                MCTSActionStats(3, 1, 0.25, 0.1, 0.4),
                MCTSActionStats(7, 3, 0.75, 0.2, 0.6),
            ),
            determinizations=1,
            simulations_per_determinization=4,
            total_simulations=4,
            max_depth=2,
            c_puct=1.5,
            root_uniform_prior_mix=0.0,
            seed=1,
            elapsed_seconds=0.1,
        )

        self.assertEqual(result.visit_policy(), {3: 0.25, 7: 0.75})
        sharpened = result.visit_policy(temperature=0.5)
        self.assertAlmostEqual(sharpened[3], 0.1)
        self.assertAlmostEqual(sharpened[7], 0.9)
        with self.assertRaisesRegex(ValueError, "temperature"):
            result.visit_policy(temperature=0.0)


class KnownDeckDeterminizationTests(unittest.TestCase):
    def test_preflight_matches_static_v1_eligibility_without_mutation(self) -> None:
        env = environment()
        fingerprint = env._core.deterministic_fingerprint()

        eligible = known_deck_determinization_preflight(
            env,
            perspective=0,
        )
        self.assertTrue(eligible.eligible)
        self.assertIsNone(eligible.reason)
        self.assertEqual(env._core.deterministic_fingerprint(), fingerprint)

        env._core.players[1].hand[0].origin = CardOrigin.GENERATED
        blocked = known_deck_determinization_preflight(
            env,
            perspective=0,
        )
        self.assertFalse(blocked.eligible)
        self.assertEqual(
            blocked.reason,
            "opponent_hidden_non_deck_origin",
        )
        self.assertIn("non_deck_origin", blocked.message or "")

    def test_same_information_set_ignores_true_hidden_partition_and_order(self) -> None:
        first = environment()
        second = first.clone()
        second_opponent = second._core.players[1]
        hand_card = second_opponent.hand[0]
        deck_card = second_opponent.deck[0]
        second_opponent.hand[0] = second._core._make_hand_card(
            deck_card,
            hand_card.entity_id,
        )
        second_opponent.deck[0] = hand_card.definition
        second_opponent.deck.reverse()
        second.invalidate_cache(reason="test hidden partition mutation")

        before_first = first._core.deterministic_fingerprint()
        before_second = second._core.deterministic_fingerprint()
        sampled_first, audit_first = determinize_known_decks(
            first,
            perspective=0,
            seed=991,
        )
        sampled_second, audit_second = determinize_known_decks(
            second,
            perspective=0,
            seed=991,
        )

        self.assertEqual(hidden_ids(sampled_first), hidden_ids(sampled_second))
        self.assertEqual(
            tuple(card.card_id for card in sampled_first._core.players[0].deck),
            tuple(card.card_id for card in sampled_second._core.players[0].deck),
        )
        self.assertTrue(audit_first.public_observation_unchanged)
        self.assertTrue(audit_second.root_action_mask_unchanged)
        self.assertEqual(first._core.deterministic_fingerprint(), before_first)
        self.assertEqual(second._core.deterministic_fingerprint(), before_second)

    def test_different_seeds_sample_different_hidden_worlds(self) -> None:
        env = environment()
        first, first_audit = determinize_known_decks(env, perspective=0, seed=1)
        second, second_audit = determinize_known_decks(env, perspective=0, seed=2)

        self.assertNotEqual(hidden_ids(first), hidden_ids(second))
        self.assertEqual(first.action_mask(), env.action_mask())
        self.assertTrue(first_audit.public_observation_unchanged)
        self.assertTrue(second_audit.public_observation_unchanged)

    def test_private_generated_card_is_an_explicit_v1_blocker(self) -> None:
        env = environment()
        env._core.players[1].hand[0].origin = CardOrigin.GENERATED
        env.invalidate_cache(reason="test generated hidden card")

        with self.assertRaisesRegex(
            KnownDeckDeterminizationError,
            "non_deck_origin",
        ):
            determinize_known_decks(env, perspective=0, seed=3)

    def test_known_deck_search_keeps_live_environment_unchanged(self) -> None:
        env = environment()
        original = env._core.deterministic_fingerprint()

        result = run_known_deck_mcts(
            env,
            root_player=0,
            evaluator=_UniformEvaluator(),
            config=MCTSConfig(
                determinizations=2,
                simulations_per_determinization=4,
                max_depth=4,
                seed=42,
            ),
        )

        self.assertEqual(result.total_simulations, 8)
        self.assertEqual(len(result.audits), 2)
        self.assertIn(
            result.selected_action,
            [row.action for row in result.actions],
        )
        self.assertEqual(env._core.deterministic_fingerprint(), original)

    def test_root_policy_guard_can_narrow_environment_legal_actions(self) -> None:
        env = environment()
        allowed = next(index for index, value in enumerate(env.action_mask()) if value)
        policy_mask = [False] * env.ACTION_SIZE
        policy_mask[allowed] = True

        result = run_known_deck_mcts(
            env,
            root_player=0,
            evaluator=_UniformEvaluator(),
            root_action_mask=policy_mask,
            config=MCTSConfig(
                determinizations=1,
                simulations_per_determinization=2,
                max_depth=2,
                seed=43,
            ),
        )

        self.assertEqual(result.selected_action, allowed)
        self.assertEqual([row.action for row in result.actions], [allowed])


@dataclass
class _ToySnapshot:
    player: int
    winner: int | None
    terminated: bool


class _ToyEnvironment:
    """Two root actions: action 1 wins and action 0 loses."""

    ACTION_SIZE = 2

    def __init__(self) -> None:
        self.decision_player = 0
        self.winner: int | None = None
        self.terminated = False
        self.truncated = False

    def clone(self):
        return copy.deepcopy(self)

    def snapshot(self) -> _ToySnapshot:
        return _ToySnapshot(
            player=self.decision_player,
            winner=self.winner,
            terminated=self.terminated,
        )

    def restore(self, snapshot: _ToySnapshot) -> None:
        self.decision_player = snapshot.player
        self.winner = snapshot.winner
        self.terminated = snapshot.terminated
        self.truncated = False

    def action_mask(self) -> list[bool]:
        return [not self.terminated, not self.terminated]

    def step(self, action: int) -> None:
        if action not in (0, 1) or self.terminated:
            raise ValueError("illegal toy action")
        self.winner = 1 if action == 0 else 0
        self.terminated = True


class _UniformEvaluator:
    def initial_state(self):
        return None

    def evaluate(self, env, player, state) -> PolicyValueEvaluation:
        legal = [index for index, allowed in enumerate(env.action_mask()) if allowed]
        return PolicyValueEvaluation(
            priors={action: 1.0 / len(legal) for action in legal},
            value=0.0,
            next_state=state,
        )


class _BatchUniformEvaluator(_UniformEvaluator):
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def evaluate_batch(self, requests):
        self.batch_sizes.append(len(requests))
        return tuple(
            self.evaluate(request.env, request.player, request.state)
            for request in requests
        )


class GlobalMCTSServiceTests(unittest.TestCase):
    def test_service_batches_compatible_requests_from_distinct_models(
        self,
    ) -> None:
        class FakeModel:
            action_size = 3

        class FakeExecutor:
            received_evaluators = None

            def __init__(self, template, evaluator, **kwargs) -> None:
                del template, evaluator, kwargs

            def set_evaluator(self, evaluator) -> None:
                del evaluator

            @property
            def search_template_cache_metrics(self):
                return {
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "serializations": 0,
                    "payload_bytes": 0,
                }

            def search_many(self, requests, *, evaluators=None):
                type(self).received_evaluators = evaluators
                return tuple(
                    SimpleNamespace(
                        total_simulations=2,
                        evaluator_batches=2,
                        evaluated_leaves=4,
                        maximum_evaluator_batch_size=2,
                        ipc_round_trips=1,
                    )
                    for _ in requests
                )

            def close(self) -> None:
                pass

        flattener = SimpleNamespace(size=4, card_slots=2)
        first_evaluator = SimpleNamespace(
            model=FakeModel(), flattener=flattener
        )
        second_evaluator = SimpleNamespace(
            model=FakeModel(), flattener=flattener
        )
        request = SimpleNamespace(env=object())
        with patch(
            "swb.search.global_mcts.PersistentPPOKnownDeckMCTSExecutor",
            FakeExecutor,
        ):
            service = GlobalPPOKnownDeckMCTSService(
                process_workers=1,
                batch_wait_seconds=0.05,
                max_batch_size=2,
            )
            try:
                first = service.submit(request, first_evaluator)
                second = service.submit(request, second_evaluator)
                first.result(timeout=2.0)
                second.result(timeout=2.0)
                metrics = service.metrics
            finally:
                service.close()

        self.assertEqual(
            FakeExecutor.received_evaluators,
            (first_evaluator, second_evaluator),
        )
        self.assertEqual(metrics["service_batches"], 1.0)
        self.assertEqual(metrics["maximum_roots_per_batch"], 2.0)
        self.assertEqual(metrics["maximum_models_per_batch"], 2.0)

    def test_determinization_rejection_keeps_process_executor_hot(self) -> None:
        class FakeExecutor:
            instances = 0
            closes = 0

            def __init__(self, template, evaluator, **kwargs) -> None:
                del template, evaluator, kwargs
                type(self).instances += 1
                self.calls = 0

            def set_evaluator(self, evaluator) -> None:
                del evaluator

            @property
            def search_template_cache_metrics(self):
                return {
                    "cache_hits": max(0, self.calls - 1),
                    "cache_misses": 0,
                    "serializations": 0,
                    "payload_bytes": 0,
                }

            def search_many(self, requests, *, evaluators=None):
                self.last_evaluators = evaluators
                self.calls += 1
                if self.calls == 1:
                    raise KnownDeckDeterminizationError("expected blocker")
                return tuple(
                    SimpleNamespace(
                        total_simulations=2,
                        evaluator_batches=1,
                        evaluated_leaves=2,
                        maximum_evaluator_batch_size=2,
                        ipc_round_trips=1,
                    )
                    for _ in requests
                )

            def close(self) -> None:
                type(self).closes += 1

        evaluator = SimpleNamespace(model=object())
        request = SimpleNamespace(env=object())
        with patch(
            "swb.search.global_mcts.PersistentPPOKnownDeckMCTSExecutor",
            FakeExecutor,
        ):
            service = GlobalPPOKnownDeckMCTSService(
                process_workers=1,
                batch_wait_seconds=0.0,
            )
            try:
                rejected = service.submit(request, evaluator)
                with self.assertRaisesRegex(
                    KnownDeckDeterminizationError,
                    "expected blocker",
                ):
                    rejected.result(timeout=2.0)
                accepted = service.submit(request, evaluator)
                self.assertEqual(
                    accepted.result(timeout=2.0).total_simulations,
                    2,
                )
                metrics = service.metrics
                self.assertEqual(metrics["recoverable_rejections"], 1.0)
                self.assertEqual(metrics["executor_resets"], 0.0)
                self.assertEqual(metrics["tree_template_cache_hits"], 1.0)
                self.assertEqual(metrics["tree_template_cache_misses"], 0.0)
            finally:
                service.close()

        self.assertEqual(FakeExecutor.instances, 1)
        self.assertEqual(FakeExecutor.closes, 1)


class MCTSTests(unittest.TestCase):
    def test_tree_worker_cache_miss_requires_template_payload(self) -> None:
        env = environment()
        compatibility = env.snapshot().core.compatibility
        command = _SearchCommand(
            compatibility=compatibility,
            template_pickle=None,
            indexed_snapshots=(),
            root_player=0,
            root_legal_actions=(0,),
            evaluator_state=NumpyRecurrentEvaluatorState(hidden_by_player=()),
            simulations=1,
            max_depth=1,
            c_puct=1.5,
            root_uniform_prior_mix=0.0,
            leaf_batch_size=1,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "cache missed without a template payload",
        ):
            _workspace_pool_for(
                command,
                OrderedDict(),
                required_workspaces=1,
            )

    def test_optimized_known_deck_search_batches_and_preserves_live_state(self) -> None:
        env = environment()
        original = env._core.deterministic_fingerprint()
        evaluator = _BatchUniformEvaluator()

        result = run_known_deck_mcts(
            env,
            root_player=0,
            evaluator=evaluator,
            config=MCTSConfig(
                determinizations=2,
                simulations_per_determinization=8,
                max_depth=4,
                seed=44,
                leaf_batch_size=4,
                tree_workers=2,
                reuse_determinized_environment=True,
            ),
        )

        self.assertEqual(result.total_simulations, 16)
        self.assertTrue(result.batched_evaluator_used)
        self.assertGreater(result.maximum_evaluator_batch_size, 1)
        self.assertEqual(result.workspace_clones, 6)
        self.assertIn(8, evaluator.batch_sizes)
        self.assertEqual(env._core.deterministic_fingerprint(), original)

    def test_leaf_batch_one_matches_serial_tree_statistics(self) -> None:
        env = environment()
        common = dict(
            determinizations=2,
            simulations_per_determinization=6,
            max_depth=4,
            seed=45,
        )
        serial = run_known_deck_mcts(
            env,
            root_player=0,
            evaluator=_UniformEvaluator(),
            config=MCTSConfig(**common),
        )
        optimized = run_known_deck_mcts(
            env,
            root_player=0,
            evaluator=_BatchUniformEvaluator(),
            config=MCTSConfig(
                **common,
                leaf_batch_size=1,
                tree_workers=2,
                reuse_determinized_environment=True,
            ),
        )

        self.assertEqual(serial.selected_action, optimized.selected_action)
        self.assertEqual(serial.actions, optimized.actions)

    def test_ppo_leaf_batch_matches_single_leaf_evaluation(self) -> None:
        torch.manual_seed(46)
        env = environment()
        observation = env.observation()
        flattener = ObservationFlattener.from_observation(observation)
        model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        model.eval()
        evaluator = PPOPolicyValueEvaluator(
            model=model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        state = evaluator.initial_state()
        legacy = evaluator._evaluate_legacy(env, 0, state)
        first = evaluator.evaluate(env, 0, state)
        batched = evaluator.evaluate_batch(
            (
                PolicyValueRequest(env=env, player=0, state=state),
                PolicyValueRequest(env=env, player=0, state=state),
            )
        )

        self.assertAlmostEqual(legacy.value, first.value, places=6)
        self.assertAlmostEqual(legacy.value, batched[0].value, places=6)
        self.assertEqual(set(legacy.priors), set(batched[0].priors))
        for action, prior in legacy.priors.items():
            self.assertAlmostEqual(prior, batched[0].priors[action], places=6)
            self.assertAlmostEqual(
                batched[0].priors[action],
                batched[1].priors[action],
                places=7,
            )

    def test_encoded_leaf_batch_matches_direct_ppo_evaluation(self) -> None:
        torch.manual_seed(47)
        env = environment()
        observation = env.observation()
        flattener = ObservationFlattener.from_observation(observation)
        model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        model.eval()
        evaluator = PPOPolicyValueEvaluator(
            model=model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        state = evaluator.initial_state()
        direct = evaluator.evaluate(env, 0, state)
        request = PolicyValueRequest(
            env=env,
            player=0,
            state=recurrent_state_to_numpy(state),
        )
        codec = PPOLeafBatchCodec(flattener)
        encoded = codec.encode((request,))
        decoded = codec.decode(
            (request,),
            evaluator.evaluate_encoded(encoded),
        )[0]

        self.assertAlmostEqual(direct.value, decoded.value, places=6)
        self.assertEqual(set(direct.priors), set(decoded.priors))
        for action, prior in direct.priors.items():
            self.assertAlmostEqual(prior, decoded.priors[action], places=7)

    def test_persistent_process_trees_match_local_batched_search(self) -> None:
        torch.manual_seed(48)
        env = environment()
        observation = env.observation()
        flattener = ObservationFlattener.from_observation(observation)
        model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        model.eval()
        evaluator = PPOPolicyValueEvaluator(
            model=model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        config = MCTSConfig(
            determinizations=2,
            simulations_per_determinization=6,
            max_depth=4,
            seed=49,
            leaf_batch_size=2,
            tree_workers=1,
            reuse_determinized_environment=True,
        )
        state = evaluator.initial_state()
        local = run_known_deck_mcts(
            env,
            root_player=0,
            evaluator=evaluator,
            evaluator_state=state,
            config=config,
        )

        executor = PersistentPPOKnownDeckMCTSExecutor(
            env,
            evaluator,
            process_workers=2,
        )
        try:
            self.assertEqual(len(executor.worker_pids), 2)
            first = executor.search(
                env,
                root_player=0,
                evaluator_state=state,
                config=config,
            )
            second = executor.search(
                env,
                root_player=0,
                evaluator_state=state,
                config=config,
            )
            cache_metrics = executor.search_template_cache_metrics
        finally:
            executor.close()

        self.assertEqual(first.selected_action, local.selected_action)
        self.assertEqual(first.actions, local.actions)
        self.assertEqual(second.actions, first.actions)
        self.assertTrue(first.persistent_processes_used)
        self.assertEqual(first.process_workers, 2)
        self.assertGreaterEqual(first.maximum_evaluator_batch_size, 2)
        self.assertGreater(first.workspace_clones, 0)
        self.assertEqual(second.workspace_clones, 0)
        self.assertEqual(cache_metrics["cache_hits"], 4)
        self.assertEqual(cache_metrics["cache_misses"], 0)
        self.assertEqual(cache_metrics["serializations"], 0)
        self.assertEqual(cache_metrics["payload_bytes"], 0)
        self.assertEqual(executor.worker_pids, ())

    def test_persistent_processes_can_reconfigure_between_episodes(self) -> None:
        torch.manual_seed(50)
        first_env = environment()
        second_env = ShadowverseEnv(
            list(reversed(first_env._core.deck_lists[0])),
            list(reversed(first_env._core.deck_lists[1])),
            class_a=1,
            class_b=1,
            seed=18,
            starting_player=0,
            enable_mulligan=False,
            observation_version="v3",
            card_vocabulary=first_env.card_vocabulary,
            validate_invariants=True,
        )
        second_env.reset(seed=18)
        observation = first_env.observation()
        flattener = ObservationFlattener.from_observation(observation)
        first_model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=first_env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(first_env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        second_model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=second_env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(second_env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        first_evaluator = PPOPolicyValueEvaluator(
            model=first_model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        second_evaluator = PPOPolicyValueEvaluator(
            model=second_model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        config = MCTSConfig(
            determinizations=1,
            simulations_per_determinization=2,
            max_depth=2,
            seed=51,
            leaf_batch_size=1,
            tree_workers=1,
        )
        executor = PersistentPPOKnownDeckMCTSExecutor(
            first_env,
            first_evaluator,
            process_workers=1,
        )
        try:
            worker_pids = executor.worker_pids
            executor.search(
                first_env,
                root_player=0,
                evaluator_state=first_evaluator.initial_state(),
                config=config,
            )
            executor.set_evaluator(second_evaluator)
            executor.reconfigure(second_env)
            result = executor.search(
                second_env,
                root_player=0,
                evaluator_state=second_evaluator.initial_state(),
                config=config,
            )
            cache_metrics = executor.search_template_cache_metrics
            self.assertEqual(executor.worker_pids, worker_pids)
            self.assertTrue(result.persistent_processes_used)
            self.assertTrue(executor.compatible_with(second_env))
            self.assertEqual(cache_metrics["cache_hits"], 2)
            self.assertEqual(cache_metrics["cache_misses"], 0)
            self.assertEqual(cache_metrics["serializations"], 0)
        finally:
            executor.close()

    def test_process_executor_batches_leaves_across_roots(self) -> None:
        torch.manual_seed(52)
        env = environment()
        flattener = ObservationFlattener.from_observation(env.observation())
        model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        model.eval()
        evaluator = PPOPolicyValueEvaluator(
            model=model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        config = MCTSConfig(
            determinizations=2,
            simulations_per_determinization=2,
            max_depth=2,
            seed=53,
            leaf_batch_size=1,
            tree_workers=1,
        )
        executor = PersistentPPOKnownDeckMCTSExecutor(
            env,
            evaluator,
            process_workers=2,
        )
        try:
            results = executor.search_many((
                PPOKnownDeckMCTSRequest(
                    env=env,
                    root_player=0,
                    evaluator_state=evaluator.initial_state(),
                    config=config,
                ),
                PPOKnownDeckMCTSRequest(
                    env=env.clone(),
                    root_player=0,
                    evaluator_state=evaluator.initial_state(),
                    config=config,
                ),
            ))
        finally:
            executor.close()

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].actions, results[1].actions)
        self.assertGreaterEqual(results[0].maximum_evaluator_batch_size, 4)

    def test_process_executor_routes_each_root_to_its_own_model(self) -> None:
        class RecordingEvaluator(PPOPolicyValueEvaluator):
            def __init__(self, **kwargs) -> None:
                super().__init__(**kwargs)
                self.batch_sizes: list[int] = []

            def evaluate_encoded(self, batch):
                self.batch_sizes.append(len(batch))
                return super().evaluate_encoded(batch)

        env = environment()
        flattener = ObservationFlattener.from_observation(env.observation())

        def evaluator(seed: int) -> RecordingEvaluator:
            torch.manual_seed(seed)
            model = RecurrentMaskedActorCritic(
                flattener.size,
                action_size=env.ACTION_SIZE,
                hidden_size=16,
                card_vocabulary_size=len(env.card_vocabulary),
                card_slot_count=flattener.card_slots,
                card_embedding_dim=4,
            )
            model.eval()
            return RecordingEvaluator(
                model=model,
                flattener=flattener,
                device=torch.device("cpu"),
            )

        first_evaluator = evaluator(541)
        second_evaluator = evaluator(542)
        config = MCTSConfig(
            determinizations=1,
            simulations_per_determinization=2,
            max_depth=2,
            seed=543,
            leaf_batch_size=1,
            tree_workers=1,
        )
        executor = PersistentPPOKnownDeckMCTSExecutor(
            env,
            first_evaluator,
            process_workers=2,
        )
        try:
            results = executor.search_many(
                (
                    PPOKnownDeckMCTSRequest(
                        env=env,
                        root_player=0,
                        evaluator_state=first_evaluator.initial_state(),
                        config=config,
                    ),
                    PPOKnownDeckMCTSRequest(
                        env=env.clone(),
                        root_player=0,
                        evaluator_state=second_evaluator.initial_state(),
                        config=config,
                    ),
                ),
                evaluators=(first_evaluator, second_evaluator),
            )
        finally:
            executor.close()

        self.assertEqual(len(results), 2)
        self.assertTrue(first_evaluator.batch_sizes)
        self.assertTrue(second_evaluator.batch_sizes)
        self.assertEqual(
            sum(first_evaluator.batch_sizes),
            sum(second_evaluator.batch_sizes),
        )

    def test_process_executor_batches_roots_with_different_decks(self) -> None:
        torch.manual_seed(54)
        first_env = environment()
        second_env = ShadowverseEnv(
            list(reversed(first_env._core.deck_lists[0])),
            list(reversed(first_env._core.deck_lists[1])),
            class_a=1,
            class_b=1,
            seed=55,
            starting_player=0,
            enable_mulligan=False,
            observation_version="v3",
            card_vocabulary=first_env.card_vocabulary,
            validate_invariants=True,
        )
        second_env.reset(seed=55)
        flattener = ObservationFlattener.from_observation(
            first_env.observation()
        )
        model = RecurrentMaskedActorCritic(
            flattener.size,
            action_size=first_env.ACTION_SIZE,
            hidden_size=16,
            card_vocabulary_size=len(first_env.card_vocabulary),
            card_slot_count=flattener.card_slots,
            card_embedding_dim=4,
        )
        model.eval()
        evaluator = PPOPolicyValueEvaluator(
            model=model,
            flattener=flattener,
            device=torch.device("cpu"),
        )
        config = MCTSConfig(
            determinizations=2,
            simulations_per_determinization=2,
            max_depth=2,
            seed=56,
            leaf_batch_size=1,
            tree_workers=1,
        )
        executor = PersistentPPOKnownDeckMCTSExecutor(
            first_env,
            evaluator,
            process_workers=2,
        )
        try:
            requests = (
                PPOKnownDeckMCTSRequest(
                    env=first_env,
                    root_player=0,
                    evaluator_state=evaluator.initial_state(),
                    config=config,
                ),
                PPOKnownDeckMCTSRequest(
                    env=second_env,
                    root_player=0,
                    evaluator_state=evaluator.initial_state(),
                    config=config,
                ),
            )
            results = executor.search_many(requests)
            first_metrics = executor.search_template_cache_metrics
            executor.search_many(requests)
            second_metrics = executor.search_template_cache_metrics
        finally:
            executor.close()

        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0].maximum_evaluator_batch_size, 4)
        self.assertEqual(first_metrics["cache_hits"], 2)
        self.assertEqual(first_metrics["cache_misses"], 2)
        self.assertEqual(first_metrics["serializations"], 1)
        self.assertGreater(first_metrics["payload_bytes"], 0)
        self.assertEqual(second_metrics["cache_misses"], 2)
        self.assertEqual(second_metrics["serializations"], 1)
        self.assertEqual(
            second_metrics["payload_bytes"],
            first_metrics["payload_bytes"],
        )
        self.assertEqual(second_metrics["cache_hits"], 6)

    def test_tree_search_discovers_immediate_terminal_win(self) -> None:
        stats = run_mcts(
            _ToyEnvironment(),
            root_player=0,
            evaluator=_UniformEvaluator(),
            evaluator_state=None,
            simulations=32,
            max_depth=4,
            c_puct=1.5,
        )

        self.assertGreater(stats[1].visits, stats[0].visits)
        self.assertGreater(stats[1].value_sum, 0)
        self.assertLess(stats[0].value_sum, 0)

    def test_tree_root_can_be_restricted_without_changing_child_legality(self) -> None:
        stats = run_mcts(
            _ToyEnvironment(),
            root_player=0,
            evaluator=_UniformEvaluator(),
            evaluator_state=None,
            simulations=4,
            max_depth=4,
            c_puct=1.5,
            root_legal_actions=(0,),
        )

        self.assertEqual(set(stats), {0})


if __name__ == "__main__":
    unittest.main()
