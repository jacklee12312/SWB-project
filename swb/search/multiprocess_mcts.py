from __future__ import annotations

import multiprocessing as mp
import pickle
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from typing import Any, Mapping, Sequence

from swb.engine.environment import EnvironmentSnapshot, ShadowverseEnv
from swb.search.determinization import (
    KnownDeckDeterminizationAudit,
    determinize_known_decks,
)
from swb.search.mcts import (
    MCTSConfig,
    MCTSResult,
    PolicyValueRequest,
    _BatchedSearchMetrics,
    _Node,
    _TreeContext,
    _WorldActionStats,
    _aggregate_known_deck_result,
    _complete_wave,
    _legal_actions,
    _prepare_wave,
)
from swb.search.ppo_evaluator import (
    NumpyRecurrentEvaluatorState,
    PPOEncodedLeafBatch,
    PPOEncodedLeafResults,
    PPOLeafBatchCodec,
    PPOPolicyValueEvaluator,
    RecurrentEvaluatorState,
    concatenate_encoded_leaf_batches,
    concatenate_encoded_leaf_results,
    recurrent_state_to_numpy,
    slice_encoded_leaf_batch,
    slice_encoded_leaf_results,
)


@dataclass(frozen=True)
class _SearchCommand:
    compatibility: tuple[object, ...]
    template_pickle: bytes | None
    indexed_snapshots: tuple[tuple[int, EnvironmentSnapshot], ...]
    root_player: int
    root_legal_actions: tuple[int, ...]
    evaluator_state: NumpyRecurrentEvaluatorState
    simulations: int
    max_depth: int
    c_puct: float
    root_uniform_prior_mix: float
    leaf_batch_size: int


@dataclass(frozen=True)
class _IndexedSearchCommand:
    search_index: int
    command: _SearchCommand


@dataclass(frozen=True)
class _SearchBatchCommand:
    searches: tuple[_IndexedSearchCommand, ...]


@dataclass(frozen=True)
class _PartitionedLeafBatch:
    batch: PPOEncodedLeafBatch
    partitions: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class _WorkerComplete:
    indexed_results: tuple[
        tuple[int, int, dict[int, _WorldActionStats]], ...
    ]
    workspace_clones: int


@dataclass(frozen=True)
class PPOKnownDeckMCTSRequest:
    """One root submitted to a shared process/GPU MCTS batch."""

    env: ShadowverseEnv
    root_player: int
    evaluator_state: RecurrentEvaluatorState
    config: MCTSConfig
    root_action_mask: Sequence[bool] | None = None
    opponent_hand_weights: Mapping[int, float] | None = None


_WORKSPACE_COMPATIBILITY_CACHE_SIZE = 32


def _compatibility_cache_key(
    compatibility: tuple[object, ...],
) -> bytes:
    return pickle.dumps(
        compatibility,
        protocol=pickle.HIGHEST_PROTOCOL,
    )


def _seed_workspace_cache(
    template: ShadowverseEnv,
) -> OrderedDict[bytes, tuple[ShadowverseEnv, list[ShadowverseEnv]]]:
    compatibility = template.snapshot().core.compatibility
    return OrderedDict((
        (
            _compatibility_cache_key(compatibility),
            (template, []),
        ),
    ))


def _workspace_pool_for(
    command: _SearchCommand,
    workspace_cache: OrderedDict[
        bytes, tuple[ShadowverseEnv, list[ShadowverseEnv]]
    ],
    *,
    required_workspaces: int,
) -> tuple[list[ShadowverseEnv], int]:
    """Return reusable workspaces for one deck/configuration contract."""

    cache_key = _compatibility_cache_key(command.compatibility)
    cached = workspace_cache.get(cache_key)
    if cached is None:
        if command.template_pickle is None:
            raise RuntimeError(
                "MCTS worker template cache missed without a template payload"
            )
        template = pickle.loads(command.template_pickle)
        if template.snapshot().core.compatibility != command.compatibility:
            raise ValueError("MCTS command template compatibility mismatch")
        workspace_pool: list[ShadowverseEnv] = []
        workspace_cache[cache_key] = (template, workspace_pool)
        while len(workspace_cache) > _WORKSPACE_COMPATIBILITY_CACHE_SIZE:
            workspace_cache.popitem(last=False)
    else:
        template, workspace_pool = cached
        workspace_cache.move_to_end(cache_key)

    created = 0
    while len(workspace_pool) < required_workspaces:
        workspace_pool.append(template.clone())
        created += 1
    return workspace_pool, created


def _worker_search(
    connection: Connection,
    command: _SearchCommand,
    *,
    codec: PPOLeafBatchCodec,
    workspace_cache: OrderedDict[
        bytes, tuple[ShadowverseEnv, list[ShadowverseEnv]]
    ],
) -> _WorkerComplete:
    required_workspaces = (
        len(command.indexed_snapshots) * command.leaf_batch_size
    )
    workspace_pool, created = _workspace_pool_for(
        command,
        workspace_cache,
        required_workspaces=required_workspaces,
    )

    contexts: list[tuple[int, _TreeContext]] = []
    for local_index, (world_index, snapshot) in enumerate(
        command.indexed_snapshots
    ):
        offset = local_index * command.leaf_batch_size
        workspaces = workspace_pool[
            offset : offset + command.leaf_batch_size
        ]
        # Fail before search if a caller tries to reuse this persistent worker
        # for a different deck/configuration contract.
        workspaces[0].restore(snapshot)
        contexts.append(
            (
                world_index,
                _TreeContext(
                    root=_Node(
                        prior=1.0,
                        evaluator_state=command.evaluator_state,
                        player=command.root_player,
                    ),
                    workspaces=workspaces,
                    root_snapshot=snapshot,
                    simulations_remaining=command.simulations,
                    root_player=command.root_player,
                    root_legal_actions=command.root_legal_actions,
                ),
            )
        )

    while any(
        context.simulations_remaining > 0 for _, context in contexts
    ):
        active = [
            context
            for _, context in contexts
            if context.simulations_remaining > 0
        ]
        counts = [
            1
            if not context.root.expanded
            else min(
                command.leaf_batch_size,
                context.simulations_remaining,
            )
            for context in active
        ]
        waves = [
            _prepare_wave(
                context,
                count,
                max_depth=command.max_depth,
                c_puct=command.c_puct,
                root_uniform_prior_mix=command.root_uniform_prior_mix,
            )
            for context, count in zip(active, counts)
        ]
        flat_pending = [item for wave in waves for item in wave]
        requests = tuple(
            PolicyValueRequest(
                env=item.env,
                player=int(item.player),
                state=item.node.evaluator_state,
            )
            for item in flat_pending
            if item.terminal_value is None
        )
        if requests:
            connection.send(("leaves", codec.encode(requests)))
            response_kind, response = connection.recv()
            if response_kind != "evaluations":
                raise RuntimeError(
                    f"unexpected parent response {response_kind!r}"
                )
            if not isinstance(response, PPOEncodedLeafResults):
                raise TypeError("parent returned an invalid PPO result batch")
            evaluations = codec.decode(requests, response)
        else:
            evaluations = ()

        evaluation_offset = 0
        for context, count, wave in zip(active, counts, waves):
            needed = sum(item.terminal_value is None for item in wave)
            _complete_wave(
                wave,
                evaluations[evaluation_offset : evaluation_offset + needed],
                root_player=command.root_player,
            )
            evaluation_offset += needed
            context.simulations_remaining -= count
        if evaluation_offset != len(evaluations):
            raise RuntimeError("worker policy/value batch partition mismatch")

    return _WorkerComplete(
        indexed_results=tuple(
            (
                0,
                world_index,
                {
                    action: _WorldActionStats(
                        visits=child.visits,
                        value_sum=child.value_sum,
                        prior=child.prior,
                    )
                    for action, child in context.root.children.items()
                },
            )
            for world_index, context in contexts
        ),
        workspace_clones=created,
    )


def _worker_search_batch(
    connection: Connection,
    command: _SearchBatchCommand,
    *,
    codec: PPOLeafBatchCodec,
    workspace_cache: OrderedDict[
        bytes, tuple[ShadowverseEnv, list[ShadowverseEnv]]
    ],
) -> _WorkerComplete:
    """Advance worlds from several roots together and merge their leaves."""

    created = 0
    contexts: list[tuple[int, int, _SearchCommand, _TreeContext]] = []
    for indexed in command.searches:
        search = indexed.command
        required_workspaces = (
            len(search.indexed_snapshots) * search.leaf_batch_size
        )
        workspace_pool, added = _workspace_pool_for(
            search,
            workspace_cache,
            required_workspaces=required_workspaces,
        )
        created += added
        for local_index, (world_index, snapshot) in enumerate(
            search.indexed_snapshots
        ):
            offset = local_index * search.leaf_batch_size
            workspaces = workspace_pool[
                offset : offset + search.leaf_batch_size
            ]
            workspaces[0].restore(snapshot)
            contexts.append((
                indexed.search_index,
                world_index,
                search,
                _TreeContext(
                    root=_Node(
                        prior=1.0,
                        evaluator_state=search.evaluator_state,
                        player=search.root_player,
                    ),
                    workspaces=workspaces,
                    root_snapshot=snapshot,
                    simulations_remaining=search.simulations,
                    root_player=search.root_player,
                    root_legal_actions=search.root_legal_actions,
                ),
            ))

    while any(
        context.simulations_remaining > 0
        for _, _, _, context in contexts
    ):
        active = [
            item
            for item in contexts
            if item[3].simulations_remaining > 0
        ]
        counts = [
            1
            if not context.root.expanded
            else min(search.leaf_batch_size, context.simulations_remaining)
            for _, _, search, context in active
        ]
        waves = [
            _prepare_wave(
                context,
                count,
                max_depth=search.max_depth,
                c_puct=search.c_puct,
                root_uniform_prior_mix=search.root_uniform_prior_mix,
            )
            for (_, _, search, context), count in zip(active, counts)
        ]
        flat_pending = [item for wave in waves for item in wave]
        requests: list[PolicyValueRequest] = []
        partitions: list[tuple[int, int, int]] = []
        for (search_index, _, _, _), wave in zip(active, waves):
            start = len(requests)
            requests.extend(
                PolicyValueRequest(
                    env=item.env,
                    player=int(item.player),
                    state=item.node.evaluator_state,
                )
                for item in wave
                if item.terminal_value is None
            )
            stop = len(requests)
            if stop > start:
                partitions.append((search_index, start, stop))
        if requests:
            connection.send((
                "leaves",
                _PartitionedLeafBatch(
                    batch=codec.encode(requests),
                    partitions=tuple(partitions),
                ),
            ))
            response_kind, response = connection.recv()
            if response_kind != "evaluations":
                raise RuntimeError(
                    f"unexpected parent response {response_kind!r}"
                )
            if not isinstance(response, PPOEncodedLeafResults):
                raise TypeError("parent returned an invalid PPO result batch")
            evaluations = codec.decode(requests, response)
        else:
            evaluations = ()

        evaluation_offset = 0
        for (_, _, search, context), count, wave in zip(
            active, counts, waves
        ):
            needed = sum(item.terminal_value is None for item in wave)
            _complete_wave(
                wave,
                evaluations[evaluation_offset:evaluation_offset + needed],
                root_player=search.root_player,
            )
            evaluation_offset += needed
            context.simulations_remaining -= count
        if evaluation_offset != len(evaluations):
            raise RuntimeError("worker policy/value batch partition mismatch")

    return _WorkerComplete(
        indexed_results=tuple(
            (
                search_index,
                world_index,
                {
                    action: _WorldActionStats(
                        visits=child.visits,
                        value_sum=child.value_sum,
                        prior=child.prior,
                    )
                    for action, child in context.root.children.items()
                },
            )
            for search_index, world_index, _, context in contexts
        ),
        workspace_clones=created,
    )


def _worker_main(
    connection: Connection,
    template_pickle: bytes,
    flattener_pickle: bytes,
) -> None:
    try:
        template = pickle.loads(template_pickle)
        codec = PPOLeafBatchCodec(pickle.loads(flattener_pickle))
        workspace_cache = _seed_workspace_cache(template)
        connection.send(("ready", None))
        while True:
            kind, payload = connection.recv()
            if kind == "close":
                return
            if kind == "reconfigure":
                if not isinstance(payload, bytes):
                    raise TypeError("MCTS worker reconfiguration must be bytes")
                template = pickle.loads(payload)
                workspace_cache = _seed_workspace_cache(template)
                connection.send(
                    ("reconfigured", template.snapshot().core.compatibility)
                )
                continue
            if kind == "search_batch" and isinstance(
                payload, _SearchBatchCommand
            ):
                result = _worker_search_batch(
                    connection,
                    payload,
                    codec=codec,
                    workspace_cache=workspace_cache,
                )
                connection.send(("complete", result))
                continue
            if kind != "search" or not isinstance(payload, _SearchCommand):
                raise RuntimeError(f"unexpected worker command {kind!r}")
            result = _worker_search(
                connection,
                payload,
                codec=codec,
                workspace_cache=workspace_cache,
            )
            connection.send(("complete", result))
    except EOFError:
        return
    except BaseException as exc:
        try:
            connection.send(
                (
                    "error",
                    {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
            )
        except BaseException:
            pass
    finally:
        connection.close()


class PersistentPPOKnownDeckMCTSExecutor:
    """Persistent CPU tree processes with one central PPO leaf evaluator."""

    def __init__(
        self,
        template_env: ShadowverseEnv,
        evaluator: PPOPolicyValueEvaluator,
        *,
        process_workers: int,
        start_method: str = "spawn",
        startup_timeout_seconds: float = 60.0,
    ) -> None:
        if (
            isinstance(process_workers, bool)
            or not isinstance(process_workers, int)
            or process_workers <= 0
        ):
            raise ValueError("process_workers must be a positive integer")
        if startup_timeout_seconds <= 0:
            raise ValueError("startup_timeout_seconds must be positive")
        self.evaluator = evaluator
        self.process_workers = process_workers
        self._compatibility = template_env.snapshot().core.compatibility
        self._context = mp.get_context(start_method)
        self._connections: list[Connection] = []
        self._processes: list[mp.Process] = []
        self._closed = False
        self._broken = False
        initial_cache_key = _compatibility_cache_key(self._compatibility)
        self._worker_template_cache_keys: list[OrderedDict[bytes, None]] = [
            OrderedDict(((initial_cache_key, None),))
            for _ in range(process_workers)
        ]
        self._search_command_template_cache_hits = 0
        self._search_command_template_cache_misses = 0
        self._search_command_template_serializations = 0
        self._search_command_template_payload_bytes = 0
        template_pickle = pickle.dumps(
            template_env,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        flattener_pickle = pickle.dumps(
            evaluator.flattener,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        try:
            for index in range(process_workers):
                parent, child = self._context.Pipe(duplex=True)
                process = self._context.Process(
                    target=_worker_main,
                    args=(child, template_pickle, flattener_pickle),
                    name=f"swb-mcts-cpu-{index}",
                )
                process.start()
                child.close()
                self._connections.append(parent)
                self._processes.append(process)
            deadline = time.monotonic() + startup_timeout_seconds
            pending = set(range(process_workers))
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("MCTS worker startup timed out")
                ready = wait(
                    [self._connections[index] for index in pending],
                    timeout=remaining,
                )
                if not ready:
                    raise TimeoutError("MCTS worker startup timed out")
                for connection in ready:
                    index = self._connections.index(connection)
                    kind, payload = connection.recv()
                    if kind == "error":
                        raise RuntimeError(
                            "MCTS worker failed during startup: "
                            f"{payload['type']}: {payload['message']}\n"
                            f"{payload['traceback']}"
                        )
                    if kind != "ready":
                        raise RuntimeError(
                            f"unexpected MCTS startup message {kind!r}"
                        )
                    pending.remove(index)
        except BaseException:
            self._broken = True
            self.close()
            raise

    @property
    def worker_pids(self) -> tuple[int, ...]:
        return tuple(
            int(process.pid)
            for process in self._processes
            if process.pid is not None and process.is_alive()
        )

    @property
    def search_template_cache_metrics(self) -> dict[str, int]:
        """Return cumulative parent-to-tree-worker template transport counts."""

        return {
            "cache_hits": self._search_command_template_cache_hits,
            "cache_misses": self._search_command_template_cache_misses,
            "serializations": self._search_command_template_serializations,
            "payload_bytes": self._search_command_template_payload_bytes,
        }

    def _template_payload_for_worker(
        self,
        worker_index: int,
        *,
        compatibility: tuple[object, ...],
        template_env: ShadowverseEnv,
        serialized_templates: dict[bytes, bytes],
    ) -> bytes | None:
        cache_key = _compatibility_cache_key(compatibility)
        worker_cache = self._worker_template_cache_keys[worker_index]
        if cache_key in worker_cache:
            worker_cache.move_to_end(cache_key)
            self._search_command_template_cache_hits += 1
            return None

        payload = serialized_templates.get(cache_key)
        if payload is None:
            payload = pickle.dumps(
                template_env,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            serialized_templates[cache_key] = payload
            self._search_command_template_serializations += 1
        worker_cache[cache_key] = None
        while len(worker_cache) > _WORKSPACE_COMPATIBILITY_CACHE_SIZE:
            worker_cache.popitem(last=False)
        self._search_command_template_cache_misses += 1
        self._search_command_template_payload_bytes += len(payload)
        return payload

    def compatible_with(self, env: ShadowverseEnv) -> bool:
        return env.snapshot().core.compatibility == self._compatibility

    def set_evaluator(self, evaluator: PPOPolicyValueEvaluator) -> None:
        """Replace the central model without restarting CPU workers."""

        if self._closed:
            raise RuntimeError("persistent MCTS executor is closed")
        if self._broken:
            raise RuntimeError("persistent MCTS executor is broken")
        if evaluator.flattener.size != self.evaluator.flattener.size:
            raise ValueError("MCTS evaluator observation size changed")
        if evaluator.flattener.card_slots != self.evaluator.flattener.card_slots:
            raise ValueError("MCTS evaluator card-slot layout changed")
        self.evaluator = evaluator

    def reconfigure(self, template_env: ShadowverseEnv) -> None:
        """Replace episode-specific engine templates while keeping processes."""

        if self._closed:
            raise RuntimeError("persistent MCTS executor is closed")
        if self._broken:
            raise RuntimeError("persistent MCTS executor is broken")
        compatibility = template_env.snapshot().core.compatibility
        if compatibility == self._compatibility:
            return
        payload = pickle.dumps(
            template_env,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        try:
            for connection in self._connections:
                connection.send(("reconfigure", payload))
            pending = set(range(len(self._connections)))
            while pending:
                ready = wait(
                    [self._connections[index] for index in pending]
                )
                for connection in ready:
                    index = self._connections.index(connection)
                    kind, response = connection.recv()
                    if kind == "error":
                        raise RuntimeError(
                            "MCTS worker failed during reconfiguration: "
                            f"{response['type']}: {response['message']}\n"
                            f"{response['traceback']}"
                        )
                    if kind != "reconfigured":
                        raise RuntimeError(
                            "unexpected MCTS reconfiguration message "
                            f"{kind!r}"
                        )
                    if response != compatibility:
                        raise RuntimeError(
                            "MCTS worker restored an incompatible template"
                        )
                    pending.remove(index)
        except BaseException:
            self._broken = True
            raise
        self._compatibility = compatibility
        cache_key = _compatibility_cache_key(compatibility)
        self._worker_template_cache_keys = [
            OrderedDict(((cache_key, None),))
            for _ in self._connections
        ]

    def search(
        self,
        env: ShadowverseEnv,
        *,
        root_player: int,
        evaluator_state: RecurrentEvaluatorState,
        config: MCTSConfig,
        root_action_mask: Sequence[bool] | None = None,
        opponent_hand_weights: Mapping[int, float] | None = None,
    ) -> MCTSResult:
        return self.search_many((
            PPOKnownDeckMCTSRequest(
                env=env,
                root_player=root_player,
                evaluator_state=evaluator_state,
                config=config,
                root_action_mask=root_action_mask,
                opponent_hand_weights=opponent_hand_weights,
            ),
        ))[0]

    def search_many(
        self,
        requests: Sequence[PPOKnownDeckMCTSRequest],
        *,
        evaluators: Sequence[PPOPolicyValueEvaluator] | None = None,
    ) -> tuple[MCTSResult, ...]:
        """Search roots with shared trees and correctly routed PPO evaluators."""

        if not requests:
            raise ValueError("at least one MCTS request is required")
        if self._closed:
            raise RuntimeError("persistent MCTS executor is closed")
        if self._broken:
            raise RuntimeError("persistent MCTS executor is broken")
        evaluators_by_search = (
            tuple(self.evaluator for _ in requests)
            if evaluators is None
            else tuple(evaluators)
        )
        if len(evaluators_by_search) != len(requests):
            raise ValueError("evaluators must match the MCTS request count")
        for evaluator in evaluators_by_search:
            if evaluator.flattener.size != self.evaluator.flattener.size:
                raise ValueError("MCTS evaluator observation size changed")
            if (
                evaluator.flattener.card_slots
                != self.evaluator.flattener.card_slots
            ):
                raise ValueError("MCTS evaluator card-slot layout changed")
        started = time.perf_counter()
        root_actions_by_search: list[tuple[int, ...]] = []
        audits_by_search: list[list[KnownDeckDeterminizationAudit]] = []
        snapshots_by_search: list[
            list[tuple[int, EnvironmentSnapshot]]
        ] = []
        compatibilities_by_search: list[tuple[object, ...]] = []
        total_worlds = 0
        for request in requests:
            env = request.env
            config = request.config
            if config.tree_workers != 1:
                raise ValueError(
                    "tree_workers must remain 1 when process_workers are enabled"
                )
            if env.decision_player != request.root_player:
                raise ValueError("root_player must own the current decision")
            environment_mask = tuple(
                bool(value) for value in env.action_mask()
            )
            if request.root_action_mask is not None:
                if len(request.root_action_mask) != len(environment_mask):
                    raise ValueError(
                        "root_action_mask size does not match the environment"
                    )
                if any(
                    bool(allowed) and not environment_mask[index]
                    for index, allowed in enumerate(
                        request.root_action_mask
                    )
                ):
                    raise ValueError(
                        "root_action_mask enables an illegal environment action"
                    )
                root_actions = _legal_actions(request.root_action_mask)
            else:
                root_actions = _legal_actions(environment_mask)
            if not root_actions:
                raise ValueError("root has no legal actions")
            root_actions_by_search.append(root_actions)

            environment_snapshot = env.snapshot()
            compatibility = environment_snapshot.core.compatibility
            compatibilities_by_search.append(compatibility)

            audits: list[KnownDeckDeterminizationAudit] = []
            indexed_snapshots: list[tuple[int, EnvironmentSnapshot]] = []
            for world_index in range(config.determinizations):
                world, audit = determinize_known_decks(
                    env,
                    perspective=request.root_player,
                    seed=config.seed + world_index * 1_000_003,
                    verify_public_invariance=config.verify_public_invariance,
                    opponent_hand_weights=request.opponent_hand_weights,
                )
                audits.append(audit)
                indexed_snapshots.append((world_index, world.snapshot()))
            audits_by_search.append(audits)
            snapshots_by_search.append(indexed_snapshots)
            total_worlds += config.determinizations

        active_count = min(self.process_workers, total_worlds)
        groups: list[dict[int, list[tuple[int, EnvironmentSnapshot]]]] = [
            {} for _ in range(active_count)
        ]
        task_index = 0
        for search_index, snapshots in enumerate(snapshots_by_search):
            for world_index, snapshot in snapshots:
                worker_index = task_index % active_count
                groups[worker_index].setdefault(search_index, []).append(
                    (world_index, snapshot)
                )
                task_index += 1

        active = set(range(active_count))
        serialized_templates: dict[bytes, bytes] = {}
        for worker_index in active:
            indexed_commands: list[_IndexedSearchCommand] = []
            for search_index, snapshots in sorted(
                groups[worker_index].items()
            ):
                request = requests[search_index]
                config = request.config
                indexed_commands.append(_IndexedSearchCommand(
                    search_index=search_index,
                    command=_SearchCommand(
                        compatibility=compatibilities_by_search[search_index],
                        template_pickle=self._template_payload_for_worker(
                            worker_index,
                            compatibility=(
                                compatibilities_by_search[search_index]
                            ),
                            template_env=request.env,
                            serialized_templates=serialized_templates,
                        ),
                        indexed_snapshots=tuple(snapshots),
                        root_player=request.root_player,
                        root_legal_actions=(
                            root_actions_by_search[search_index]
                        ),
                        evaluator_state=recurrent_state_to_numpy(
                            request.evaluator_state
                        ),
                        simulations=config.simulations_per_determinization,
                        max_depth=config.max_depth,
                        c_puct=config.c_puct,
                        root_uniform_prior_mix=(
                            config.root_uniform_prior_mix
                        ),
                        leaf_batch_size=config.leaf_batch_size,
                    ),
                ))
            self._connections[worker_index].send((
                "search_batch",
                _SearchBatchCommand(searches=tuple(indexed_commands)),
            ))

        aggregate_metrics = _BatchedSearchMetrics(
            batched_evaluator_used=True
        )
        ipc_round_trips = 0
        world_results_by_search: list[
            list[dict[int, _WorldActionStats] | None]
        ] = [
            [None] * request.config.determinizations
            for request in requests
        ]
        try:
            while active:
                messages: dict[int, tuple[str, object]] = {}
                pending = set(active)
                while pending:
                    ready = wait(
                        [self._connections[index] for index in pending]
                    )
                    for connection in ready:
                        index = self._connections.index(connection)
                        messages[index] = connection.recv()
                        pending.remove(index)

                leaf_payloads: dict[int, _PartitionedLeafBatch] = {}
                for index in sorted(messages):
                    kind, payload = messages[index]
                    if kind == "error":
                        raise RuntimeError(
                            "MCTS worker failed: "
                            f"{payload['type']}: {payload['message']}\n"
                            f"{payload['traceback']}"
                        )
                    if kind == "complete":
                        if not isinstance(payload, _WorkerComplete):
                            raise TypeError(
                                "MCTS worker returned an invalid completion"
                            )
                        for (
                            search_index,
                            world_index,
                            result,
                        ) in payload.indexed_results:
                            world_results_by_search[search_index][
                                world_index
                            ] = result
                        aggregate_metrics.workspace_clones += (
                            payload.workspace_clones
                        )
                        active.remove(index)
                        continue
                    if kind != "leaves" or not isinstance(
                        payload, _PartitionedLeafBatch
                    ):
                        raise RuntimeError(
                            f"unexpected MCTS worker message {kind!r}"
                        )
                    leaf_payloads[index] = payload

                if leaf_payloads:
                    evaluator_groups: OrderedDict[
                        int,
                        tuple[
                            PPOPolicyValueEvaluator,
                            list[tuple[int, int, PPOEncodedLeafBatch]],
                        ],
                    ] = OrderedDict()
                    for worker_index, payload in sorted(
                        leaf_payloads.items()
                    ):
                        for partition_index, (
                            search_index,
                            start,
                            stop,
                        ) in enumerate(payload.partitions):
                            evaluator = evaluators_by_search[search_index]
                            evaluator_key = id(evaluator.model)
                            if evaluator_key not in evaluator_groups:
                                evaluator_groups[evaluator_key] = (
                                    evaluator,
                                    [],
                                )
                            evaluator_groups[evaluator_key][1].append((
                                worker_index,
                                partition_index,
                                slice_encoded_leaf_batch(
                                    payload.batch,
                                    start,
                                    stop,
                                ),
                            ))

                    partition_results: dict[
                        tuple[int, int], PPOEncodedLeafResults
                    ] = {}
                    for evaluator, partitions in evaluator_groups.values():
                        combined = concatenate_encoded_leaf_batches([
                            partition[2] for partition in partitions
                        ])
                        evaluated = evaluator.evaluate_encoded(combined)
                        aggregate_metrics.evaluator_batches += 1
                        aggregate_metrics.evaluated_leaves += len(combined)
                        aggregate_metrics.maximum_evaluator_batch_size = max(
                            aggregate_metrics.maximum_evaluator_batch_size,
                            len(combined),
                        )
                        offset = 0
                        for worker_index, partition_index, batch in partitions:
                            stop = offset + len(batch)
                            partition_results[(
                                worker_index,
                                partition_index,
                            )] = slice_encoded_leaf_results(
                                evaluated,
                                offset,
                                stop,
                            )
                            offset = stop
                        if offset != len(evaluated):
                            raise RuntimeError(
                                "model-specific PPO result partition mismatch"
                            )

                    ipc_round_trips += 1
                    for worker_index, payload in sorted(
                        leaf_payloads.items()
                    ):
                        results = [
                            partition_results[(
                                worker_index,
                                partition_index,
                            )]
                            for partition_index in range(
                                len(payload.partitions)
                            )
                        ]
                        self._connections[worker_index].send(
                            (
                                "evaluations",
                                concatenate_encoded_leaf_results(results),
                            )
                        )
        except BaseException:
            self._broken = True
            self.close()
            raise

        if any(
            result is None
            for world_results in world_results_by_search
            for result in world_results
        ):
            raise RuntimeError("persistent MCTS workers omitted a world result")
        elapsed = time.perf_counter() - started
        # The shared evaluator metrics describe the real global batch. Expose
        # them on every result so callers can report the shared pipeline rather
        # than pretending each root ran an isolated set of GPU calls.
        results: list[MCTSResult] = []
        for search_index, request in enumerate(requests):
            world_results = world_results_by_search[search_index]
            results.append(_aggregate_known_deck_result(
                [result for result in world_results if result is not None],
                root_actions=root_actions_by_search[search_index],
                root_player=request.root_player,
                config=request.config,
                elapsed_seconds=elapsed,
                metrics=aggregate_metrics,
                audits=audits_by_search[search_index],
                process_workers=active_count,
                persistent_processes_used=True,
                ipc_round_trips=ipc_round_trips,
            ))
        return tuple(results)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._broken:
            for connection, process in zip(
                self._connections,
                self._processes,
            ):
                if process.is_alive():
                    try:
                        connection.send(("close", None))
                    except (BrokenPipeError, EOFError, OSError):
                        pass
        for process in self._processes:
            process.join(timeout=5.0)
        for process in self._processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
        for connection in self._connections:
            connection.close()

    def __enter__(self) -> "PersistentPPOKnownDeckMCTSExecutor":
        return self

    def __exit__(self, exc_type, exc, traceback_object) -> None:
        self.close()
