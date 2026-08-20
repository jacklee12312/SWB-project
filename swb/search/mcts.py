from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from swb.engine.environment import ShadowverseEnv
from swb.search.determinization import (
    KnownDeckDeterminizationAudit,
    determinize_known_decks,
)


@dataclass(frozen=True)
class PolicyValueEvaluation:
    """One policy/value estimate from the acting player's perspective."""

    priors: Mapping[int, float]
    value: float
    next_state: Any


@dataclass(frozen=True)
class PolicyValueRequest:
    """One leaf awaiting policy/value evaluation."""

    env: Any
    player: int
    state: Any


class PolicyValueEvaluator(Protocol):
    def initial_state(self) -> Any:
        ...

    def evaluate(
        self,
        env: Any,
        player: int,
        state: Any,
    ) -> PolicyValueEvaluation:
        ...


@dataclass(frozen=True)
class MCTSConfig:
    determinizations: int = 4
    simulations_per_determinization: int = 32
    max_depth: int = 64
    c_puct: float = 1.5
    root_uniform_prior_mix: float = 0.25
    seed: int = 20260816
    verify_public_invariance: bool = True
    leaf_batch_size: int = 1
    tree_workers: int = 1
    reuse_determinized_environment: bool = False

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("determinizations", self.determinizations, 1),
            (
                "simulations_per_determinization",
                self.simulations_per_determinization,
                2,
            ),
            ("max_depth", self.max_depth, 1),
            ("leaf_batch_size", self.leaf_batch_size, 1),
            ("tree_workers", self.tree_workers, 1),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer")
        if not math.isfinite(self.c_puct) or self.c_puct <= 0:
            raise ValueError("c_puct must be a positive finite number")
        if (
            not math.isfinite(self.root_uniform_prior_mix)
            or self.root_uniform_prior_mix < 0
            or self.root_uniform_prior_mix > 1
        ):
            raise ValueError("root_uniform_prior_mix must be between 0 and 1")
        if not isinstance(self.reuse_determinized_environment, bool):
            raise ValueError("reuse_determinized_environment must be a bool")


@dataclass(frozen=True)
class MCTSActionStats:
    action: int
    visits: int
    probability: float
    mean_value: float
    mean_prior: float


@dataclass(frozen=True)
class MCTSResult:
    selected_action: int
    root_player: int
    actions: tuple[MCTSActionStats, ...]
    determinizations: int
    simulations_per_determinization: int
    total_simulations: int
    max_depth: int
    c_puct: float
    root_uniform_prior_mix: float
    seed: int
    elapsed_seconds: float
    leaf_batch_size: int = 1
    tree_workers: int = 1
    reuse_determinized_environment: bool = False
    evaluator_batches: int = 0
    evaluated_leaves: int = 0
    maximum_evaluator_batch_size: int = 0
    workspace_clones: int = 0
    batched_evaluator_used: bool = False
    process_workers: int = 0
    persistent_processes_used: bool = False
    ipc_round_trips: int = 0
    audits: tuple[KnownDeckDeterminizationAudit, ...] = ()

    def visit_policy(self, *, temperature: float = 1.0) -> dict[int, float]:
        """Return a normalized root policy derived from visit counts.

        MCTS is an improvement operator, not an oracle.  Training therefore
        consumes the complete root visit distribution instead of treating the
        selected action as a one-hot label.  The log-space implementation
        keeps low-temperature targets numerically stable.
        """

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("MCTS visit-policy temperature must be positive")
        positive = [row for row in self.actions if row.visits > 0]
        if positive:
            scaled_logs = {
                row.action: math.log(float(row.visits)) / temperature
                for row in positive
            }
            maximum = max(scaled_logs.values())
            weights = {
                action: math.exp(value - maximum)
                for action, value in scaled_logs.items()
            }
        else:
            weights = {
                row.action: max(0.0, float(row.mean_prior))
                for row in self.actions
            }
        total = sum(weights.values())
        if not math.isfinite(total) or total <= 0:
            if not self.actions:
                raise ValueError("MCTS result has no root actions")
            uniform = 1.0 / len(self.actions)
            return {row.action: uniform for row in self.actions}
        return {
            row.action: float(weights.get(row.action, 0.0)) / total
            for row in self.actions
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "selected_action": self.selected_action,
            "root_player": self.root_player,
            "determinizations": self.determinizations,
            "simulations_per_determinization": (
                self.simulations_per_determinization
            ),
            "total_simulations": self.total_simulations,
            "selection_rule": "visit_count",
            "max_depth": self.max_depth,
            "c_puct": self.c_puct,
            "root_uniform_prior_mix": self.root_uniform_prior_mix,
            "seed": self.seed,
            "elapsed_seconds": self.elapsed_seconds,
            "execution": {
                "leaf_batch_size": self.leaf_batch_size,
                "tree_workers": self.tree_workers,
                "reuse_determinized_environment": (
                    self.reuse_determinized_environment
                ),
                "evaluator_batches": self.evaluator_batches,
                "evaluated_leaves": self.evaluated_leaves,
                "maximum_evaluator_batch_size": (
                    self.maximum_evaluator_batch_size
                ),
                "workspace_clones": self.workspace_clones,
                "batched_evaluator_used": self.batched_evaluator_used,
                "process_workers": self.process_workers,
                "persistent_processes_used": (
                    self.persistent_processes_used
                ),
                "ipc_round_trips": self.ipc_round_trips,
            },
            "actions": [asdict(action) for action in self.actions],
            "determinization_audits": [asdict(audit) for audit in self.audits],
        }


@dataclass
class _Node:
    prior: float
    evaluator_state: Any
    player: int | None = None
    visits: int = 0
    value_sum: float = 0.0
    expanded: bool = False
    virtual_visits: int = 0
    next_evaluator_state: Any = None
    children: dict[int, "_Node"] = field(default_factory=dict)

    @property
    def mean_value(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / self.visits


@dataclass(frozen=True)
class _WorldActionStats:
    visits: int
    value_sum: float
    prior: float


def _legal_actions(mask: Sequence[bool]) -> tuple[int, ...]:
    return tuple(index for index, allowed in enumerate(mask) if bool(allowed))


def _normalized_priors(
    legal_actions: Sequence[int],
    raw_priors: Mapping[int, float],
    *,
    uniform_mix: float = 0.0,
) -> dict[int, float]:
    priors = {
        action: max(0.0, float(raw_priors.get(action, 0.0)))
        for action in legal_actions
    }
    total = sum(value for value in priors.values() if math.isfinite(value))
    if not math.isfinite(total) or total <= 0:
        uniform = 1.0 / len(legal_actions)
        normalized = {action: uniform for action in legal_actions}
    else:
        normalized = {
            action: (value / total if math.isfinite(value) else 0.0)
            for action, value in priors.items()
        }
    if uniform_mix <= 0:
        return normalized
    uniform = 1.0 / len(legal_actions)
    return {
        action: (1.0 - uniform_mix) * value + uniform_mix * uniform
        for action, value in normalized.items()
    }


def _root_value(
    evaluation: PolicyValueEvaluation,
    *,
    evaluated_player: int,
    root_player: int,
) -> float:
    value = float(evaluation.value)
    if not math.isfinite(value):
        raise ValueError("policy/value evaluator returned a non-finite value")
    value = max(-1.0, min(1.0, value))
    return value if evaluated_player == root_player else -value


def _terminal_value(env: Any, root_player: int) -> float:
    winner = env.winner
    if winner is None:
        return 0.0
    return 1.0 if int(winner) == root_player else -1.0


def _expand(
    node: _Node,
    env: Any,
    evaluator: PolicyValueEvaluator,
    *,
    root_player: int,
    uniform_prior_mix: float = 0.0,
    legal_actions_override: Sequence[int] | None = None,
) -> float:
    player = int(env.decision_player)
    if node.player is None:
        node.player = player
    elif node.player != player:
        raise RuntimeError("MCTS node decision player changed within one world")
    legal = (
        tuple(int(action) for action in legal_actions_override)
        if legal_actions_override is not None
        else _legal_actions(env.action_mask())
    )
    if not legal:
        return 0.0
    evaluation = evaluator.evaluate(env, player, node.evaluator_state)
    priors = _normalized_priors(
        legal,
        evaluation.priors,
        uniform_mix=uniform_prior_mix,
    )
    node.next_evaluator_state = evaluation.next_state
    node.children = {
        action: _Node(
            prior=priors[action],
            evaluator_state=evaluation.next_state,
        )
        for action in legal
    }
    node.expanded = True
    return _root_value(
        evaluation,
        evaluated_player=player,
        root_player=root_player,
    )


def _select_child(
    node: _Node,
    *,
    root_player: int,
    c_puct: float,
) -> tuple[int, _Node]:
    if node.player is None or not node.children:
        raise RuntimeError("cannot select from an unexpanded MCTS node")
    unvisited = [
        (action, child)
        for action, child in node.children.items()
        if child.visits + child.virtual_visits == 0
    ]
    if unvisited:
        # A confidently wrong policy can otherwise assign a useful action a
        # near-zero prior and prevent a small offline search from ever testing
        # it.  Visit every legal branch once before trusting PUCT statistics.
        return max(unvisited, key=lambda item: (item[1].prior, -item[0]))
    sign = 1.0 if node.player == root_player else -1.0
    scale = math.sqrt(max(1, node.visits + node.virtual_visits))

    def score(item: tuple[int, _Node]) -> tuple[float, float, int]:
        action, child = item
        exploitation = sign * child.mean_value
        exploration = (
            c_puct
            * child.prior
            * scale
            / (1 + child.visits + child.virtual_visits)
        )
        return (exploitation + exploration, child.prior, -action)

    return max(node.children.items(), key=score)


def run_mcts(
    env: Any,
    *,
    root_player: int,
    evaluator: PolicyValueEvaluator,
    evaluator_state: Any,
    simulations: int,
    max_depth: int,
    c_puct: float,
    root_uniform_prior_mix: float = 0.0,
    root_legal_actions: Sequence[int] | None = None,
    reuse_environment: bool = False,
) -> dict[int, _WorldActionStats]:
    """Run one perfect-information tree on an already sampled world."""

    if simulations < 2:
        raise ValueError("simulations must be >= 2")
    if env.decision_player != root_player:
        raise ValueError("root_player must own the current decision")
    root = _Node(prior=1.0, evaluator_state=evaluator_state, player=root_player)
    work_env = env if reuse_environment else env.clone()
    root_snapshot = work_env.snapshot()

    for _ in range(simulations):
        work_env.restore(root_snapshot)
        node = root
        path = [node]
        depth = 0
        while (
            node.expanded
            and node.children
            and not work_env.terminated
            and not work_env.truncated
            and depth < max_depth
        ):
            action, child = _select_child(
                node,
                root_player=root_player,
                c_puct=c_puct,
            )
            work_env.step(action)
            node = child
            path.append(node)
            depth += 1

        if work_env.terminated or work_env.truncated:
            value = _terminal_value(work_env, root_player)
        elif depth >= max_depth:
            player = int(work_env.decision_player)
            evaluation = evaluator.evaluate(
                work_env,
                player,
                node.evaluator_state,
            )
            value = _root_value(
                evaluation,
                evaluated_player=player,
                root_player=root_player,
            )
        else:
            value = _expand(
                node,
                work_env,
                evaluator,
                root_player=root_player,
                uniform_prior_mix=(
                    root_uniform_prior_mix if node is root else 0.0
                ),
                legal_actions_override=(
                    root_legal_actions if node is root else None
                ),
            )
        for visited in path:
            visited.visits += 1
            visited.value_sum += value

    return {
        action: _WorldActionStats(
            visits=child.visits,
            value_sum=child.value_sum,
            prior=child.prior,
        )
        for action, child in root.children.items()
    }


@dataclass
class _TreeContext:
    root: _Node
    workspaces: list[Any]
    root_snapshot: Any
    simulations_remaining: int
    root_player: int
    root_legal_actions: tuple[int, ...]


@dataclass(frozen=True)
class _PendingSimulation:
    node: _Node
    path: tuple[_Node, ...]
    env: Any
    player: int | None
    expand: bool
    legal_actions: tuple[int, ...]
    terminal_value: float | None
    uniform_prior_mix: float


@dataclass
class _BatchedSearchMetrics:
    evaluator_batches: int = 0
    evaluated_leaves: int = 0
    maximum_evaluator_batch_size: int = 0
    workspace_clones: int = 0
    batched_evaluator_used: bool = False


def _prepare_simulation(
    context: _TreeContext,
    workspace: Any,
    *,
    max_depth: int,
    c_puct: float,
    root_uniform_prior_mix: float,
) -> _PendingSimulation:
    workspace.restore(context.root_snapshot)
    node = context.root
    path = [node]
    depth = 0
    while (
        node.expanded
        and node.children
        and not workspace.terminated
        and not workspace.truncated
        and depth < max_depth
    ):
        action, child = _select_child(
            node,
            root_player=context.root_player,
            c_puct=c_puct,
        )
        workspace.step(action)
        node = child
        path.append(node)
        depth += 1
    for visited in path:
        visited.virtual_visits += 1

    if workspace.terminated or workspace.truncated:
        return _PendingSimulation(
            node=node,
            path=tuple(path),
            env=workspace,
            player=None,
            expand=False,
            legal_actions=(),
            terminal_value=_terminal_value(workspace, context.root_player),
            uniform_prior_mix=0.0,
        )
    player = int(workspace.decision_player)
    if depth >= max_depth:
        return _PendingSimulation(
            node=node,
            path=tuple(path),
            env=workspace,
            player=player,
            expand=False,
            legal_actions=(),
            terminal_value=None,
            uniform_prior_mix=0.0,
        )
    legal_actions = (
        context.root_legal_actions
        if node is context.root
        else _legal_actions(workspace.action_mask())
    )
    if not legal_actions:
        return _PendingSimulation(
            node=node,
            path=tuple(path),
            env=workspace,
            player=None,
            expand=False,
            legal_actions=(),
            terminal_value=0.0,
            uniform_prior_mix=0.0,
        )
    return _PendingSimulation(
        node=node,
        path=tuple(path),
        env=workspace,
        player=player,
        expand=True,
        legal_actions=legal_actions,
        terminal_value=None,
        uniform_prior_mix=(
            root_uniform_prior_mix if node is context.root else 0.0
        ),
    )


def _prepare_wave(
    context: _TreeContext,
    count: int,
    *,
    max_depth: int,
    c_puct: float,
    root_uniform_prior_mix: float,
) -> list[_PendingSimulation]:
    return [
        _prepare_simulation(
            context,
            context.workspaces[index],
            max_depth=max_depth,
            c_puct=c_puct,
            root_uniform_prior_mix=root_uniform_prior_mix,
        )
        for index in range(count)
    ]


def _evaluate_pending(
    pending: Sequence[_PendingSimulation],
    evaluator: PolicyValueEvaluator,
    metrics: _BatchedSearchMetrics,
) -> list[PolicyValueEvaluation]:
    requests = [
        PolicyValueRequest(
            env=item.env,
            player=int(item.player),
            state=item.node.evaluator_state,
        )
        for item in pending
        if item.terminal_value is None
    ]
    if not requests:
        return []
    metrics.evaluated_leaves += len(requests)
    metrics.maximum_evaluator_batch_size = max(
        metrics.maximum_evaluator_batch_size,
        len(requests),
    )
    batch_method = getattr(evaluator, "evaluate_batch", None)
    if callable(batch_method):
        evaluations = list(batch_method(requests))
        metrics.evaluator_batches += 1
        metrics.batched_evaluator_used = True
    else:
        evaluations = [
            evaluator.evaluate(request.env, request.player, request.state)
            for request in requests
        ]
        metrics.evaluator_batches += len(requests)
    if len(evaluations) != len(requests):
        raise RuntimeError("policy/value batch result count does not match requests")
    return evaluations


def _complete_wave(
    pending: Sequence[_PendingSimulation],
    evaluations: Sequence[PolicyValueEvaluation],
    *,
    root_player: int,
) -> None:
    evaluation_index = 0
    for item in pending:
        if item.terminal_value is not None:
            value = item.terminal_value
        else:
            evaluation = evaluations[evaluation_index]
            evaluation_index += 1
            assert item.player is not None
            if item.expand:
                node = item.node
                if node.player is None:
                    node.player = item.player
                elif node.player != item.player:
                    raise RuntimeError(
                        "MCTS node decision player changed within one world"
                    )
                priors = _normalized_priors(
                    item.legal_actions,
                    evaluation.priors,
                    uniform_mix=item.uniform_prior_mix,
                )
                node.next_evaluator_state = evaluation.next_state
                node.children = {
                    action: _Node(
                        prior=priors[action],
                        evaluator_state=evaluation.next_state,
                    )
                    for action in item.legal_actions
                }
                node.expanded = True
            value = _root_value(
                evaluation,
                evaluated_player=item.player,
                root_player=root_player,
            )
        for visited in item.path:
            visited.virtual_visits -= 1
            if visited.virtual_visits < 0:
                raise RuntimeError("negative MCTS virtual visit count")
            visited.visits += 1
            visited.value_sum += value
    if evaluation_index != len(evaluations):
        raise RuntimeError("unused policy/value batch results")


def _run_batched_worlds(
    worlds: Sequence[Any],
    *,
    root_player: int,
    evaluator: PolicyValueEvaluator,
    evaluator_state: Any,
    simulations: int,
    max_depth: int,
    c_puct: float,
    root_uniform_prior_mix: float,
    root_legal_actions: tuple[int, ...],
    leaf_batch_size: int,
    tree_workers: int,
    reuse_environments: bool,
) -> tuple[list[dict[int, _WorldActionStats]], _BatchedSearchMetrics]:
    metrics = _BatchedSearchMetrics()
    contexts: list[_TreeContext] = []
    for world in worlds:
        first_workspace = world if reuse_environments else world.clone()
        metrics.workspace_clones += int(not reuse_environments)
        workspaces = [first_workspace]
        for _ in range(1, leaf_batch_size):
            workspaces.append(first_workspace.clone())
            metrics.workspace_clones += 1
        contexts.append(
            _TreeContext(
                root=_Node(
                    prior=1.0,
                    evaluator_state=evaluator_state,
                    player=root_player,
                ),
                workspaces=workspaces,
                root_snapshot=first_workspace.snapshot(),
                simulations_remaining=simulations,
                root_player=root_player,
                root_legal_actions=root_legal_actions,
            )
        )

    executor = (
        ThreadPoolExecutor(max_workers=min(tree_workers, len(contexts)))
        if tree_workers > 1 and len(contexts) > 1
        else None
    )
    try:
        while any(context.simulations_remaining > 0 for context in contexts):
            active = [
                context
                for context in contexts
                if context.simulations_remaining > 0
            ]
            counts = [
                1
                if not context.root.expanded
                else min(leaf_batch_size, context.simulations_remaining)
                for context in active
            ]
            if executor is None:
                waves = [
                    _prepare_wave(
                        context,
                        count,
                        max_depth=max_depth,
                        c_puct=c_puct,
                        root_uniform_prior_mix=root_uniform_prior_mix,
                    )
                    for context, count in zip(active, counts)
                ]
            else:
                futures = [
                    executor.submit(
                        _prepare_wave,
                        context,
                        count,
                        max_depth=max_depth,
                        c_puct=c_puct,
                        root_uniform_prior_mix=root_uniform_prior_mix,
                    )
                    for context, count in zip(active, counts)
                ]
                waves = [future.result() for future in futures]
            flat_pending = [item for wave in waves for item in wave]
            evaluations = _evaluate_pending(flat_pending, evaluator, metrics)
            evaluation_offset = 0
            for context, count, wave in zip(active, counts, waves):
                needed = sum(item.terminal_value is None for item in wave)
                _complete_wave(
                    wave,
                    evaluations[evaluation_offset : evaluation_offset + needed],
                    root_player=root_player,
                )
                evaluation_offset += needed
                context.simulations_remaining -= count
            if evaluation_offset != len(evaluations):
                raise RuntimeError("policy/value batch partition mismatch")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    return (
        [
            {
                action: _WorldActionStats(
                    visits=child.visits,
                    value_sum=child.value_sum,
                    prior=child.prior,
                )
                for action, child in context.root.children.items()
            }
            for context in contexts
        ],
        metrics,
    )


def _aggregate_known_deck_result(
    world_results: Sequence[Mapping[int, _WorldActionStats]],
    *,
    root_actions: Sequence[int],
    root_player: int,
    config: MCTSConfig,
    elapsed_seconds: float,
    metrics: _BatchedSearchMetrics,
    audits: Sequence[KnownDeckDeterminizationAudit],
    process_workers: int = 0,
    persistent_processes_used: bool = False,
    ipc_round_trips: int = 0,
) -> MCTSResult:
    aggregate = {
        action: {"visits": 0, "value_sum": 0.0, "prior_sum": 0.0}
        for action in root_actions
    }
    for world_stats in world_results:
        if set(world_stats) != set(root_actions):
            raise RuntimeError("sampled world changed the root action set")
        for action, stats in world_stats.items():
            row = aggregate[action]
            row["visits"] += stats.visits
            row["value_sum"] += stats.value_sum
            row["prior_sum"] += stats.prior

    total_root_visits = sum(int(row["visits"]) for row in aggregate.values())
    actions = tuple(
        MCTSActionStats(
            action=action,
            visits=int(aggregate[action]["visits"]),
            probability=(
                0.0
                if total_root_visits == 0
                else float(aggregate[action]["visits"]) / total_root_visits
            ),
            mean_value=(
                0.0
                if aggregate[action]["visits"] == 0
                else float(aggregate[action]["value_sum"])
                / float(aggregate[action]["visits"])
            ),
            mean_prior=(
                float(aggregate[action]["prior_sum"])
                / config.determinizations
            ),
        )
        for action in sorted(root_actions)
    )
    selected = max(
        actions,
        key=lambda row: (row.visits, row.mean_value, row.mean_prior, -row.action),
    )
    return MCTSResult(
        selected_action=selected.action,
        root_player=root_player,
        actions=actions,
        determinizations=config.determinizations,
        simulations_per_determinization=(
            config.simulations_per_determinization
        ),
        total_simulations=(
            config.determinizations * config.simulations_per_determinization
        ),
        max_depth=config.max_depth,
        c_puct=config.c_puct,
        root_uniform_prior_mix=config.root_uniform_prior_mix,
        seed=config.seed,
        elapsed_seconds=elapsed_seconds,
        leaf_batch_size=config.leaf_batch_size,
        tree_workers=config.tree_workers,
        reuse_determinized_environment=(
            config.reuse_determinized_environment
        ),
        evaluator_batches=metrics.evaluator_batches,
        evaluated_leaves=metrics.evaluated_leaves,
        maximum_evaluator_batch_size=metrics.maximum_evaluator_batch_size,
        workspace_clones=metrics.workspace_clones,
        batched_evaluator_used=metrics.batched_evaluator_used,
        process_workers=process_workers,
        persistent_processes_used=persistent_processes_used,
        ipc_round_trips=ipc_round_trips,
        audits=tuple(audits),
    )


def run_known_deck_mcts(
    env: ShadowverseEnv,
    *,
    root_player: int,
    evaluator: PolicyValueEvaluator,
    evaluator_state: Any | None = None,
    config: MCTSConfig | None = None,
    root_action_mask: Sequence[bool] | None = None,
    opponent_hand_weights: Mapping[int, float] | None = None,
) -> MCTSResult:
    """Aggregate independent exact-deck determinizations at the root."""

    resolved = config or MCTSConfig()
    if env.decision_player != root_player:
        raise ValueError("root_player must own the current decision")
    state = evaluator.initial_state() if evaluator_state is None else evaluator_state
    environment_mask = tuple(bool(value) for value in env.action_mask())
    if root_action_mask is not None:
        if len(root_action_mask) != len(environment_mask):
            raise ValueError("root_action_mask size does not match the environment")
        if any(
            bool(allowed) and not environment_mask[index]
            for index, allowed in enumerate(root_action_mask)
        ):
            raise ValueError("root_action_mask enables an illegal environment action")
        root_actions = _legal_actions(root_action_mask)
    else:
        root_actions = _legal_actions(environment_mask)
    if not root_actions:
        raise ValueError("root has no legal actions")

    started = time.perf_counter()
    audits: list[KnownDeckDeterminizationAudit] = []
    worlds: list[ShadowverseEnv] = []
    for index in range(resolved.determinizations):
        world_seed = resolved.seed + index * 1_000_003
        world, audit = determinize_known_decks(
            env,
            perspective=root_player,
            seed=world_seed,
            verify_public_invariance=resolved.verify_public_invariance,
            opponent_hand_weights=opponent_hand_weights,
        )
        audits.append(audit)
        worlds.append(world)

    optimized_execution = (
        resolved.leaf_batch_size > 1
        or resolved.tree_workers > 1
        or resolved.reuse_determinized_environment
    )
    search_metrics = _BatchedSearchMetrics()
    if optimized_execution:
        world_results, search_metrics = _run_batched_worlds(
            worlds,
            root_player=root_player,
            evaluator=evaluator,
            evaluator_state=state,
            simulations=resolved.simulations_per_determinization,
            max_depth=resolved.max_depth,
            c_puct=resolved.c_puct,
            root_uniform_prior_mix=resolved.root_uniform_prior_mix,
            root_legal_actions=root_actions,
            leaf_batch_size=resolved.leaf_batch_size,
            tree_workers=resolved.tree_workers,
            reuse_environments=resolved.reuse_determinized_environment,
        )
    else:
        world_results = [
            run_mcts(
                world,
                root_player=root_player,
                evaluator=evaluator,
                evaluator_state=state,
                simulations=resolved.simulations_per_determinization,
                max_depth=resolved.max_depth,
                c_puct=resolved.c_puct,
                root_uniform_prior_mix=resolved.root_uniform_prior_mix,
                root_legal_actions=root_actions,
            )
            for world in worlds
        ]
        search_metrics.workspace_clones = len(worlds)

    return _aggregate_known_deck_result(
        world_results,
        root_actions=root_actions,
        root_player=root_player,
        config=resolved,
        elapsed_seconds=time.perf_counter() - started,
        metrics=search_metrics,
        audits=audits,
    )
