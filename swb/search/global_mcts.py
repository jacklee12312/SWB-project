from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from swb.search.determinization import KnownDeckDeterminizationError
from swb.search.multiprocess_mcts import (
    PPOKnownDeckMCTSRequest,
    PersistentPPOKnownDeckMCTSExecutor,
)
from swb.search.ppo_evaluator import PPOPolicyValueEvaluator


@dataclass(frozen=True)
class _QueuedSearch:
    request: PPOKnownDeckMCTSRequest
    evaluator: PPOPolicyValueEvaluator
    future: Future


class GlobalPPOKnownDeckMCTSService:
    """One asynchronous CPU-tree/GPU-leaf service shared by rollout games.

    Requests using compatible policy architectures and engine contracts are
    coalesced even when they belong to different seed models. Tree leaves are
    routed back to the model that owns each root before results are reassembled.
    """

    def __init__(
        self,
        *,
        process_workers: int,
        start_method: str = "spawn",
        batch_wait_seconds: float = 0.002,
        max_batch_size: int = 64,
    ) -> None:
        if process_workers <= 0:
            raise ValueError("process_workers must be positive")
        if batch_wait_seconds < 0:
            raise ValueError("batch_wait_seconds must be non-negative")
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        self.process_workers = int(process_workers)
        self.start_method = start_method
        self.batch_wait_seconds = float(batch_wait_seconds)
        self.max_batch_size = int(max_batch_size)
        self._queue: queue.Queue[_QueuedSearch | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run,
            name="swb-global-mcts",
            daemon=True,
        )
        self._metrics_lock = threading.Lock()
        self._metrics: dict[str, float] = {
            "submitted_decisions": 0.0,
            "completed_decisions": 0.0,
            "failed_decisions": 0.0,
            "recoverable_rejections": 0.0,
            "executor_resets": 0.0,
            "service_batches": 0.0,
            "roots_in_batches": 0.0,
            "maximum_roots_per_batch": 0.0,
            "models_in_batches": 0.0,
            "maximum_models_per_batch": 0.0,
            "search_seconds": 0.0,
            "simulations": 0.0,
            "evaluator_batches": 0.0,
            "evaluated_leaves": 0.0,
            "maximum_evaluator_batch_size": 0.0,
            "ipc_round_trips": 0.0,
            "tree_template_cache_hits": 0.0,
            "tree_template_cache_misses": 0.0,
            "tree_template_serializations": 0.0,
            "tree_template_payload_bytes": 0.0,
        }
        self._closed = False
        self._thread.start()

    @property
    def metrics(self) -> dict[str, float]:
        with self._metrics_lock:
            return dict(self._metrics)

    def submit(
        self,
        request: PPOKnownDeckMCTSRequest,
        evaluator: PPOPolicyValueEvaluator,
    ) -> Future:
        if self._closed:
            raise RuntimeError("global MCTS service is closed")
        future: Future = Future()
        with self._metrics_lock:
            self._metrics["submitted_decisions"] += 1.0
        self._queue.put(_QueuedSearch(request, evaluator, future))
        return future

    @staticmethod
    def _compatible(left: _QueuedSearch, right: _QueuedSearch) -> bool:
        model_fields = (
            "architecture",
            "input_size",
            "action_size",
            "hidden_size",
            "card_embedding_dim",
            "model_dim",
        )
        return (
            type(left.evaluator.model) is type(right.evaluator.model)
            and all(
                getattr(left.evaluator.model, field, None)
                == getattr(right.evaluator.model, field, None)
                for field in model_fields
            )
            and left.evaluator.flattener.size
            == right.evaluator.flattener.size
            and left.evaluator.flattener.card_slots
            == right.evaluator.flattener.card_slots
            and getattr(left.evaluator.model, "action_size", None)
            == getattr(right.evaluator.model, "action_size", None)
        )

    def _run(self) -> None:
        executor: PersistentPPOKnownDeckMCTSExecutor | None = None
        backlog: deque[_QueuedSearch] = deque()
        stop_requested = False
        try:
            while not stop_requested or backlog:
                if backlog:
                    first = backlog.popleft()
                else:
                    item = self._queue.get()
                    if item is None:
                        break
                    first = item
                batch = [first]
                if backlog:
                    retained: deque[_QueuedSearch] = deque()
                    while backlog:
                        item = backlog.popleft()
                        if (
                            len(batch) < self.max_batch_size
                            and self._compatible(first, item)
                        ):
                            batch.append(item)
                        else:
                            retained.append(item)
                    backlog = retained
                deadline = time.perf_counter() + self.batch_wait_seconds
                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        item = self._queue.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if item is None:
                        stop_requested = True
                        break
                    if self._compatible(first, item):
                        batch.append(item)
                    else:
                        backlog.append(item)

                started = time.perf_counter()
                try:
                    evaluator = first.evaluator
                    template = first.request.env
                    if executor is None:
                        executor = PersistentPPOKnownDeckMCTSExecutor(
                            template,
                            evaluator,
                            process_workers=self.process_workers,
                            start_method=self.start_method,
                        )
                    else:
                        executor.set_evaluator(evaluator)
                    template_metrics_before = (
                        executor.search_template_cache_metrics
                    )
                    results = executor.search_many(tuple(
                        item.request for item in batch
                    ), evaluators=tuple(
                        item.evaluator for item in batch
                    ))
                    template_metrics_after = (
                        executor.search_template_cache_metrics
                    )
                except BaseException as exc:
                    with self._metrics_lock:
                        self._metrics["failed_decisions"] += float(len(batch))
                        if isinstance(exc, KnownDeckDeterminizationError):
                            self._metrics["recoverable_rejections"] += float(
                                len(batch)
                            )
                    for item in batch:
                        item.future.set_exception(exc)
                    # Determinization rejects a root before any command is
                    # sent to the persistent tree workers. The executor is
                    # still healthy and restarting it here turns an expected
                    # policy fallback into seconds of process churn.
                    if (
                        executor is not None
                        and not isinstance(exc, KnownDeckDeterminizationError)
                    ):
                        executor.close()
                        executor = None
                        with self._metrics_lock:
                            self._metrics["executor_resets"] += 1.0
                    continue

                elapsed = time.perf_counter() - started
                for item, result in zip(batch, results):
                    item.future.set_result(result)
                shared = results[0]
                with self._metrics_lock:
                    self._metrics["completed_decisions"] += float(len(batch))
                    self._metrics["service_batches"] += 1.0
                    self._metrics["roots_in_batches"] += float(len(batch))
                    self._metrics["maximum_roots_per_batch"] = max(
                        self._metrics["maximum_roots_per_batch"],
                        float(len(batch)),
                    )
                    model_count = float(len({
                        id(item.evaluator.model) for item in batch
                    }))
                    self._metrics["models_in_batches"] += model_count
                    self._metrics["maximum_models_per_batch"] = max(
                        self._metrics["maximum_models_per_batch"],
                        model_count,
                    )
                    self._metrics["search_seconds"] += elapsed
                    self._metrics["simulations"] += float(sum(
                        result.total_simulations for result in results
                    ))
                    self._metrics["evaluator_batches"] += float(
                        shared.evaluator_batches
                    )
                    self._metrics["evaluated_leaves"] += float(
                        shared.evaluated_leaves
                    )
                    self._metrics["maximum_evaluator_batch_size"] = max(
                        self._metrics["maximum_evaluator_batch_size"],
                        float(shared.maximum_evaluator_batch_size),
                    )
                    self._metrics["ipc_round_trips"] += float(
                        shared.ipc_round_trips
                    )
                    for metric in (
                        "cache_hits",
                        "cache_misses",
                        "serializations",
                        "payload_bytes",
                    ):
                        self._metrics[f"tree_template_{metric}"] += float(
                            template_metrics_after[metric]
                            - template_metrics_before[metric]
                        )
        finally:
            if executor is not None:
                executor.close()
            while backlog:
                item = backlog.popleft()
                if not item.future.done():
                    item.future.set_exception(
                        RuntimeError("global MCTS service closed")
                    )

    def close(self, *, timeout_seconds: float = 30.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout_seconds)
        if self._thread.is_alive():
            raise TimeoutError("global MCTS service did not stop in time")

    def __enter__(self) -> "GlobalPPOKnownDeckMCTSService":
        return self

    def __exit__(self, exc_type, exc, traceback_object) -> None:
        self.close()
