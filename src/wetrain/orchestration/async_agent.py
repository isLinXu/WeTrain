from __future__ import annotations

import copy
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

from ..agents.base import _decide_with_goal, _observe_with_goal
from ..core.goal import Goal
from ..core.graph import Graph
from ..core.state import TrainingState


@dataclass(slots=True)
class AsyncAgentConfig:
    """Configuration for background agent observe/decide execution."""

    enabled: bool = True
    decision_interval: int = 1
    max_pending_states: int = 1
    max_pending_decisions: int = 64
    drain_on_shutdown: bool = True
    max_staleness: int | None = None
    """Drop async outcomes whose ``observed_step`` lags the current step by more
    than this many steps. ``None`` disables only this age limit. Missing/mismatched
    timeline IDs and observations from a future step are always rejected."""


@dataclass(slots=True)
class AsyncAgentTask:
    step: int
    state: TrainingState
    graph: Graph
    timeline_id: str
    goal: Goal | None = None


@dataclass(slots=True)
class AsyncAgentOutcome:
    agent: Any
    agent_name: str
    observed_step: int
    latency_seconds: float
    decision: Any | None = None
    phase: str | None = None
    exception: str | None = None
    timeline_id: str | None = None


@dataclass(slots=True)
class AsyncAgentSubmission:
    """Outcome of submitting a state snapshot to the async worker."""

    accepted: bool
    dropped_state: bool = False


@dataclass(slots=True)
class AsyncAgentStats:
    """Backpressure counters for the async worker queues."""

    submitted_states: int = 0
    dropped_states: int = 0
    produced_outcomes: int = 0
    dropped_outcomes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted_states": self.submitted_states,
            "dropped_states": self.dropped_states,
            "produced_outcomes": self.produced_outcomes,
            "dropped_outcomes": self.dropped_outcomes,
            "state_drop_ratio": self._ratio(self.dropped_states, self.submitted_states),
            "outcome_drop_ratio": self._ratio(self.dropped_outcomes, self.produced_outcomes),
        }

    @staticmethod
    def _ratio(dropped: int, total: int) -> float:
        return float(dropped) / float(total) if total > 0 else 0.0


class AsyncAgentWorker:
    """Runs agent observation and decision-making without mutating runtime state."""

    def __init__(self, agents: list[Any], config: AsyncAgentConfig) -> None:
        self.agents = agents
        self.config = config
        self._tasks: queue.Queue[AsyncAgentTask | None] = queue.Queue(maxsize=max(1, config.max_pending_states))
        self._outcomes: queue.Queue[AsyncAgentOutcome] = queue.Queue(maxsize=max(1, config.max_pending_decisions))
        self._locks = {id(agent): threading.RLock() for agent in agents}
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()
        self._processing = threading.Event()
        self._stats_lock = threading.Lock()
        self._stats = AsyncAgentStats()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="wetrain-async-agent-worker", daemon=True)
        self._thread.start()

    def submit(
        self,
        graph: Graph,
        state: TrainingState,
        *,
        goal: Goal | None = None,
    ) -> AsyncAgentSubmission:
        snapshot = copy.deepcopy(state)
        task = AsyncAgentTask(
            step=snapshot.step,
            graph=_clone_graph(graph),
            state=snapshot,
            timeline_id=snapshot.timeline_id,
            goal=copy.deepcopy(goal),
        )
        try:
            self._tasks.put_nowait(task)
            self._record_submission(accepted=True, dropped_state=False)
            return AsyncAgentSubmission(accepted=True, dropped_state=False)
        except queue.Full:
            dropped_state = False
            try:
                self._tasks.get_nowait()
                self._tasks.task_done()
                dropped_state = True
            except queue.Empty:
                pass
            try:
                self._tasks.put_nowait(task)
                self._record_submission(accepted=True, dropped_state=dropped_state)
                return AsyncAgentSubmission(accepted=True, dropped_state=dropped_state)
            except queue.Full:
                self._record_submission(accepted=False, dropped_state=dropped_state)
                return AsyncAgentSubmission(accepted=False, dropped_state=dropped_state)

    def stats(self) -> AsyncAgentStats:
        with self._stats_lock:
            return AsyncAgentStats(
                submitted_states=self._stats.submitted_states,
                dropped_states=self._stats.dropped_states,
                produced_outcomes=self._stats.produced_outcomes,
                dropped_outcomes=self._stats.dropped_outcomes,
            )

    def _record_submission(self, *, accepted: bool, dropped_state: bool) -> None:
        with self._stats_lock:
            if accepted:
                self._stats.submitted_states += 1
            if dropped_state:
                self._stats.dropped_states += 1

    def drain(self) -> list[AsyncAgentOutcome]:
        outcomes: list[AsyncAgentOutcome] = []
        while True:
            try:
                outcomes.append(self._outcomes.get_nowait())
            except queue.Empty:
                return outcomes

    def lock_for(self, agent: Any) -> threading.RLock:
        return self._locks[id(agent)]

    def checkpoint_safe(self) -> bool:
        """Whether no worker task or unapplied outcome makes Agent state ambiguous."""
        with self._tasks.all_tasks_done:
            pending_tasks = self._tasks.unfinished_tasks > 0
        return not pending_tasks and self._outcomes.empty()

    def stop(self, *, wait: bool = True) -> None:
        if self._stopped.is_set():
            return
        self._stopped.set()
        if wait:
            self._request_stop_for_drain()
        else:
            self._request_stop_nowait()
        if wait and self._thread is not None:
            self._thread.join()

    def _request_stop_for_drain(self) -> None:
        if self._processing.is_set():
            self._request_stop_nowait()
            return
        try:
            self._tasks.put(None, timeout=1.0)
        except queue.Full:
            self._request_stop_nowait()

    def _request_stop_nowait(self) -> None:
        try:
            self._tasks.put_nowait(None)
        except queue.Full:
            try:
                self._tasks.get_nowait()
                self._tasks.task_done()
            except queue.Empty:
                pass
            try:
                self._tasks.put_nowait(None)
            except queue.Full:
                pass

    def _run(self) -> None:
        from .agent_shared import AgentSnapshot, SharedAgentBus

        while True:
            task = self._tasks.get()
            if task is None:
                self._tasks.task_done()
                return
            self._processing.set()
            try:
                bus = SharedAgentBus()
                bus.begin_step(task.step)
                ready = []
                # Complete observe and publication for every agent before any decide.
                for agent in self.agents:
                    try:
                        with self.lock_for(agent):
                            suggestions = task.state.diagnostics.get("memory_suggestions")
                            receive_memory = getattr(agent, "receive_memory_suggestions", None)
                            if isinstance(suggestions, list) and callable(receive_memory):
                                receive_memory(suggestions)
                            _observe_with_goal(agent, task.state, task.goal)
                            publish = getattr(agent, "publish_shared", None)
                            snapshots = publish(task.state) if callable(publish) else None
                            for snapshot in snapshots or []:
                                bus.publish(snapshot)
                        ready.append(agent)
                    except Exception as exc:  # noqa: BLE001
                        self._put_outcome(AsyncAgentOutcome(
                            agent=agent, agent_name=str(getattr(agent, "name", type(agent).__name__)),
                            observed_step=task.step, latency_seconds=0.0,
                            timeline_id=task.timeline_id,
                            phase="observe", exception=repr(exc),
                        ))
                # Retain system-owned budget/halt snapshots captured at submission.
                for topic, publishers in task.state.diagnostics.get("agent_shared", {}).items():
                    if topic not in {"governance", "halt_intent", "memory_prior"}:
                        continue
                    for name, snapshot in publishers.items():
                        bus.publish(AgentSnapshot.from_payload(
                            agent_name=name, topic=topic, step=task.step, payload=snapshot["payload"],
                        ))
                task.state.diagnostics["agent_shared"] = bus.view()
                for agent in ready:
                    started = time.perf_counter()
                    try:
                        with self.lock_for(agent):
                            receive = getattr(agent, "receive_shared_state", None)
                            if callable(receive):
                                receive(bus.as_readonly())
                            decision = _decide_with_goal(agent, task.graph, task.state, task.goal)
                    except Exception as exc:  # noqa: BLE001
                        self._put_outcome(
                            AsyncAgentOutcome(
                                agent=agent,
                                agent_name=str(getattr(agent, "name", agent.__class__.__name__)),
                                observed_step=task.step,
                                timeline_id=task.timeline_id,
                                latency_seconds=time.perf_counter() - started,
                                phase="decide",
                                exception=repr(exc),
                            )
                        )
                        continue
                    if decision is None:
                        continue
                    self._put_outcome(
                        AsyncAgentOutcome(
                            agent=agent,
                            agent_name=str(getattr(agent, "name", agent.__class__.__name__)),
                            observed_step=task.step,
                            timeline_id=task.timeline_id,
                            latency_seconds=time.perf_counter() - started,
                            decision=decision,
                        )
                    )
            finally:
                self._processing.clear()
                self._tasks.task_done()

    def _put_outcome(self, outcome: AsyncAgentOutcome) -> None:
        evicted = False
        try:
            self._outcomes.put_nowait(outcome)
        except queue.Full:
            try:
                self._outcomes.get_nowait()
                evicted = True
            except queue.Empty:
                pass
            try:
                self._outcomes.put_nowait(outcome)
            except queue.Full:
                # The new outcome itself is lost; count it as a drop.
                self._record_outcome(dropped_extra=1)
                return
        self._record_outcome(dropped_extra=1 if evicted else 0)

    def _record_outcome(self, *, dropped_extra: int) -> None:
        with self._stats_lock:
            self._stats.produced_outcomes += 1
            self._stats.dropped_outcomes += dropped_extra


def _clone_graph(graph: Graph) -> Graph:
    return graph.clone()
