from __future__ import annotations

import queue
import threading
from typing import Any, Protocol, runtime_checkable

from .events import Event


@runtime_checkable
class EventSubscriber(Protocol):
    """Protocol for consuming events from an EventStream."""

    def on_event(self, event: Event) -> None:
        """Called for each emitted event."""


@runtime_checkable
class TypedEventSubscriber(Protocol):
    """Protocol for consuming events of a specific kind."""

    def on_event(self, event: Event) -> None:
        """Called for each emitted event."""

    @property
    def subscribed_kinds(self) -> set[str] | None:
        """Return the set of event kinds this subscriber cares about.

        Returns None to subscribe to all events, or a set of kind strings
        to filter. An empty set means no events will be delivered.
        """


class EventStream:
    """Publish-subscribe event stream built on top of EventLog.

    Allows external consumers to subscribe to training events in real-time
    without coupling to the training loop internals. Events are delivered
    asynchronously via per-subscriber queues.

    Usage::

        stream = EventStream()
        stream.subscribe(my_subscriber)
        stream.start()

        # During training, events are published:
        stream.publish(Event(kind="step_end", message="...", step=10))

        stream.stop()
    """

    def __init__(self, *, max_queue_size: int = 1024) -> None:
        self._subscribers: list[EventSubscriber] = []
        self._typed_subscribers: list[TypedEventSubscriber] = []
        self._queues: dict[int, queue.Queue[Event | None]] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._cancellations: dict[int, threading.Event] = {}
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._max_queue_size = max_queue_size
        self._published_count: int = 0
        self._dropped_count: int = 0

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers) + len(self._typed_subscribers)

    @property
    def published_count(self) -> int:
        return self._published_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def subscribe(self, subscriber: EventSubscriber | TypedEventSubscriber) -> None:
        """Add a subscriber and start delivery immediately."""
        with self._lock:
            sub_id = id(subscriber)
            if sub_id in self._queues:
                return  # Already subscribed
            q: queue.Queue[Event | None] = queue.Queue(maxsize=self._max_queue_size)
            self._queues[sub_id] = q

            if isinstance(subscriber, TypedEventSubscriber):
                self._typed_subscribers.append(subscriber)
            else:
                self._subscribers.append(subscriber)

            if not self._stopped.is_set():
                self._start_delivery(subscriber, q)

    def unsubscribe(self, subscriber: EventSubscriber | TypedEventSubscriber) -> None:
        """Cancel delivery; queued events are discarded, an active callback may finish."""
        with self._lock:
            sub_id = id(subscriber)
            q = self._queues.pop(sub_id, None)
            cancelled = self._cancellations.pop(sub_id, None)
            if cancelled is not None:
                cancelled.set()
            if isinstance(subscriber, TypedEventSubscriber):
                self._typed_subscribers = [s for s in self._typed_subscribers if id(s) != sub_id]
            else:
                self._subscribers = [s for s in self._subscribers if id(s) != sub_id]
            thread = self._threads.pop(sub_id, None)
        if q is not None:
            self._wake_delivery(q)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    @staticmethod
    def _wake_delivery(q: queue.Queue[Event | None]) -> None:
        # Cancellation is authoritative. A full queue already wakes q.get();
        # only an empty queue needs a sentinel. Never wait for queue capacity.
        try:
            q.put_nowait(None)
        except queue.Full:
            pass

    def publish(self, event: Event) -> None:
        """Publish an event to all subscribers.

        W2 fix: snapshot the queue list under the lock, then put outside
        the lock to avoid holding the lock while potentially blocking on
        a full queue. This prevents deadlocks between publish and subscribe.
        """
        self._published_count += 1
        with self._lock:
            if self._stopped.is_set():
                return
            queues = list(self._queues.values())
        for q in queues:
            try:
                q.put_nowait(event)
            except queue.Full:
                self._dropped_count += 1

    def start(self) -> None:
        """Start delivery threads for all subscribers."""
        with self._lock:
            self._stopped.clear()
            for subscriber in self._subscribers + self._typed_subscribers:
                sub_id = id(subscriber)
                q = self._queues.get(sub_id)
                if q is not None and sub_id not in self._threads:
                    self._start_delivery(subscriber, q)

    def stop(self) -> None:
        """Cancel all deliveries, retaining subscriptions for a later start()."""
        with self._lock:
            self._stopped.set()
            for cancelled in self._cancellations.values():
                cancelled.set()
            queues = list(self._queues.values())
            threads = list(self._threads.values())
            self._threads.clear()
            self._cancellations.clear()
            # A restarted subscription must never reuse a cancelled worker's
            # queue or sentinel, even if its callback is still finishing.
            self._queues = {sub_id: queue.Queue(maxsize=self._max_queue_size) for sub_id in self._queues}
        for q in queues:
            self._wake_delivery(q)
        if threading.current_thread() in threads:
            return  # A callback may stop the stream; do not join callback peers.
        for thread in threads:
            thread.join(timeout=5.0)

    def stats(self) -> dict[str, Any]:
        return {
            "subscriber_count": self.subscriber_count,
            "published_count": self._published_count,
            "dropped_count": self._dropped_count,
        }

    def _start_delivery(self, subscriber: EventSubscriber | TypedEventSubscriber, q: queue.Queue[Event | None]) -> None:
        sub_id = id(subscriber)
        if sub_id in self._threads:
            return
        cancelled = threading.Event()
        self._cancellations[sub_id] = cancelled
        thread = threading.Thread(
            target=self._delivery_loop,
            args=(subscriber, q, cancelled),
            name=f"wetrain-event-stream-{sub_id}",
            daemon=True,
        )
        self._threads[sub_id] = thread
        thread.start()

    def _delivery_loop(
        self,
        subscriber: EventSubscriber | TypedEventSubscriber,
        q: queue.Queue[Event | None],
        cancelled: threading.Event,
    ) -> None:
        subscribed_kinds: set[str] | None = None
        if isinstance(subscriber, TypedEventSubscriber):
            # W3 fix: subscribed_kinds now returns None for "all events"
            # and a set (possibly empty) for filtered events.
            # None = subscribe to everything, empty set = subscribe to nothing.
            subscribed_kinds = subscriber.subscribed_kinds

        while not cancelled.is_set():
            event = q.get()
            if event is None or cancelled.is_set():
                return
            try:
                if subscribed_kinds is not None and event.kind not in subscribed_kinds:
                    continue
                subscriber.on_event(event)
            except Exception:  # noqa: BLE001
                pass  # Subscriber errors must not crash the stream


class QueueSubscriber:
    """Simple subscriber that collects events into a thread-safe queue.

    Useful for testing and for consumers that want to pull events
    on their own schedule rather than receiving callbacks.
    """

    def __init__(self, *, kinds: set[str] | None = None, maxsize: int = 0) -> None:
        self._queue: queue.Queue[Event] = queue.Queue(maxsize=maxsize)
        self._kinds = kinds

    @property
    def subscribed_kinds(self) -> set[str] | None:
        """Return subscribed event kinds.

        Returns None when kinds=None (subscribe to everything).
        Returns an empty set when kinds=set() (subscribe to nothing).
        """
        return self._kinds

    def on_event(self, event: Event) -> None:
        if self._kinds and event.kind not in self._kinds:
            return
        self._queue.put(event)

    def get(self, timeout: float | None = None) -> Event | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def collect(self, *, max_items: int = 1000) -> list[Event]:
        events: list[Event] = []
        while len(events) < max_items:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return events


class CallbackSubscriber:
    """Subscriber that invokes a callback function for each event."""

    def __init__(self, callback: Any, *, kinds: set[str] | None = None) -> None:
        self._callback = callback
        self._kinds = kinds

    @property
    def subscribed_kinds(self) -> set[str] | None:
        return self._kinds

    def on_event(self, event: Event) -> None:
        if self._kinds and event.kind not in self._kinds:
            return
        self._callback(event)
