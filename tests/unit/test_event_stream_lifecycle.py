"""Deterministic callback/queue races; no timing sleeps or daemon-only assertions."""
from __future__ import annotations

import threading

import pytest

from wetrain.core.event_stream import CallbackSubscriber, EventStream, QueueSubscriber
from wetrain.core.events import Event


def event(step):
    return Event(kind='test', message='test', step=step)


@pytest.mark.parametrize('operation', ['unsubscribe', 'stop'])
def test_full_queue_shutdown_allows_callback_to_reenter_publish(operation):
    stream = EventStream(max_queue_size=1)
    entered, release, published, done = (threading.Event() for _ in range(4))
    received = []

    def callback(item):
        received.append(item.step)
        entered.set()
        assert release.wait(3)
        stream.publish(event(99))
        published.set()

    subscriber = CallbackSubscriber(callback)
    stream.subscribe(subscriber)
    worker = stream._threads[id(subscriber)]
    queue = stream._queues[id(subscriber)]
    cancelled = stream._cancellations[id(subscriber)]
    stream.publish(event(1))
    assert entered.wait(3)
    stream.publish(event(2))
    assert queue.full()

    def shutdown():
        if operation == 'unsubscribe':
            stream.unsubscribe(subscriber)
        else:
            stream.stop()
        done.set()

    closer = threading.Thread(target=shutdown, daemon=True)
    try:
        closer.start()
        assert cancelled.wait(3)  # Cancellation is installed before callback reentry.
        release.set()
        assert published.wait(3)
        assert done.wait(3)
        worker.join(timeout=3)
        closer.join(timeout=3)
        assert not worker.is_alive() and not closer.is_alive()
        assert received == [1]  # Queued callbacks are cancelled, not drained.
    finally:
        release.set()
        stream.stop()


@pytest.mark.parametrize('operation', ['unsubscribe', 'stop'])
def test_callback_can_cancel_itself(operation):
    stream = EventStream(max_queue_size=1)
    completed = threading.Event()
    errors = []

    def callback(item):
        try:
            if operation == 'unsubscribe':
                stream.unsubscribe(subscriber)
            else:
                stream.stop()
        except Exception as exc:
            errors.append(exc)
        finally:
            completed.set()

    subscriber = CallbackSubscriber(callback)
    stream.subscribe(subscriber)
    worker = stream._threads[id(subscriber)]
    stream.publish(event(1))
    assert completed.wait(3)
    worker.join(timeout=3)
    assert not errors
    assert not worker.is_alive()
    stream.stop()


def test_stop_start_uses_fresh_queue_and_retains_subscriptions():
    stream = EventStream(max_queue_size=1)
    subscriber = QueueSubscriber()
    stream.subscribe(subscriber)
    old_queue = stream._queues[id(subscriber)]
    old_worker = stream._threads[id(subscriber)]
    stream.stop()
    assert not old_worker.is_alive()
    assert stream.subscriber_count == 1
    assert stream._queues[id(subscriber)] is not old_queue
    stream.publish(event(2))  # Events published while stopped are not replayed.
    stream.start()
    stream.publish(event(3))
    received = subscriber.get(timeout=3)
    assert received is not None and received.step == 3
    new_worker = stream._threads[id(subscriber)]
    stream.stop()
    assert not new_worker.is_alive()


def test_subscribe_while_stopped_waits_for_start():
    stream = EventStream()
    stream.stop()
    subscriber = QueueSubscriber()
    stream.subscribe(subscriber)
    assert id(subscriber) not in stream._threads
    stream.start()
    stream.publish(event(1))
    assert subscriber.get(timeout=3).step == 1
    worker = stream._threads[id(subscriber)]
    stream.unsubscribe(subscriber)
    stream.unsubscribe(subscriber)  # Idempotent cancellation.
    assert not worker.is_alive()
    stream.stop()
