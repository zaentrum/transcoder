"""Handing work on: the consumed offset is committed only once the broker
has taken the next event.

Both loops run against a fake broker, which answers each send as a test
says (a delivery report that refuses, a produce() that raises, no report at
all) and hands an uncommitted message out again when the loop seeks back to
it, and the real KatalogClient on a fake catalog that keeps the step it is
told. The encode (`_process_one`) is a recorder. The clock is the test's
own, so the pauses between two tries are read, not waited.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from confluent_kafka import KafkaError, KafkaException, TopicPartition
from structlog.testing import capture_logs

from transcoder import extras, kafka, worker
from transcoder.ffmpeg import EncodeSettings
from transcoder.katalog import KatalogClient

ITEM = "7a1c0de0-0000-4000-8000-000000000001"
EXTRA = "1b5c2a8e-0000-4000-8000-0000000000e1"
BASE = "http://catalog.test"
CONSUMED = "stube.consumed"
PRODUCED = "stube.produced"

# The tries of one round: at once, after 1, 2, 4, 8 and 16 s, then every
# 30 s, and a last one when SEND_SECONDS (300) are up.
ROUND = 15
PAUSES = [1, 2, 4, 8, 16, *[30] * 8, 29]


def refused(code: int = KafkaError.TOPIC_AUTHORIZATION_FAILED) -> KafkaError:
    """A delivery report's error."""
    return KafkaError(code)


class SILENT:
    """No delivery report at all."""


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class Stop(threading.Event):
    """The stop signal, whose waits take the test's time. With `in_pause`,
    the signal comes during the next wait."""

    def __init__(self, clock: Clock) -> None:
        super().__init__()
        self.clock = clock
        self.waited: list[float] = []
        self.in_pause = False

    def wait(self, timeout: float | None = None) -> bool:
        self.waited.append(timeout)
        self.clock.now += timeout
        if self.in_pause:
            self.set()
        return self.is_set()


class Message:
    def __init__(self, value: dict, offset: int) -> None:
        self._value = json.dumps(value).encode()
        self._offset = offset

    def value(self) -> bytes:
        return self._value

    def error(self) -> None:
        return None

    def topic(self) -> str:
        return CONSUMED

    def partition(self) -> int:
        return 0

    def offset(self) -> int:
        return self._offset


class Broker:
    """One consumed partition, with the consumer's position in it, and the
    producer. `answers` are taken one per send; a send after the last one is
    taken. `timeline` is what happened, in order. Sets `stop` once every
    message has been polled, which ends the loop."""

    def __init__(self, events: list[dict], stop: Stop, answers: list[object]) -> None:
        self.messages = [Message(e, i) for i, e in enumerate(events)]
        self.position = 0
        self.stop = stop
        self.answers = list(answers)
        self.sends: list[bytes] = []
        self.timeline: list[tuple[str, object]] = []
        self.reports: list[tuple[Callable, object]] = []
        self.seek_fails = False

    # ------------------------------------------------------------ consumer
    def poll(self, _timeout: float) -> Message | None:
        if self.position >= len(self.messages):
            self.stop.set()
            return None
        self.position += 1
        return self.messages[self.position - 1]

    def seek(self, to: TopicPartition) -> None:
        assert (to.topic, to.partition) == (CONSUMED, 0)
        if self.seek_fails:
            raise KafkaException(refused(KafkaError._STATE))
        self.position = to.offset
        self.timeline.append(("seek", to.offset))

    def commit(self, message: Message) -> None:
        self.timeline.append(("commit", message.offset()))

    def close(self) -> None:
        pass

    # ------------------------------------------------------------ producer
    def produce(self, topic: str, key: bytes, value: bytes, on_delivery: Callable) -> None:
        self.sends.append(value)
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            self.timeline.append(("raised", key.decode()))
            raise answer
        if answer is not SILENT:
            self.reports.append((on_delivery, answer))
            self.timeline.append(("taken" if answer is None else "refused", key.decode()))

    def flush(self, timeout: float) -> int:
        if not self.reports:
            self.stop.clock.now += timeout
        while self.reports:
            on_delivery, error = self.reports.pop(0)
            on_delivery(error, None)
        return 0

    def did(self, *kinds: str) -> list[tuple[str, object]]:
        return [entry for entry in self.timeline if entry[0] in kinds]


class Catalog:
    """An item and an extra, and the transcode step as the worker reports
    it: the catalog moves an extra to `transcoded`, and an item's package
    step to pending, on done."""

    def __init__(self) -> None:
        self.steps: dict[str, str] = {"transcode": "pending"}
        self.state = "queued"
        self.reads = 0
        self.writes: list[str] = []
        self.loses_writes = False
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 300})
        if self.down:
            return httpx.Response(503)
        if request.method == "GET":
            self.reads += 1
            if path == f"/api/analyze/items/{ITEM}/steps":
                return httpx.Response(200, json={"itemId": ITEM, "steps": self.steps})
            if path == f"/api/analyze/items/{ITEM}":
                return httpx.Response(200, json={"id": ITEM, "type": "movie",
                                                 "path": "/media/clip.mkv"})
            return httpx.Response(200, json={"parentId": ITEM, "kind": "trailer",
                                             "path": "/media/trailer.mov", "state": self.state})
        status = json.loads(request.content)["status"]
        self.writes.append(status)
        if self.loses_writes:
            return httpx.Response(500)
        self.steps["transcode"] = status
        if status == "done":
            self.steps["package"] = "pending"
            self.state = "transcoded"
        return httpx.Response(200, json={})


class Loop:
    """One of the two consumer loops, over and over if a test restarts it,
    with one catalog and one count of encodes."""

    def __init__(self, kind: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.kind = kind
        self.module = worker if kind == "item" else extras
        self.id_field = "item_id" if kind == "item" else "extra_id"
        self.id = ITEM if kind == "item" else EXTRA
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.catalog = Catalog()
        self.encodes: list[str] = []
        self.on_encode: Callable[[], None] = lambda: None
        self.clock = Clock()
        monkeypatch.setattr(kafka, "time", SimpleNamespace(monotonic=self.clock.monotonic))

        def encode(work, steps, _inbox, _settings) -> bool:
            self.encodes.append(work.id)
            self.on_encode()
            steps.upsert_step(work.id, "done")
            return True

        monkeypatch.setattr(self.module, "_process_one", encode)

    def trigger(self) -> dict:
        key = "itemId" if self.kind == "item" else "extraId"
        return {"eventId": "e1", key: self.id, "status": "queued", "source": "api"}

    def broker(self, *answers: object, messages: int = 1) -> Broker:
        return Broker([self.trigger()] * messages, Stop(self.clock), list(answers))

    def run(self, broker: Broker) -> list[dict]:
        """Run the loop until the broker stops it; answer what it logged."""
        self.monkeypatch.setattr(self.module, "build_consumer", lambda *a, **k: broker)
        self.monkeypatch.setattr(self.module, "build_producer", lambda *a, **k: broker)
        client = KatalogClient(BASE, f"{BASE}/token", "worker", "not-a-secret")
        client._http = httpx.Client(transport=httpx.MockTransport(self.catalog))
        run = worker.run_worker if self.kind == "item" else extras.run_extras_worker
        with capture_logs() as logs:
            run(client, self.tmp_path, "broker.test:9092", "group", CONSUMED, PRODUCED,
                "PLAINTEXT", EncodeSettings(), broker.stop)
        return logs

    def undelivered(self, logs: list[dict]) -> list[dict]:
        return [e for e in logs if e["log_level"] in ("warning", "error")]

    def line(self, reason: str, tries: int) -> dict:
        """The one line of a hand-over that stayed undelivered: these fields
        and no others, so no path and no address."""
        event = ("transcoder.handover.undelivered" if self.kind == "item"
                 else "transcoder.extra.handover.undelivered")
        return {"event": event, "log_level": "error", self.id_field: self.id, "step": "package",
                "reason": reason, "tries": tries}


@pytest.fixture(params=["item", "extra"])
def loop(request, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Loop:
    return Loop(request.param, monkeypatch, tmp_path)


def test_a_refused_handover_leaves_its_message_uncommitted_and_it_comes_again(
    loop: Loop,
) -> None:
    broker = loop.broker(*[refused()] * ROUND, messages=2)
    logs = loop.run(broker)
    # A whole round refused: no commit, the message again, and only then
    # the next one. Nothing commits past a message that was not handed on.
    assert broker.did("taken", "commit", "seek") == [
        ("seek", 0), ("taken", loop.id), ("commit", 0), ("taken", loop.id), ("commit", 1)]
    assert broker.stop.waited == PAUSES
    assert sum(PAUSES) == kafka.SEND_SECONDS
    assert loop.undelivered(logs) == [loop.line("TOPIC_AUTHORIZATION_FAILED", ROUND)]
    # One encode, one step write: the refusal is not a failure of the work.
    assert loop.encodes == [loop.id]
    assert loop.catalog.writes == ["done"]
    # Every try of the first message, and the one after it, sent one event.
    assert len(set(broker.sends[: ROUND + 1])) == 1


def test_each_round_that_fails_says_so_once(loop: Loop) -> None:
    broker = loop.broker(*[refused(KafkaError._MSG_TIMED_OUT)] * (3 * ROUND))
    logs = loop.run(broker)
    assert loop.undelivered(logs) == [loop.line("_MSG_TIMED_OUT", ROUND)] * 3
    assert broker.did("commit", "seek") == [("seek", 0)] * 3 + [("commit", 0)]
    assert loop.encodes == [loop.id]


@pytest.mark.parametrize("answer", [
    refused(), BufferError("queue full"), KafkaException(refused(KafkaError.MSG_SIZE_TOO_LARGE)),
], ids=["refused", "queue-full", "produce-raises"])
def test_a_try_that_fails_is_made_again(loop: Loop, answer: object) -> None:
    broker = loop.broker(answer, answer)
    logs = loop.run(broker)
    assert broker.stop.waited == [1, 2]
    assert broker.did("taken", "commit", "seek") == [("taken", loop.id), ("commit", 0)]
    assert loop.undelivered(logs) == []
    assert loop.catalog.writes == ["done"]


def test_the_work_is_not_done_again_when_the_catalog_cannot_say_it_is_done(
    loop: Loop,
) -> None:
    # The step write is lost and the catalog is gone by the time the message
    # comes again: this process knows what it has made.
    loop.catalog.loses_writes = True
    broker = loop.broker(*[refused()] * ROUND)
    seek = broker.seek

    def seek_and_lose_the_catalog(to: TopicPartition) -> None:
        loop.catalog.down = True
        seek(to)

    broker.seek = seek_and_lose_the_catalog
    reads = 1 if loop.kind == "extra" else 2
    loop.run(broker)
    assert loop.encodes == [loop.id]
    assert loop.catalog.reads == reads
    assert loop.catalog.writes == ["done"]
    assert broker.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


def test_after_a_restart_the_catalog_says_the_work_is_done(loop: Loop) -> None:
    first = loop.broker(refused())
    first.stop.in_pause = True
    loop.run(first)
    assert first.did("commit") == []
    # A new process: the message was not committed, so it comes again.
    second = loop.broker()
    loop.run(second)
    assert loop.encodes == [loop.id]
    assert loop.catalog.writes == ["done"]
    assert second.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


def test_after_a_restart_a_retry_that_was_not_handed_on_still_is(loop: Loop) -> None:
    # The message is the catalog's retry of a failed run, which is only
    # acked once the packager has the work. Here it never got it.
    plain = loop.trigger
    loop.trigger = lambda: {**plain(), "status": "retry", "source": "retry"}
    first = loop.broker(refused())
    first.stop.in_pause = True
    loop.run(first)
    second = loop.broker()
    loop.run(second)
    assert loop.encodes == [loop.id]
    assert second.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


def test_a_stop_ends_the_pause_between_two_tries(loop: Loop) -> None:
    broker = loop.broker(*[refused()] * ROUND, messages=2)
    broker.stop.in_pause = True
    logs = loop.run(broker)
    assert broker.stop.waited == [1]
    assert broker.did("refused", "taken", "commit") == [("refused", loop.id)]
    assert loop.undelivered(logs) == [loop.line("TOPIC_AUTHORIZATION_FAILED", 1)]


def test_a_stop_ends_the_wait_for_a_report(loop: Loop) -> None:
    broker = loop.broker(SILENT)
    flush = broker.flush
    waits: list[float] = []

    def flush_and_stop(timeout: float) -> int:
        broker.stop.set()
        waits.append(timeout)
        return flush(timeout)

    broker.flush = flush_and_stop
    logs = loop.run(broker)
    # The try in flight has SEND_STOP_SECONDS more, and no other follows.
    # (The last flush is the loop's own, as it shuts down.)
    assert waits[-1] == 5
    assert kafka.SEND_STOP_SECONDS <= sum(waits[:-1]) <= kafka.SEND_STOP_SECONDS + 1
    assert len(broker.sends) == 1
    assert broker.stop.waited == [1]
    assert broker.did("commit") == []
    assert loop.undelivered(logs) == [loop.line("stopped", 1)]


def test_work_finished_as_the_worker_stops_is_still_handed_on(loop: Loop) -> None:
    broker = loop.broker()
    loop.on_encode = broker.stop.set
    loop.run(broker)
    assert broker.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


def test_a_rewind_that_fails_does_not_end_the_loop(loop: Loop) -> None:
    # The partition is another member's by then, which starts at the
    # committed offset.
    broker = loop.broker(*[refused()] * ROUND)
    broker.seek_fails = True
    logs = loop.run(broker)
    assert broker.did("commit", "seek") == []
    assert [e["event"] for e in loop.undelivered(logs)][-1] == "transcoder.consume.rewind_failed"


def test_the_producer_reports_on_every_message_within_a_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}
    monkeypatch.setattr(kafka, "Producer", seen.update)
    kafka.build_producer("broker.test:9092")
    assert seen["message.timeout.ms"] == kafka.SEND_TIMEOUT_MS == 30_000
    assert seen["acks"] == "all"


def test_the_clients_own_callback_reports_a_broker_that_is_not_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real librdkafka producer, on a port nothing listens on.
    monkeypatch.setattr(kafka, "SEND_TIMEOUT_MS", 300)
    monkeypatch.setattr(kafka, "SEND_SECONDS", 0.0)
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        producer = kafka.build_producer(f"127.0.0.1:{held.getsockname()[1]}")
        with pytest.raises(kafka.Undelivered) as raised:
            kafka.produce_event(producer, PRODUCED, ITEM, b"{}", threading.Event())
    assert (raised.value.reason, raised.value.tries) == ("_MSG_TIMED_OUT", 1)
