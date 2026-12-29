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

import errno
import json
import os
import socket
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from confluent_kafka import KafkaError, KafkaException, TopicPartition
from structlog.testing import capture_logs

from transcoder import extras, kafka, storage, worker
from transcoder.decision import Fields, FieldsVerification
from transcoder.ffmpeg import EncodeSettings, RungResult
from transcoder.katalog import KatalogClient

# The run itself, which the loops' tests put a recorder in the place of.
PROCESS_ONE = worker._process_one

ITEM = "7a1c0de0-0000-4000-8000-000000000001"
EXTRA = "1b5c2a8e-0000-4000-8000-0000000000e1"
OTHER = "9f9f9f9f-0000-4000-8000-000000000009"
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
    the signal comes during the next wait; `on_wait` is told how many waits
    there have been."""

    def __init__(self, clock: Clock) -> None:
        super().__init__()
        self.clock = clock
        self.waited: list[float] = []
        self.in_pause = False
        self.on_wait: Callable[[int], None] = lambda _waits: None

    def wait(self, timeout: float | None = None) -> bool:
        self.waited.append(timeout)
        self.clock.now += timeout
        self.on_wait(len(self.waited))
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


def failing(how: int | str | Exception) -> httpx.Response:
    """A call that fails: with a status, with a 200 nothing can be read from
    (a str, its body), or with an error on the way."""
    if isinstance(how, Exception):
        raise how
    if isinstance(how, str):
        return httpx.Response(200, text=how)
    return httpx.Response(how)


class Catalog:
    """Any item and any extra, and the transcode step as the worker reports
    it: the catalog moves an extra to `transcoded`, and an item's package
    step to pending, on done."""

    def __init__(self) -> None:
        self.steps: dict[str, dict[str, str]] = {}
        self.states: dict[str, str] = {}
        self.reads = 0
        self.writes: list[str] = []
        self.loses_writes = False
        # What every call meets while set (see failing), the token's
        # endpoint apart, which has its own.
        self.down: int | str | Exception | None = None
        self.token_down: int | Exception | None = None
        # The same for the next reads of a step list only, one each.
        self.steps_answers: list[int | str | Exception] = []
        # What every read of one title meets, by its id; and the titles
        # reported failed.
        self.errors: dict[str, int] = {}
        self.failed: list[str] = []
        # What the next writes meet, one each; they record nothing.
        self.write_answers: list[int | Exception] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/token":
            if self.token_down is not None:
                return failing(self.token_down)
            return httpx.Response(200, json={"access_token": "t", "expires_in": 300})
        if self.down is not None:
            return failing(self.down)
        _, _api, _analyze, kind, work_id, *rest = path.split("/")
        steps = self.steps.setdefault(work_id, {"transcode": "pending"})
        if request.method == "GET":
            self.reads += 1
            if work_id in self.errors:
                return failing(self.errors[work_id])
            if rest == ["steps"]:
                if self.steps_answers:
                    return failing(self.steps_answers.pop(0))
                return httpx.Response(200, json={"itemId": work_id, "steps": steps})
            if kind == "items":
                return httpx.Response(200, json={"id": work_id, "type": "movie",
                                                 "path": "/media/clip.mkv"})
            return httpx.Response(200, json={"parentId": ITEM, "kind": "trailer",
                                             "path": "/media/trailer.mov",
                                             "state": self.states.get(work_id, "queued")})
        if self.write_answers:
            return failing(self.write_answers.pop(0))
        if rest == ["fail"]:
            self.failed.append(work_id)
            return httpx.Response(200, json={})
        status = json.loads(request.content)["status"]
        self.writes.append(status)
        if status == "failed":
            self.failed.append(work_id)
        if self.loses_writes:
            return httpx.Response(500)
        steps["transcode"] = status
        if status == "done":
            steps["package"] = "pending"
            self.states[work_id] = "transcoded"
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
        # What a run reports, as _process_one would: done, or failed.
        self.outcome = "done"
        self.clock = Clock()
        monkeypatch.setattr(kafka, "time", SimpleNamespace(monotonic=self.clock.monotonic))

        def encode(work, steps, _inbox, _settings) -> bool:
            self.encodes.append(work.id)
            self.on_encode()
            steps.upsert_step(work.id, self.outcome,
                              reason_code="complete" if self.outcome == "done" else "other")
            return self.outcome != "failed"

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
    # The catalog is gone by the time the message comes again: this process
    # knows what it has made.
    broker = loop.broker(*[refused()] * ROUND)
    seek = broker.seek

    def seek_and_lose_the_catalog(to: TopicPartition) -> None:
        loop.catalog.down = 503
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


def test_another_message_at_an_owed_offset_is_run_for_itself(loop: Loop) -> None:
    # The broker refuses, and comes back without its log: another title's
    # message sits at the same partition and offset.
    broker = loop.broker(*[refused()] * ROUND)
    seek = broker.seek
    key = "itemId" if loop.kind == "item" else "extraId"

    def seek_into_a_new_log(to: TopicPartition) -> None:
        seek(to)
        broker.messages = [Message({**loop.trigger(), key: OTHER}, 0)]

    broker.seek = seek_into_a_new_log
    loop.run(broker)
    assert loop.encodes == [loop.id, OTHER]
    assert broker.did("taken", "commit") == [("taken", OTHER), ("commit", 0)]
    assert OTHER.encode() in broker.sends[-1] and loop.id.encode() not in broker.sends[-1]


# ----------------------------------------------- the catalog cannot answer
def waiting(loop: Loop, reason: str) -> dict:
    """The one line of a message left for a catalog that cannot answer."""
    event = ("transcoder.catalog.unavailable" if loop.kind == "item"
             else "transcoder.extra.catalog.unavailable")
    return {"event": event, "log_level": "error", loop.id_field: loop.id, "reason": reason}


@pytest.mark.parametrize(("part", "failure", "reason"), [
    ("down", 503, "http 503"),
    ("down", 500, "http 500"),
    ("down", httpx.ConnectError("refused"), "ConnectError"),
    ("down", httpx.ReadTimeout("slow"), "ReadTimeout"),
    ("token_down", 502, "http 502"),
    ("token_down", httpx.ConnectTimeout("slow"), "ConnectTimeout"),
], ids=["503", "500", "refused", "timeout", "token-502", "token-timeout"])
def test_a_message_the_catalog_cannot_answer_for_waits_uncommitted(
    loop: Loop, part: str, failure: int | Exception, reason: str,
) -> None:
    setattr(loop.catalog, part, failure)
    broker = loop.broker()

    def back_after_two(waits: int) -> None:
        if waits == 2:
            setattr(loop.catalog, part, None)

    broker.stop.on_wait = back_after_two
    logs = loop.run(broker)
    assert broker.did("taken", "commit", "seek") == [
        ("seek", 0), ("seek", 0), ("taken", loop.id), ("commit", 0)]
    assert broker.stop.waited == [30, 30]
    assert loop.undelivered(logs) == [waiting(loop, reason)] * 2
    assert loop.encodes == [loop.id]
    assert loop.catalog.writes == ["done"]


def test_after_a_restart_an_unreachable_catalog_does_not_lose_the_handover(loop: Loop) -> None:
    first = loop.broker(refused())
    first.stop.in_pause = True
    loop.run(first)
    # A new process meets a catalog that answers 503, and is stopped.
    loop.catalog.down = 503
    second = loop.broker()
    second.stop.in_pause = True
    loop.run(second)
    assert second.did("taken", "commit") == []
    assert second.stop.waited == [30]
    loop.catalog.down = None
    third = loop.broker()
    loop.run(third)
    assert third.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]
    assert loop.encodes == [loop.id]


def test_a_read_the_catalog_refuses_is_not_waited_for(loop: Loop) -> None:
    # Such a 4xx is no outage: the title is failed and the message done with.
    loop.catalog.errors[loop.id] = 400
    broker = loop.broker()
    broker.stop.in_pause = True  # a wait would end the loop, not repeat it
    loop.run(broker)
    assert broker.did("commit", "seek") == [("commit", 0)]
    assert broker.stop.waited == []
    assert loop.encodes == []
    assert loop.catalog.failed == [loop.id]


def tries(answer: object) -> int:
    """The requests one call makes: a 401 is asked again with a new token."""
    return 2 if answer == 401 else 1


@pytest.mark.parametrize("failure", [
    502, httpx.ConnectError("refused"), "<html>starting</html>", 401, 403, 408, 429,
], ids=["502", "refused", "unreadable", "401", "403", "408", "429"])
def test_a_step_list_that_cannot_be_read_does_not_encode_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: int | str | Exception,
) -> None:
    loop = Loop("item", monkeypatch, tmp_path)
    first = loop.broker(refused())
    first.stop.in_pause = True
    loop.run(first)
    loop.catalog.steps_answers = [failure] * tries(failure)
    second = loop.broker()
    loop.run(second)
    assert loop.encodes == [loop.id]
    assert loop.catalog.writes == ["done"]
    assert second.did("seek", "taken", "commit") == [
        ("seek", 0), ("taken", loop.id), ("commit", 0)]


@pytest.mark.parametrize(("part", "failure"), [
    ("down", 502), ("down", 503), ("down", 504),
    ("down", httpx.ConnectError("refused")), ("down", httpx.ReadTimeout("slow")),
    ("token_down", 500), ("token_down", 403), ("token_down", httpx.ConnectTimeout("slow")),
    ("down", 401), ("down", 403), ("down", 408), ("down", 429),
], ids=["502", "503", "504", "refused", "timeout", "token-500", "token-403", "token-timeout",
        "401", "403", "408", "429"])
def test_an_outage_is_waited_out_however_long(
    loop: Loop, part: str, failure: int | Exception,
) -> None:
    setattr(loop.catalog, part, failure)
    broker = loop.broker()
    broker.stop.on_wait = lambda waits: setattr(loop.catalog, part, None) if waits == 25 else None
    loop.run(broker)
    assert broker.stop.waited == [30] * 25
    assert broker.did("commit") == [("commit", 0)]
    assert loop.encodes == [loop.id]
    assert loop.catalog.failed == []


def given_up(loop: Loop, reason: str) -> dict:
    event = ("transcoder.catalog.given_up" if loop.kind == "item"
             else "transcoder.extra.catalog.given_up")
    return {"event": event, "log_level": "error", loop.id_field: loop.id, "reason": reason}


def test_a_title_the_catalog_keeps_erroring_on_fails_and_the_next_goes_on(loop: Loop) -> None:
    loop.catalog.errors[loop.id] = 500
    key = "itemId" if loop.kind == "item" else "extraId"
    broker = Broker([loop.trigger(), {**loop.trigger(), key: OTHER}], Stop(loop.clock), [])
    # A wait without end stops the loop instead, and fails below.
    broker.stop.on_wait = lambda waits: broker.stop.set() if waits > 40 else None
    logs = loop.run(broker)
    # Five minutes of waits, and no more.
    assert broker.stop.waited == [30] * 10
    assert broker.did("taken", "commit") == [("commit", 0), ("taken", OTHER), ("commit", 1)]
    assert loop.catalog.failed == [loop.id]
    assert loop.encodes == [OTHER]
    assert loop.undelivered(logs) == [waiting(loop, "http 500")] * 10 + [
        given_up(loop, "http 500")]


def test_an_outage_in_between_does_not_count_against_the_five_minutes(loop: Loop) -> None:
    loop.catalog.errors[loop.id] = 500
    broker = loop.broker()

    def outage_after_five(waits: int) -> None:
        if waits == 5:
            loop.catalog.down = 503
        if waits == 20:
            loop.catalog.down = None
        if waits > 40:
            broker.stop.set()

    broker.stop.on_wait = outage_after_five
    loop.run(broker)
    # 10 waits for the 500, 15 for the outage.
    assert broker.stop.waited == [30] * 25
    assert loop.catalog.failed == [loop.id]
    assert broker.did("commit") == [("commit", 0)]


@pytest.mark.parametrize("failure", [500, "<html>starting</html>"], ids=["500", "unreadable"])
def test_a_step_list_that_keeps_failing_fails_the_title_and_keeps_its_encode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: int | str,
) -> None:
    loop = Loop("item", monkeypatch, tmp_path)
    made = worker._inbox_dir(tmp_path, ITEM) / "prepared.mkv"
    made.parent.mkdir(parents=True)
    made.write_bytes(b"an earlier run's encode")
    loop.catalog.steps_answers = [failure] * 11
    broker = loop.broker()
    loop.run(broker)
    assert broker.stop.waited == [30] * 10
    assert loop.encodes == []
    assert loop.catalog.failed == [ITEM]
    assert broker.did("commit") == [("commit", 0)]
    assert made.read_bytes() == b"an earlier run's encode"


# ------------------------------------------- what the catalog has not taken
def guarded(broker: Broker) -> Broker:
    """A wait without end stops the loop instead, and the test fails."""
    broker.stop.on_wait = lambda waits: broker.stop.set() if waits > 60 else None
    return broker


@pytest.mark.parametrize("answer", [
    500, 502, 401, 429, 400, httpx.ConnectError("refused"),
], ids=["500", "502", "401", "429", "400", "refused"])
def test_a_title_is_committed_only_once_its_failure_is_recorded(
    loop: Loop, answer: int | Exception,
) -> None:
    loop.catalog.errors[loop.id] = 500
    loop.catalog.write_answers = [answer] * (25 * tries(answer))
    key = "itemId" if loop.kind == "item" else "extraId"
    broker = guarded(Broker([loop.trigger(), {**loop.trigger(), key: OTHER}],
                            Stop(loop.clock), []))
    loop.run(broker)
    # Ten waits for the reads, then one for every time the record was not
    # taken, past five minutes: it is never given up.
    assert broker.stop.waited == [30] * 35
    assert loop.catalog.failed == [loop.id]
    assert broker.did("taken", "commit") == [("commit", 0), ("taken", OTHER), ("commit", 1)]
    assert loop.encodes == [OTHER]
    # Nothing is read again for it meanwhile: eleven reads of the one title,
    # and the other's record (and an item's step list).
    assert loop.catalog.reads == 11 + (2 if loop.kind == "item" else 1)


def test_a_failed_run_whose_record_is_not_taken_is_not_run_again(loop: Loop) -> None:
    loop.outcome = "failed"
    loop.catalog.write_answers = [500] * 15
    broker = guarded(loop.broker())
    loop.run(broker)
    assert broker.stop.waited == [30] * 15
    assert loop.encodes == [loop.id]
    assert loop.catalog.failed == [loop.id]
    assert broker.did("taken", "commit") == [("commit", 0)]


def test_a_refused_reads_failure_is_recorded_before_the_commit(loop: Loop) -> None:
    loop.catalog.errors[loop.id] = 400
    loop.catalog.write_answers = [503] * 3
    broker = guarded(loop.broker())
    loop.run(broker)
    assert broker.stop.waited == [30] * 3
    assert loop.catalog.failed == [loop.id]
    assert broker.did("commit") == [("commit", 0)]


def test_a_failure_of_a_title_the_catalog_does_not_know_is_done_with(loop: Loop) -> None:
    loop.outcome = "failed"
    loop.catalog.write_answers = [404]
    broker = guarded(loop.broker())
    loop.run(broker)
    assert broker.stop.waited == []
    assert broker.did("commit") == [("commit", 0)]


@pytest.mark.parametrize("answer", [
    502, 401, 403, 408, 429, httpx.ConnectError("refused"),
], ids=["502", "401", "403", "408", "429", "refused"])
def test_a_result_the_catalog_has_not_taken_is_sent_again_and_nothing_else(
    loop: Loop, answer: int | Exception,
) -> None:
    loop.catalog.write_answers = [answer] * (25 * tries(answer))
    broker = guarded(loop.broker())
    loop.run(broker)
    assert broker.stop.waited == [30] * 25
    assert loop.encodes == [loop.id]
    assert loop.catalog.writes == ["done"]
    assert loop.catalog.failed == []
    # Handed on only once the result is stored.
    assert broker.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


def test_a_result_answered_500_for_five_minutes_fails_the_title(loop: Loop) -> None:
    loop.catalog.write_answers = [500] * 11
    broker = guarded(loop.broker())
    loop.run(broker)
    assert broker.stop.waited == [30] * 10
    assert loop.encodes == [loop.id]
    assert "done" not in loop.catalog.writes
    assert loop.catalog.failed == [loop.id]
    assert broker.did("taken", "commit") == [("commit", 0)]


WHOLE = Fields(found="progressive", by="pictures", mark="tb", order="tff", order_by="mark",
               frames=1000, progressive=1000)


@pytest.mark.parametrize(("codec", "fields", "stands", "runs", "result", "done"), [
    # Copied woven, with a record of it (fields in both orders, no mark).
    ("hevc", Fields(found="fields", by="pictures", frames=1000, tff=400, bff=600), True, 0,
     "not_applicable", "fields-left"),
    # Encoded and read through; and made again, as its whole title said.
    ("mpeg2video", WHOLE, True, 1, "done", "progressive"),
    ("mpeg2video", WHOLE, False, 2, "done", "deinterlaced-frame"),
], ids=["copy", "encode", "made-again"])
def test_the_record_of_a_source_in_fields_is_sent_again_and_nothing_else(
    loop: Loop, monkeypatch: pytest.MonkeyPatch, codec: str, fields: Fields, stands: bool,
    runs: int, result: str, done: str,
) -> None:
    # The run itself, not the recorder: a result the catalog has not taken is
    # no failed encode, and leaves its handoff where it is.
    monkeypatch.setattr(loop.module, "_process_one", PROCESS_ONE)
    monkeypatch.setattr(worker, "os", SimpleNamespace(path=SimpleNamespace(exists=bool)))
    monkeypatch.setattr(worker, "ffprobe", lambda _p: {
        "video": {"codec_name": codec, "width": 720, "height": 576, "pix_fmt": "yuv420p",
                  "avg_frame_rate": "25/1", "profile": "Main", "field_order": fields.mark},
        "video_index": 0, "audio": [], "subtitles": [], "duration_ms": 60_000})
    monkeypatch.setattr(worker, "read_source_file", lambda _p: SimpleNamespace(
        named_if_unchanged=lambda: {"sizeBytes": 1, "qh1": "qh1:0"}))
    monkeypatch.setattr(worker, "examine_fields", lambda *_a, **_k: fields)
    monkeypatch.setattr(worker, "read_verification", lambda *_a: FieldsVerification(
        ok=stands, why="" if stands else "fields in the title", frames=1500,
        sample_done="progressive"))
    encodes: list[str] = []

    def encode(_args, outputs, *, log_label, cpu_fallback=None, **_kw):
        encodes.append(log_label)
        for out in outputs:
            out.final.parent.mkdir(parents=True, exist_ok=True)
            out.final.write_bytes(b"\0" * 1000)
        return [RungResult(rung=out.rung, path=out.final, size_bytes=1000, width=out.rung.width,
                           height=out.rung.height, decoder="cpu") for out in outputs], 0.1

    monkeypatch.setattr(worker, "run_encode", encode)
    # The heartbeat, then a catalog that is away twice.
    loop.catalog.write_answers = [503] * 3
    broker = guarded(loop.broker())
    loop.run(broker)
    assert broker.stop.waited == [30, 30]
    assert encodes == [loop.id] * runs
    assert loop.catalog.writes == [result] and loop.catalog.failed == []
    [record] = loop.tmp_path.rglob("renditions.json")
    assert json.loads(record.read_text())["scan"]["done"] == done
    assert len(list(record.parent.glob("*.mkv"))) == min(runs, 1)
    assert broker.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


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


# ----------------------------------------- a storage that fails a title's run
def _storage_fails(loop: Loop, times: int, **how) -> None:
    """The next `times` runs of the loop meet a failing storage, the step in
    progress as a run leaves it."""

    def run(work, steps, _inbox, _settings) -> bool:
        loop.encodes.append(work.id)
        if len(loop.encodes) <= times:
            raise storage.StorageFailed("encode: Input/output error", **how)
        steps.upsert_step(work.id, "done", reason_code="complete")
        return True

    loop.monkeypatch.setattr(loop.module, "_process_one", run)


def test_a_title_the_storage_fails_is_waited_for_and_run_again(loop: Loop) -> None:
    _storage_fails(loop, 6)
    broker = guarded(loop.broker())
    loop.run(broker)
    assert loop.encodes == [loop.id] * 7
    assert broker.stop.waited == [30.0] * 6
    # Nothing is committed and no title fails while it waits.
    assert loop.catalog.writes == ["in_progress"] * 6 + ["done"]
    assert broker.did("taken", "commit") == [("taken", loop.id), ("commit", 0)]


def test_no_run_is_made_while_the_storage_does_not_give_the_file(
    loop: Loop, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _storage_fails(loop, 1, reads=Path("/media/clip.mkv"))
    looks = [("still down", 0), ("still down", 0), None]
    monkeypatch.setattr(storage, "look", lambda *_a: looks.pop(0))
    broker = guarded(loop.broker())
    loop.run(broker)
    assert looks == [] and loop.encodes == [loop.id] * 2
    assert broker.stop.waited == [30.0] * 3
    assert loop.catalog.writes == ["in_progress"] * 3 + ["done"]
    assert broker.did("commit") == [("commit", 0)]


def test_a_message_taken_again_starts_its_counts_again(loop: Loop) -> None:
    # Three runs fail and the fourth does it, twice over at one place of the
    # partition (a broker that lost its log gives an offset out again).
    def run(work, _steps, _inbox, _settings) -> bool:
        loop.encodes.append(work.id)
        if len(loop.encodes) % 4:
            raise storage.StorageFailed("encode: Input/output error", moment=True)
        return False  # over, with no step written: the message runs again

    loop.monkeypatch.setattr(loop.module, "_process_one", run)
    broker = guarded(loop.broker(messages=2))
    broker.messages[1] = Message(loop.trigger(), 0)
    loop.run(broker)
    assert "failed" not in loop.catalog.writes and len(loop.encodes) >= 8


def _one_bad_place(monkeypatch: pytest.MonkeyPatch, at: list[int]) -> None:
    """One place of every file, byte at[0], never reads (None: all of it does)."""

    def reads(_path: Path, start: int):
        yield start
        if at[0] is not None and start <= at[0]:
            yield at[0]
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(storage, "_reads", reads)


def test_a_place_that_never_reads_fails_its_title_and_the_next_one_runs(
    loop: Loop, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = loop.tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 4096)
    _one_bad_place(monkeypatch, [2000])

    def run(work, steps, _inbox, _settings) -> bool:
        loop.encodes.append(work.id)
        if len(loop.encodes) == 1:
            storage.judge("encode", f"{os.strerror(errno.EIO)}\n", source)
        steps.upsert_step(work.id, "done", reason_code="complete")
        return True

    monkeypatch.setattr(loop.module, "_process_one", PROCESS_ONE)
    monkeypatch.setattr(worker, "_run_one", run)
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=loop.clock.monotonic))
    broker = guarded(loop.broker(messages=2))
    loop.run(broker)
    # The run, then a look every pause: given up on the first one that is ten
    # minutes after the first look, and nothing run for it in between.
    waits = worker.STUCK_SECONDS // worker.CATALOG_PAUSE_SECONDS + 1
    assert broker.stop.waited == [30.0] * int(waits)
    assert loop.catalog.writes[: int(waits) + 1] == ["in_progress"] * int(waits) + ["failed"]
    assert broker.did("commit") == [("commit", 0), ("commit", 1)]


@pytest.mark.parametrize(("case", "given_up"), [
    ("one place", True),
    ("within ten minutes", False),
    ("fewer than twenty looks", False),
    ("the place moves", False),
    ("it reads once", False),
    ("the first bytes do not come", False),
    ("nothing can be written", False),
])
def test_one_place_is_given_up_only_when_all_else_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, given_up: bool,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 4096)
    at, now = [2000], [0.0]
    _one_bad_place(monkeypatch, at)
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: now[0]))
    if case == "the first bytes do not come":
        monkeypatch.setattr(storage, "head_reads", lambda _path: False)
    if case == "nothing can be written":
        def full(**_kw):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

        monkeypatch.setattr(storage.tempfile, "TemporaryFile", full)
    error = storage.StorageFailed("encode: …", reads=source)
    error.inbox = tmp_path / "inbox" / "item"
    waits, place = worker.StorageWaits(), (0, 0, b"")
    assert waits.for_good(place, error) is None
    looks = 19 if case == "fewer than twenty looks" else 30
    verdict = None
    for look in range(looks):
        now[0] += {"within ten minutes": 10, "fewer than twenty looks": 100}.get(case, 30)
        at[0] = {"the place moves": 2000 + look // 15, "it reads once": None if look == 15
                 else 2000}.get(case, 2000)
        why = waits.still(place)
        if why is not None and (verdict := waits.unreadable(place, why)):
            break
    assert (verdict is not None) is given_up
    if given_up:
        assert verdict == (f"the file can't be read at one place ({os.strerror(errno.EIO)}: "
                           f"{source} at byte 2000); check the disk or replace the file")


def test_the_ten_minutes_start_again_at_another_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 4096)
    at, now = [2000], [0.0]
    _one_bad_place(monkeypatch, at)
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: now[0]))
    error = storage.StorageFailed("encode: …", reads=source)
    error.inbox = tmp_path
    waits, place = worker.StorageWaits(), (0, 0, b"")
    waits.for_good(place, error)
    # 900 s of few looks at one place, then twenty looks in 200 s at another.
    for _ in range(10):
        now[0] += 90
        waits.still(place)
    at[0] = 3000
    for _ in range(worker.STUCK_LOOKS):
        now[0] += 10
        why = waits.still(place)
    assert waits.unreadable(place, why) is None


def test_a_write_that_does_not_come_back_is_no_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    release, said = threading.Event(), []

    def hangs(**_kw):
        release.wait(30)
        raise OSError(errno.EIO, "late")

    monkeypatch.setattr(storage, "LOOK_SECONDS", 0.05)
    monkeypatch.setattr(storage.tempfile, "TemporaryFile", hangs)
    asked = threading.Thread(target=lambda: said.append(storage.takes_write(tmp_path)),
                             daemon=True)
    asked.start()
    asked.join(5)
    held = asked.is_alive()
    release.set()
    assert not held and said == [False]


def test_the_first_bytes_and_a_write_are_asked_of_the_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 100)
    assert storage.head_reads(source)
    assert not storage.head_reads(tmp_path / "gone.mkv")
    # The inbox may not be there yet, or no more; its root must be.
    assert storage.takes_write(tmp_path / "inbox" / "item")
    assert not storage.takes_write(tmp_path / "gone" / "inbox" / "item")
    assert list(tmp_path.iterdir()) == [source]

    def refused(**_kw):
        raise OSError(errno.EACCES, os.strerror(errno.EACCES))

    monkeypatch.setattr(storage.tempfile, "TemporaryFile", refused)
    assert not storage.takes_write(tmp_path)


def test_a_file_that_reads_whole_and_keeps_failing_its_run_fails_its_title(loop: Loop) -> None:
    _storage_fails(loop, 99, moment=True)
    broker = guarded(loop.broker())
    loop.run(broker)
    assert loop.encodes == [loop.id] * worker.STORAGE_MOMENT_RUNS
    assert loop.catalog.writes == ["in_progress"] * 3 + ["failed"]
    assert broker.did("taken", "commit") == [("commit", 0)]
