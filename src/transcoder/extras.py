"""The extras mode: the trailers, featurettes and other bonus material
of a title.

The catalog keeps an extra apart from its title, as a row of its own
keyed by its extraId, and packages it on its own, never inside the
title's package. Its chain is short, with no analyzer and no trickplay:

    <prefix>catalog.extra.queued       catalog -> transcoder
    <prefix>catalog.extra.transcoded   transcoder -> packager

This consumer runs on a thread of its own, in a consumer group of its own
(`transcoder-extras`): the item loop takes one message at a time, so a
feature's encode, hours on a CPU, would otherwise hold every trailer up
behind it. The price is up to two encodes at once per pod, one item and
one extra (NVENC sessions, or CPU cores).

Per message, as the item loop does it (worker.run_worker):
  1. The extraId from the envelope, a lower-case UUID. Malformed -> warn,
     commit, skip.
  2. `GET /api/analyze/extras/{id}`. Unknown or removed (404) -> log,
     commit, skip: no step write, no event. A catalog that cannot answer
     (katalog.Unavailable) -> log, leave uncommitted, wait, read the
     message again. One that keeps answering a plain 500 is waited on for
     worker.CATALOG_ERROR_SECONDS in all, then the extra's step is failed.
     What became of an extra (done, not_applicable, failed) is sent until
     the catalog takes it (katalog.Unrecorded), and the message stays
     uncommitted until then; nothing else is redone for it.
  3. The guard on the extra's state. Past its transcode (`transcoded`,
     `packaging`, `ready`), nothing runs: a redelivered or duplicate
     trigger passes the chain on (catalog.extra.transcoded again, so a
     packager that missed it recovers). A retry does the same while the
     extra is `transcoded`, and is only acked once the packager has it.
     `missing`
     (the scanner found the file gone) has nothing to encode; the state
     stays the scanner's to change.
  4. The item encode path (`worker._process_one`), with the extras'
     settings: plan with EXTRA_LADDER, write the handoff (the unchanged
     renditions.json contract) into the extra's inbox, and report the
     step to `PUT /api/analyze/extras/{id}/steps/transcode`. The inbox
     is the one the record names on the v2 library layout,
     `library.inboxDir` = `<work root>/inbox/extra-<extraId>/`, and
     `_inbox/extra-<extraId>/` on the legacy one (`worker.handoff_inbox`;
     a v2 record that names no usable inbox fails the step). No
     VIDEO_TYPES gate: an extra is a video by the catalog's word.
  5. On done / not_applicable: produce catalog.extra.transcoded, and
     commit once the broker has taken it. While it does not, the message
     stays uncommitted and comes again, and only the event is sent. On
     failed: commit, no event; the catalog's retry sends the trigger again.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import structlog

from . import apart, reasons
from .ffmpeg import EncodeSettings
from .kafka import (
    Undelivered,
    build_consumer,
    build_extra_event,
    build_producer,
    hand_on,
    is_retry,
    parse_envelope,
    parse_extra_id,
    produce_event,
    rewind,
)
from .katalog import WAITS_AWAY, ClaimedExtra, KatalogClient, Unavailable, Unrecorded, Waits
from .storage import StorageFailed
from .worker import (
    CATALOG_PAUSE_SECONDS,
    EVENT_SOURCE,
    NEXT_STEP,
    POLL_TIMEOUT_SECONDS,
    InboxError,
    StorageWaits,
    _process_one,
    _unplaced,
    handoff_inbox,
    storage_of,
    waited_out,
    waiting_details,
)

log = structlog.get_logger(__name__)

# An extra's states past its transcode: the handoff is in its inbox, the
# packager has taken it, or it plays. The catalog moves the state on from
# `transcoded` when the packager starts, so all three are finished here —
# and a run now would clear the inbox under the packager's feet.
FINISHED_STATES = frozenset({"transcoded", "packaging", "ready"})

# The one of them in which no packager has taken the extra yet.
WAITING_STATE = "transcoded"

# The scanner's state for an extra whose file is gone. The catalog queues
# the extra again if the file comes back.
MISSING_STATE = "missing"

# The transcoded event's status: the package step waits for its worker.
QUEUED = "queued"


def extra_inbox_name(extra_id: str) -> str:
    """An extra's inbox is named `extra-<extraId>` on both layouts. The
    prefix keeps an extra's handoff apart from every item's and tells the
    two apart at a glance."""
    return f"extra-{extra_id}"


def extra_inbox_dir(packages_root: Path, extra_id: str) -> Path:
    """An extra's handoff directory on the legacy layout, beside the
    items' `_inbox/<itemId>/`: `_inbox/extra-<extraId>/`."""
    return packages_root / "_inbox" / extra_inbox_name(extra_id)


class ExtraSteps:
    """An extra's transcode step, written the way `_process_one` writes an
    item's (worker.StepWriter): `PUT /api/analyze/extras/{id}/steps/transcode`."""

    def __init__(self, client: KatalogClient) -> None:
        self._client = client

    def upsert_step(
        self, extra_id: str, status: str, /, *, error: str | None = None,
        details: str | None = None, reason_code: str | None = None,
    ) -> None:
        reasons.check(status, reason_code)
        self._client.upsert_extra_step(extra_id, status, error=error, details=details,
                                       reason_code=reason_code)


def run_extras_worker(
    client: KatalogClient,
    packages_root: Path,
    kafka_brokers: str,
    kafka_group_id: str,
    consume_topic: str,
    produce_topic: str,
    security_protocol: str,
    settings: EncodeSettings,
    stop: threading.Event,
) -> None:
    """Blocking consume loop for the extras, the twin of the item loop:
    one message at a time, the offset committed only once the extra is
    handled (its transcoded event taken by the broker), and committed on
    a failure too, so that one bad extra never loops. Exits when `stop`
    is set."""
    consumer = build_consumer(kafka_brokers, kafka_group_id, consume_topic, security_protocol)
    producer = build_producer(kafka_brokers, security_protocol)
    # As in the item loop: what a message is still owed, event or record.
    owed: dict[tuple[int, int, bytes], Callable[[], None]] = {}
    errored: dict[tuple[int, int, bytes], float] = {}
    waits = StorageWaits()
    try:
        while not stop.is_set():
            msg = consumer.poll(POLL_TIMEOUT_SECONDS)
            if msg is None:
                continue
            if msg.error():
                log.warning("transcoder.extra.consume.error", error=str(msg.error()))
                continue

            raw = msg.value()
            extra_id = parse_extra_id(raw)
            if extra_id is None:
                log.warning(
                    "transcoder.extra.malformed",
                    partition=msg.partition(),
                    offset=msg.offset(),
                )
                consumer.commit(message=msg)
                continue

            place = (msg.partition(), msg.offset(), raw)
            if place not in owed and (away := waits.gone(place)) is not None:
                log.warning("transcoder.extra.storage.away", extra_id=extra_id, why=away)
                waits.done(place)
                owed[place] = partial(client.upsert_extra_step, extra_id, "pending",
                                      details=f"waits_for={WAITS_AWAY}")
            if place not in owed and (still := waits.still(place)) is not None:
                why = waits.unreadable(place, still)
                if why is None:
                    # As in the item loop: no run until the storage gives the file.
                    log.warning("transcoder.extra.storage.waiting", extra_id=extra_id,
                                reason=still)
                    client.upsert_extra_step(extra_id, "in_progress",
                                             details=waiting_details(still))
                    rewind(consumer, msg)
                    stop.wait(CATALOG_PAUSE_SECONDS)
                    continue
                log.error("transcoder.extra.storage.given_up", extra_id=extra_id, reason=why)
                owed[place] = partial(client.upsert_extra_step, extra_id, "failed", error=why,
                                      reason_code=why.reason_code)
            try:
                try:
                    if place in owed:
                        owed[place]()
                    else:
                        _handle_extra(
                            extra_id=extra_id,
                            envelope=parse_envelope(raw),
                            client=client,
                            producer=producer,
                            produce_topic=produce_topic,
                            packages_root=packages_root,
                            settings=settings,
                            stop=stop,
                        )
                except Undelivered:
                    raise
                except (Unavailable, Unrecorded) as e:
                    if not waited_out(errored, place, e):
                        raise
                    log.error("transcoder.extra.catalog.given_up", extra_id=extra_id,
                              reason=e.reason)
                    owed[place] = partial(client.upsert_extra_step, extra_id, "failed",
                                          error=f"catalog: {e.reason}",
                                          reason_code=reasons.OTHER)
                    owed[place]()
                except Exception as e:
                    # A catalog that refused the read, or a bug in this loop:
                    # the encode path reports its own errors on the step.
                    log.exception(
                        "transcoder.extra.process_unexpected",
                        extra_id=extra_id,
                        error=str(e)[:300],
                    )
                    owed[place] = partial(client.upsert_extra_step, extra_id, "failed",
                                          error=f"worker bug: {e}"[:500],
                                          reason_code=reasons.OTHER)
                    owed[place]()
            except Undelivered as e:
                log.error("transcoder.extra.handover.undelivered", extra_id=extra_id,
                          step=NEXT_STEP, reason=e.reason, tries=e.tries)
                owed[place] = e.again
                rewind(consumer, msg)
                continue
            except StorageFailed as e:
                why = waits.for_good(place, e)
                if why is not None:
                    log.error("transcoder.extra.storage.given_up", extra_id=extra_id, reason=why)
                    owed[place] = partial(client.upsert_extra_step, extra_id, "failed", error=why,
                                          reason_code=why.reason_code)
                    rewind(consumer, msg)
                    continue
                log.error("transcoder.extra.storage.waiting", extra_id=extra_id, reason=e.reason)
                client.upsert_extra_step(extra_id, "in_progress",
                                         details=waiting_details(e.reason))
                rewind(consumer, msg)
                stop.wait(CATALOG_PAUSE_SECONDS)
                continue
            except apart.Died as e:
                why = waits.died(place, e)
                if why is not None:
                    log.error("transcoder.extra.run.given_up", extra_id=extra_id, reason=why)
                    owed[place] = partial(client.upsert_extra_step, extra_id, "failed",
                                          error=why, reason_code=why.reason_code)
                else:
                    log.error("transcoder.extra.run.died", extra_id=extra_id, reason=e.reason)
                    stop.wait(CATALOG_PAUSE_SECONDS)
                rewind(consumer, msg)
                continue
            except Unavailable as e:
                log.error("transcoder.extra.catalog.unavailable", extra_id=extra_id,
                          reason=e.reason)
                rewind(consumer, msg)
                stop.wait(CATALOG_PAUSE_SECONDS)
                continue
            except Unrecorded as e:
                log.error("transcoder.extra.catalog.unrecorded", extra_id=extra_id,
                          reason=e.reason)
                owed.setdefault(place, e.again)
                rewind(consumer, msg)
                stop.wait(CATALOG_PAUSE_SECONDS)
                continue

            owed.pop(place, None)
            errored.pop(place, None)
            waits.done(place)
            consumer.commit(message=msg)
    finally:
        try:
            producer.flush(5)
        except Exception:
            log.warning("transcoder.extra.producer.flush_failed_on_shutdown")
        consumer.close()
        log.info("transcoder.extra.consumer.closed")


def _handle_extra(
    extra_id: str,
    envelope: dict[str, Any],
    client: KatalogClient,
    producer: object,
    produce_topic: str,
    packages_root: Path,
    settings: EncodeSettings,
    stop: threading.Event | None = None,
) -> None:
    """Resolve, guard and encode one extra. Produces catalog.extra.transcoded
    on a terminal success, and for a redelivered trigger of an extra past
    its transcode; nothing for an extra that is gone or missing, for a
    failure, or for a retry of an extra the packager has taken. The caller
    commits, except on Undelivered, Unavailable and Unrecorded."""
    stop = stop or threading.Event()
    retry = is_retry(envelope)
    try:
        extra = client.get_extra(extra_id)
    except Waits as e:
        log.warning("transcoder.extra.storage_waits", extra_id=extra_id, reason=e.reason)
        return
    if extra is None:
        log.info("transcoder.extra.unresolved", extra_id=extra_id, retry=retry)
        return
    if extra.removed:
        log.info("transcoder.extra.removed_skip", extra_id=extra_id)
        return
    if extra.state == MISSING_STATE:
        log.info("transcoder.extra.missing_skip", extra_id=extra_id, path=extra.path)
        return
    if extra.state in FINISHED_STATES:
        if retry and extra.state != WAITING_STATE:
            # The catalog took a slow run for dead and sent the trigger
            # again, the run finished since and the packager has the extra.
            # While it still waits, the event goes again below: the run may
            # not have got it to the broker before a restart.
            log.info("transcoder.extra.retry.already_finished", extra_id=extra_id,
                     state=extra.state)
            return
        # A redelivery (a crash between the step write and the commit) or
        # a duplicate: no second encode, but the packager may never have
        # seen the transcoded event, so it goes again.
        log.info("transcoder.extra.already_done", extra_id=extra_id, state=extra.state)
        _emit_transcoded(producer, produce_topic, extra, envelope, stop)
        return

    steps = ExtraSteps(client)
    if extra.fault is not None:
        _unplaced(steps, extra.id, *extra.fault)
        return
    try:
        inbox = handoff_inbox(extra.library, extra_inbox_name(extra.id),
                              extra_inbox_dir(packages_root, extra.id))
        of = storage_of(extra.library, inbox)
    except InboxError as e:
        # A v2 record whose inbox this worker will not write: no encode,
        # no event, and the step says why.
        log.warning("transcoder.extra.inbox_refused", extra_id=extra.id, error=str(e))
        steps.upsert_step(extra.id, "failed", error=str(e)[:500], reason_code=reasons.OTHER)
        return
    try:
        advanced = (_process_one(extra, steps, inbox, settings) if of is None
                    else apart.process(of, extra, steps, inbox, settings))
    except apart.Waiting as e:
        steps.upsert_step(extra.id, "pending", details=f"waits_for={e.reason}")
        return
    except Unrecorded as e:
        if e.failure:
            raise
        # The run succeeded: the event follows the record of its result.
        raise e.followed_by(
            partial(_emit_transcoded, producer, produce_topic, extra, envelope, stop)
        ) from e
    if advanced:
        _emit_transcoded(producer, produce_topic, extra, envelope, stop)


def _emit_transcoded(
    producer: object,
    produce_topic: str,
    extra: ClaimedExtra,
    envelope: dict[str, Any],
    stop: threading.Event,
) -> None:
    """Produce catalog.extra.transcoded for `extra`, keyed by its id. The
    record names the parent and the kind; the trigger's are the fallback.
    Raises Undelivered (kafka.hand_on)."""
    parent_id = extra.parent_id or _text(envelope.get("parentId"))
    value = build_extra_event(
        extra.id,
        parent_id=parent_id,
        kind=extra.kind or _text(envelope.get("kind")),
        step=NEXT_STEP,
        status=QUEUED,
        source=EVENT_SOURCE,
    )

    def send() -> None:
        produce_event(producer, produce_topic, extra.id, value, stop)  # type: ignore[arg-type]
        log.info(
            "transcoder.extra.event.produced",
            extra_id=extra.id,
            parent_id=parent_id,
            topic=produce_topic,
            step=NEXT_STEP,
        )

    hand_on(send)


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
