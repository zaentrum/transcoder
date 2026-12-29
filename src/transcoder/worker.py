"""Kafka event-consumer worker loop.

Same lifecycle contract as packager.worker / analyzer.run_worker:
  * Block on a poll(); exit cleanly on SIGTERM / SIGINT via the stop event.
  * Each message: parse -> resolve item -> (idempotency guard) -> encode
    -> mark transcode step terminal -> produce the next event -> commit.

Per-message work is fully serial inside one worker — a single hevc_nvenc
encode saturates the 3090 we schedule onto (and a CPU encode saturates
the pod's cores), and we commit the consumed offset only after the
encode + step-write + produce all succeed. To scale, add Deployment
replicas (one GPU each) in the same consumer group; do NOT process more
than one message concurrently. All rungs of one item come out of ONE
ffmpeg run (decode once, split per rung).

Crash-safety: the offset is committed ONLY after the transcode step is
written AND the broker has taken the `stube.catalog.item.transcoded`
event (kafka.produce_event). A crash mid-encode therefore reprocesses the
message; that is safe because the katalog (item_id, step) unique index
plus the pre-work `get_steps` guard make the DB writes idempotent.

The handoff (README "Rendition contract") goes to the inbox the item's
worker record names, `library.inboxDir`, once the catalog runs the v2
library layout, and to `{packages_root}/_inbox/<itemId>/` as before on
the legacy one (`handoff_inbox`).

The extras of a title (trailers, featurettes) have a loop of their own
on its own thread (extras.py), which runs the same `_process_one`.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from typing import Protocol

import structlog

from . import apart, mounts, names, reasons, storage
from .decision import (
    INTERLACED_FIELD_ORDERS,
    Fields,
    FieldsVerification,
    Plan,
    SourceError,
    plan_renditions,
)
from .ffmpeg import (
    EncodeSettings,
    PictureTimesMoved,
    TranscodeError,
    build_encode_command,
    cuda_decode_blocker,
    cuda_frame_blocker,
    dovi_metadata_frames,
    examine_fields,
    ffprobe,
    read_verification,
    run_encode,
    sound_first,
    source_packets,
    verify_copy,
)
from .kafka import (
    Undelivered,
    build_consumer,
    build_event,
    build_producer,
    hand_on,
    is_retry,
    parse_envelope,
    parse_item_id,
    produce_event,
    rewind,
)
from .katalog import (
    LIBRARY_CONTRACT,
    WAITS_AWAY,
    ClaimedExtra,
    ClaimedItem,
    KatalogClient,
    LibraryRecord,
    Unavailable,
    Unrecorded,
    Waits,
)
from .lengths import check_of, read_of
from .renditions import RENDITIONS_FILE, build_contract, write_contract
from .sourcefile import read_source_file
from .storage import StorageFailed

log = structlog.get_logger(__name__)

# The step this worker owns, and the step name we stamp on the produced
# event so downstream + the Go hub read the same string.
OWNING_STEP = "transcode"
NEXT_STEP = "package"
EVENT_SOURCE = "transcoder"

# Item types the transcoder handles. Audio / non-video items have no
# video stream to re-encode; we skip them (log + commit, no event).
VIDEO_TYPES = {"movie", "episode"}

# The transcode step's statuses that need no run: `done` (encoded),
# `not_applicable` (the source needs no encode; the packager reads it as
# it is) and `skipped` (final by the catalog's word). The catalog
# retries none of them.
FINISHED_STATUSES = frozenset({"done", "not_applicable", "skipped"})

# Consumer poll timeout — how long poll() blocks before returning None so
# the loop can re-check the stop event.
POLL_TIMEOUT_SECONDS = 1.0

# How long a message waits before it is taken up again: the catalog cannot
# say anything about its work (katalog.Unavailable), or has not taken what
# became of it (katalog.Unrecorded). A stop ends the wait.
CATALOG_PAUSE_SECONDS = 30.0

# How long one message is waited on, in all, for the answers that may be its
# one title's fault (`limited`: a plain 500, to a read or to a result). After
# that the title fails, and the next message goes on once the catalog has
# recorded that. An outage is waited out.
CATALOG_ERROR_SECONDS = 300.0


# Where a title is encoded, and where it is encoded a second time, inside its
# inbox: a packager takes a prepared.mkv in the inbox for a whole handoff, also
# without a contract, so it comes there last, after the contract (_placed).
FIRST_DIR = "first"
AGAIN_DIR = "again"
TOP_FILE = "prepared.mkv"


def _inbox_dir(packages_root: Path, item_id: str) -> Path:
    """Per-item handoff directory the packager reads from on the legacy
    layout (a worker record without `library`). Flat layout under
    `_inbox/` (no category sharding) — the in-flight set is small
    (<= replicas) so directory size never grows."""
    return packages_root / "_inbox" / item_id


class InboxError(ValueError):
    """The worker record carries a `library` block (the v2 layout) that
    names no inbox this worker may write. Nothing is written; the step
    fails with this message."""


def handoff_inbox(library: LibraryRecord | None, name: str, legacy: Path) -> Path:
    """The directory one transcode's handoff goes to; `name` is the
    item's id, or `extra-<extraId>` for an extra.

    Legacy layout (the record has no `library`): `legacy`, the
    `{packages_root}/_inbox/<name>/` of before, exactly.

    v2 layout: the record's `library.inboxDir`, the path the catalog
    decides and its packager reads back. The worker empties that
    directory before it writes, so it takes it only as the contract has
    it: absolute, without `..`, ending in `inbox/<name>` — never a
    folder of the library (a title's `movies/<aa>/<id>` ends in its id
    too) and never another item's inbox. Anything else, and a contract
    other than the one this worker reads, raises InboxError: a v2 record
    never falls back to the legacy inbox, where its packager would not
    look."""
    if library is None:
        return legacy
    if library.contract != LIBRARY_CONTRACT:
        raise InboxError(
            f"worker record: library contract {library.contract!r}, "
            f"this transcoder reads contract {LIBRARY_CONTRACT}"
        )
    if not library.inbox_dir:
        raise InboxError("worker record: the library block names no inboxDir")
    path = Path(library.inbox_dir)
    if not path.is_absolute() or ".." in path.parts or path.parts[-2:] != ("inbox", name):
        raise InboxError(
            f"worker record: library.inboxDir {library.inbox_dir!r} is not "
            f"<work root>/inbox/{name}"
        )
    return path


def storage_of(library: LibraryRecord | None, inbox: Path) -> storage.Storage | None:
    """The storage the title is on, of several (library.storage), which its
    handoff stays on; None with one storage."""
    if library is None or library.storage is None:
        return None
    try:
        of = storage.parse(library.storage)
    except ValueError as e:
        raise InboxError(f"worker record: library.storage {e}") from None
    if not of.holds(inbox):
        raise InboxError(
            f"worker record: library.inboxDir {str(inbox)!r} is not on its storage, {of.root}")
    return of


def _clear_inbox_files(inbox: Path, item_id: str) -> None:
    """Remove every file in the item's inbox dir (stale handoff from a
    prior run — e.g. a prepared.mkv from before the source was replaced,
    or a v2.mkv from a longer ladder), and the encodes' folders in it that a
    crash left (FIRST_DIR, AGAIN_DIR). Best-effort.

    TOP_FILE goes first, and the other files only once it is gone: a packager
    takes it alone for a handoff, so a kill in between must not leave it there
    without its contract. The encodes' folders are no handoff and go either
    way."""
    if not inbox.exists():
        return
    for child in sorted(inbox.iterdir(), key=lambda c: c.name != TOP_FILE):
        try:
            if child.is_file():
                storage.ensure()
                child.unlink()
        except OSError as e:
            log.warning(
                "transcoder.inbox.cleanup_failed",
                item_id=item_id,
                file=str(child),
                error=str(e),
            )
            if child.name == TOP_FILE:
                break
    if inbox.name not in (FIRST_DIR, AGAIN_DIR):
        for folder in (FIRST_DIR, AGAIN_DIR):
            _drop_inbox(inbox / folder, item_id)


def _remove_old_top(inbox: Path) -> None:
    """Before this run puts a contract or a rung into `inbox`, or hands the
    title on: an older run's TOP_FILE is gone. Raises OSError where it stays
    (a storage that holds it busy). Nothing is written then, so that no
    contract ever lies beside a first rung it does not describe."""
    storage.ensure()
    (inbox / TOP_FILE).unlink(missing_ok=True)


def _drop_inbox(inbox: Path, item_id: str) -> None:
    """Remove the item's inbox, files and all, so that no packager takes
    half a handoff, or an older run's, for this one. Best-effort. A storage
    of several is asked for its room first, with the files still there."""
    storage.look_for_room()
    try:
        _clear_inbox_files(inbox, item_id)
        if inbox.exists():
            inbox.rmdir()
    except OSError:
        # Cleanup is best-effort — the next run overwrites anyway.
        pass


def _cap_details(plan: Plan) -> str:
    """The cap's part of a step's details: "rate=12.3Mbps(stream)
    cap=episode-1080:6Mbps over=bitrate", the 2160 bucket with what put
    the source there ("cap=movie-2160(width):14Mbps"), and, after where
    the rate was read, the statistics tags left out as stale
    ("rate=10.0Mbps(size-minus-audio, stale tag:BPS 24.0Mbps)",
    "rate=unknown(stale tag:BPS 9.0Mbps)"); rate=unknown, cap=off, over=-
    as it applies."""
    src, cap = plan.source, plan.cap
    stale = f"stale {', '.join(src.stale_tags)}" if src.stale_tags else ""
    if src.video_bit_rate is not None:
        read = ", ".join(s for s in (src.video_bit_rate_from, stale) if s)
        rate = f"{src.video_bit_rate / 1_000_000:.1f}Mbps({read})"
    else:
        rate = f"unknown({stale})" if stale else "unknown"
    limit = f"{cap.rate_bps / 1_000_000:g}Mbps" if cap.rate_bps else "off"
    bucket = f"{cap.bucket}({cap.bucket_by})" if cap.bucket_by else str(cap.bucket)
    return f"rate={rate} cap={cap.item_type}-{bucket}:{limit} over={cap.over or '-'}"


def _scan_details(plan: Plan) -> str:
    """The fields' part of a step's details, in the words of the contract's
    scan: what the source was found to be, by what, what was done and the
    package's frame rate — "scan=fields:pictures:deinterlaced-frame@25/1",
    "scan=fields:pictures:deinterlaced-field@50/1",
    "scan=telecine:pictures:inverse-telecine@24000/1001",
    "scan=film:pictures:inverse-telecine@25/1" (2:2 field-matched),
    "scan=mixed:pictures:field-matched@30000/1001",
    "scan=progressive:pictures:progressive@25/1" (whole frames, as found),
    "scan=unknown:failed:unexamined@25/1" (nothing read: the safe chain),
    "scan=field-pictures:bitstream:fields-kept@50/1"; "" for a source
    nothing was examined of and that is not marked as fields."""
    f, done = plan.fields, plan.scan_done
    if done == "none" and not f.frames:
        return ""
    encoded = any(r.mode == "encode" for r in plan.rungs)
    frame_rate = plan.frame_rate if encoded else plan.source.frame_rate
    return f"scan={plan.found_word}:{f.by}:{done}@{frame_rate} "


def _bit_rate(raw: object) -> int | None:
    """ffprobe's container bit rate ("8000000", or absent / "N/A")."""
    try:
        value = int(str(raw))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _check_dolby_vision(path: Path, probe: dict, plan: Plan) -> tuple[int, int]:
    """A Dolby Vision 5 source is encoded only when its first frames come
    out of the decoder with their RPU: libplacebo reshapes a frame with
    it, and leaves one without it as it is, in the wrong colours. Returns
    (frames decoded, frames with an RPU); raises SourceError when one of
    them has none (TranscodeError when ffprobe fails)."""
    decoded, with_rpu = dovi_metadata_frames(path, probe.get("video_index"))
    if decoded == 0 or with_rpu < decoded:
        raise SourceError(
            f"Dolby Vision profile {plan.source.dv_profile}: {with_rpu} of the first "
            f"{decoded} decoded frames carry the RPU that libplacebo reshapes them with; "
            "kept the original"
        )
    return decoded, with_rpu


class StepWriter(Protocol):
    """Where `_process_one` reports the transcode step: the catalog client
    for an item (`PUT /api/analyze/items/{id}/steps/transcode`),
    extras.ExtraSteps for an extra (`PUT /api/analyze/extras/{id}/...`)."""

    def upsert_step(
        self, id_: str, status: str, /, *, error: str | None = None,
        details: str | None = None, reason_code: str | None = None,
    ) -> None: ...


class _NoFailureWithoutStore:
    """A run's StepWriter: a failure is recorded only while the store of its
    inbox is there; else the run waits (storage.StoreMissing)."""

    def __init__(self, client: StepWriter, inbox: Path) -> None:
        self._client, self._inbox = client, inbox

    def upsert_step(self, id_: str, status: str, /, **said: str | None) -> None:
        reasons.check(status, said.get("reason_code"))
        if status == "failed":
            storage.raise_if_store_missing(self._inbox)
        self._client.upsert_step(id_, status, **said)


def unusable(answer: str) -> str:
    """Why a name that is no file's here fails a step, in words; no name, no path."""
    if answer == names.MALFORMED:
        return "worker record: a name in it is not a file's name (malformed)"
    return "worker record: a name in it leads out of the volumes this transcoder reads (outside)"


def _unplaced(client: StepWriter, id_: str, answer: str, volume: str) -> None:
    """A record that names a file that can't be opened here: a volume this
    transcoder has not got, or a storage that is away, is waited for (the step
    pending, no failure and no attempt); a name that is none fails the step
    with the reason. Nothing is opened or touched."""
    log.warning("transcoder.item.name_refused", item_id=id_, reason=answer,
                volume=volume or None)
    if answer == names.NOT_MOUNTED:
        client.upsert_step(id_, "pending", details=f"waits_for=not-mounted:{volume}")
    elif answer == names.STORAGE_AWAY:
        client.upsert_step(id_, "pending", details=f"waits_for={WAITS_AWAY}")
    else:
        client.upsert_step(id_, "failed", error=unusable(answer), reason_code=reasons.OTHER)


def _process_one(
    item: ClaimedItem | ClaimedExtra,
    client: StepWriter,
    inbox: Path,
    settings: EncodeSettings,
) -> bool:
    """Run the transcode decision for one item, writing its handoff into
    `inbox` and planning with `settings.ladder`. Returns True when the
    chain should advance (a terminal `done` / `not_applicable`), False on
    a `failed` outcome (the caller then commits but emits no event).

    Heartbeats the transcode step at start (in_progress) and end (the
    appropriate terminal status: done | not_applicable | failed). The
    step rows are the state the Activity monitor reads — kept unchanged
    from the claim-poller version.

    Raises storage.StorageFailed, the step left in progress, where the
    storage failed a read or a write of the run: nothing the run made is
    kept, and its message waits (StorageWaits). So it does where the inbox's
    store is missing (storage.store_missing): no run is made then, and one
    that fails with it gone says nothing about its title."""
    try:
        try:
            storage.raise_if_store_missing(inbox)
            return _run_one(item, _NoFailureWithoutStore(client, inbox), inbox, settings)
        except OSError as e:
            storage.raise_if_storage("transcode", e, reads=Path(item.path), writes=inbox)
            raise
    except StorageFailed as e:
        e.inbox = inbox  # where StorageWaits tries a write
        raise


def _run_one(
    item: ClaimedItem | ClaimedExtra,
    client: StepWriter,
    inbox: Path,
    settings: EncodeSettings,
) -> bool:
    """_process_one."""
    # a record with names: what the disk says of them, before anything is opened
    opened = getattr(item, "opened", ())
    if opened and (found := mounts.check(opened)) is not None:
        _unplaced(client, item.id, found.answer, found.volume)
        return False
    log.info(
        "transcoder.item.start",
        item_id=item.id,
        title=item.title,
        type=item.type,
        path=item.path,
        inbox=str(inbox),
    )

    if not os.path.exists(item.path):
        # A storage that fails the question has not said the file is gone.
        code = reasons.FILE_MISSING
        try:
            os.stat(item.path)
        except OSError as e:
            storage.raise_if_storage("source file", e, reads=Path(item.path))
            code = reasons.unread(item.path)
        # Source file vanished between scan and encode. Don't keep
        # retrying — flag it so an operator can re-scan the library.
        # The chain stops here (no next event).
        msg = f"source file missing: {item.path}"
        log.warning("transcoder.item.missing_file", item_id=item.id, path=item.path)
        client.upsert_step(item.id, "failed", error=msg, reason_code=code)
        return False

    client.upsert_step(item.id, "in_progress")

    t0 = time.monotonic()
    try:
        # The file as it is before anything reads it: the handoff names it.
        source_file = read_source_file(Path(item.path))
    except OSError as e:
        storage.raise_if_storage("source file", e, reads=Path(item.path))
        log.exception("transcoder.source.unreadable", item_id=item.id, error=str(e)[:300])
        client.upsert_step(item.id, "failed", error=f"source file: {e}"[:500],
                           reason_code=reasons.unread(item.path))
        return False
    try:
        probe = ffprobe(Path(item.path))
    except TranscodeError as e:
        log.exception("transcoder.probe.failed", item_id=item.id, error=str(e)[:300])
        client.upsert_step(item.id, "failed", error=f"ffprobe: {e}"[:500],
                           reason_code=e.reason_code)
        return False

    # Fields: every source up to 1088 lines but Dolby Vision is judged by its
    # pictures (idet over a sample, as it is and after fieldmatch:
    # decision.FIELDS_*), its field order the stored record's where the
    # worker record gives one.
    fields = examine_fields(Path(item.path), probe, mark=getattr(item, "field_order", None))
    if fields.frames or fields.mark in INTERLACED_FIELD_ORDERS or fields.by != "mark":
        log.info(
            "transcoder.item.fields",
            item_id=item.id,
            mark=fields.mark or None,
            found=fields.found,
            by=fields.by,
            order=fields.order if fields.order_named else None,
            order_by=fields.order_by if fields.order_named else None,
            order_seen=fields.order_seen,
            frames=fields.frames,
            tff=fields.tff,
            bff=fields.bff,
            progressive=fields.progressive,
            undetermined=fields.undetermined,
            repeated_top=fields.repeated_top,
            repeated_bottom=fields.repeated_bottom,
            matched_combed=fields.matched_combed,
            matched_determined=fields.matched_determined,
            matched_run=fields.matched_run,
            windows={"film": fields.film_windows, "video": fields.video_windows,
                     "whole": fields.whole_windows, "unsure": fields.unsure_windows},
            cadence_blocks=fields.cadence_blocks,
            other_blocks=fields.other_blocks,
            blind_blocks=fields.blind_blocks,
        )
    try:
        plan = _plan(probe, item, settings, fields, settings.deinterlace)
        if plan.source.dovi_reshape:
            rpu_frames, _ = _check_dolby_vision(Path(item.path), probe, plan)
            log.info(
                "transcoder.item.dolby_vision",
                item_id=item.id,
                profile=plan.source.dv_profile,
                to="hdr10",
                rpu_frames=rpu_frames,
                vulkan_device=settings.vulkan.name or None,
                vulkan_loader=settings.vulkan.loader,
            )
        elif plan.source.dovi_base_layer:
            log.info(
                "transcoder.item.dolby_vision",
                item_id=item.id,
                profile=plan.source.dv_profile,
                to="hdr10",
                base_layer=[r.mode for r in plan.rungs],
                dropped="enhancement layer, rpu",
            )
    except SourceError as e:
        # Copied or encoded as it is, the source would play in the wrong
        # colours (Dolby Vision profile 5 on a host without a Vulkan device
        # or without its RPUs, a base layer of compatibility 0, say). Hand
        # nothing off, older runs' handoffs included, and pass nothing on:
        # the title stays unpackaged, so the catalog never retires its
        # original.
        _drop_inbox(inbox, item.id)
        log.warning("transcoder.item.refused", item_id=item.id, error=str(e))
        client.upsert_step(item.id, "failed", error=str(e)[:500], reason_code=e.reason_code)
        return False
    except TranscodeError as e:
        # ffprobe failed on the Dolby Vision check.
        _drop_inbox(inbox, item.id)
        log.exception("transcoder.probe.failed", item_id=item.id, error=str(e)[:300])
        client.upsert_step(item.id, "failed", error=f"ffprobe: {e}"[:500],
                           reason_code=e.reason_code)
        return False
    src = plan.source
    # The cap, as it applied: the video's bit rate and where it was read
    # (the stream, a statistics tag, the size less the audio) with the
    # statistics tags left out as stale, the cap of the item's kind and
    # bucket, and the rule broken, if any.
    log.info(
        "transcoder.item.cap",
        item_id=item.id,
        kind=plan.cap.item_type,
        bucket=plan.cap.bucket,
        bucket_by=plan.cap.bucket_by,
        video_bit_rate=src.video_bit_rate,
        bit_rate_from=src.video_bit_rate_from,
        stale_tags=list(src.stale_tags) or None,
        cap_bps=plan.cap.rate_bps or None,
        size_bytes=src.size_bytes,
        max_bytes=plan.cap.max_bytes or None,
        over=plan.cap.over,
    )
    cap_details = _cap_details(plan)

    def contract(plan: Plan, results: list) -> dict:
        return build_contract(
            item.id, plan, results, settings.encoders,
            duration_ms=int(probe.get("duration_ms") or 0),
            source_start_time=float(probe.get("start_time") or 0.0),
            source_bit_rate=_bit_rate(probe.get("bit_rate")),
            # Fails the run where the file changed while it was encoded.
            made_from=source_file.named_if_unchanged(),
        )

    made: tuple[list, str | None] | None = None
    if plan.all_copy:
        # Nothing to encode (an HEVC source on the default ladder, or a
        # browser-friendly H.264 one without a GPU). The packager will read
        # the original `item.path` directly. We MUST NOT leave a stale
        # handoff from a prior run lying around; clean the _inbox dir.
        _clear_inbox_files(inbox, item.id)
        if plan.needs_verification:
            # Whole frames marked as fields: the copy (the source as it is)
            # is read through first, every frame of it, and made as an
            # encode where it holds fields.
            try:
                plan = _copy_read_through(item, plan, probe)
                plan, made = _made_again(item, inbox, plan, settings, probe, contract)
            except StorageFailed:
                _drop_inbox(inbox, item.id)
                raise
            except (TranscodeError, OSError) as e:
                _drop_inbox(inbox, item.id)
                storage.raise_if_storage("read-through", e, reads=Path(item.path), writes=inbox)
                log.exception("transcoder.read_through.failed", item_id=item.id,
                              error=str(e)[:300])
                client.upsert_step(item.id, "failed", error=str(e)[:500],
                                   reason_code=_run_code(e, item.path))
                return False
    if plan.all_copy:
        try:
            _remove_old_top(inbox)
            if plan.scan_done != "none":
                # A copy that is, or may be, more than whole frames without a
                # mark: marked as fields and whole ("progressive"), HEVC field
                # pictures ("fields-kept"), fields seen and left as they are
                # ("fields-left"), or a source nothing could be told of
                # ("unexamined"). Its record must say so, so the contract goes
                # all the same, every rung a copy of the original.
                write_contract(inbox, contract(plan, []))
        except (TranscodeError, OSError) as e:
            _drop_inbox(inbox, item.id)
            storage.raise_if_storage("handoff", e, reads=Path(item.path), writes=inbox)
            log.exception("transcoder.handoff.failed", item_id=item.id, error=str(e)[:300])
            client.upsert_step(item.id, "failed", error=f"handoff: {e}"[:500],
                               reason_code=_run_code(e, item.path))
            return False
        details = (
            f"skip codec={src.codec} "
            f"res={src.width}x{src.height} "
            f"reason={plan.rungs[0].reason} "
            + _scan_details(plan)
            + cap_details
        )
        client.upsert_step(item.id, "not_applicable", details=details,
                           reason_code=reasons.COPIED)
        log.info(
            "transcoder.item.skipped",
            item_id=item.id,
            title=item.title,
            codec=src.codec,
            reason=plan.rungs[0].reason,
            seconds=round(time.monotonic() - t0, 2),
        )
        # not_applicable is still a terminal success — advance the chain
        # so the packager picks up the passthrough source.
        return True

    # Encode path: one ffmpeg run writes every encoded rung. Its source is
    # decoded by NVDEC into GPU memory when this host does that and the
    # plan lets it (README "GPU decoding"), with today's command, decoding
    # on the CPU, in reserve: a CUDA run that fails is made again on it.
    try:
        if made is None:
            _clear_inbox_files(inbox, item.id)
            first, plan, because = _encode(item, inbox / FIRST_DIR, plan, settings, probe)
            plan, made = _made_again(item, inbox, plan, settings, probe, contract)
            if made is None:
                made = _placed(first, inbox, partial(contract, plan)), because
        results, cpu_because = made
    except StorageFailed:
        _drop_inbox(inbox, item.id)
        raise
    except (TranscodeError, OSError) as e:
        # Drop the inbox dir entirely so the packager doesn't get half a
        # handoff. run_encode already nukes the .partials, but finished
        # rungs and the directory itself might still exist.
        _drop_inbox(inbox, item.id)
        storage.raise_if_storage("encode", e, reads=Path(item.path), writes=inbox)
        log.exception("transcoder.encode.failed", item_id=item.id, error=str(e)[:300])
        client.upsert_step(item.id, "failed", error=str(e)[:500],
                           reason_code=_run_code(e, item.path))
        return False

    seconds = round(time.monotonic() - t0, 2)
    top = plan.rungs[0]
    # Nothing is decoded for a plan of copies (a Dolby Vision 7 source's
    # base layer within its cap).
    encodes = any(r.mode == "encode" for r in plan.rungs)
    if top.encoder == "hevc_nvenc":
        # The cap's bucket, which also picks the source rung's maxrate.
        label = f"nvenc-{plan.cap.bucket}p"
    else:
        label = f"{top.encoder.replace('lib', '')}-{top.height}p"
    ladder = ",".join(f"{r.id}:{r.encoder}:{r.width}x{r.height}" for r in plan.rungs)
    decode = (_decode_details(results[0].decoder if results else "cpu", cpu_because)
              if encodes else "none")
    details = (
        f"profile={label} "
        f"src_codec={src.codec} "
        f"res={src.width}x{src.height} "
        + (f"reshape=dolby_vision_{src.dv_profile}:hdr10 " if src.dovi_reshape else "")
        + (f"base_layer=dolby_vision_{src.dv_profile}:hdr10 " if src.dovi_base_layer else "")
        + (f"maxrate={top.maxrate_bps / 1_000_000:g}Mbps " if top.maxrate_bps else "")
        + _scan_details(plan)
        + f"ladder={ladder} "
        f"kf={plan.keyframes}/{plan.segment_seconds}s "
        f"decode={decode} "
        f"out_mb={round(sum(r.size_bytes for r in results) / 1_000_000, 1)} "
        f"dur_s={seconds} "
        + cap_details
    )
    client.upsert_step(item.id, "done", details=details, reason_code=reasons.COMPLETE)
    log.info(
        "transcoder.item.done",
        item_id=item.id,
        title=item.title,
        profile=label,
        ladder=ladder,
        decode=decode,
        seconds=seconds,
    )
    return True


def _run_code(e: BaseException, source: str) -> str:
    """The reason code of a run over `source` that `e` ended: the file is
    missing where it is gone, else what `e` says."""
    return reasons.FILE_MISSING if reasons.gone(source) else reasons.code_of(e)


def _plan(probe: dict, item: ClaimedItem | ClaimedExtra, settings: EncodeSettings,
          fields: Fields, deinterlace: str) -> Plan:
    """The item's plan under `settings`, for `fields` at `deinterlace`."""
    return plan_renditions(
        probe,
        list(settings.ladder),
        settings.encoders,
        segment_seconds=settings.segment_seconds,
        nvenc_caps_mbps=(settings.maxrate_1080p_mbps, settings.maxrate_2160p_mbps),
        item_type=item.type,
        caps=settings.caps,
        vulkan=settings.vulkan,
        fields=fields,
        deinterlace=deinterlace,
        read_through=settings.read_through,
    )


def _remade(plan: Plan, probe: dict, item: ClaimedItem | ClaimedExtra,
            settings: EncodeSettings) -> Plan:
    """The plan to make again when the whole title did not bear the sample's
    word out (Plan.remade_done): video in the other field order somewhere
    deinterlaced at the frame rate; whole frames by the sample with only the
    frames idet marks combed deinterlaced (as anything of more than
    FIELDMATCH_MAX_BITS that holds whole ones: Fields.spared), and found
    "mixed"; anything else with the field-matched chain (whole frames pass it
    as they are, fields are put back or deinterlaced), never decimated
    ("film" for a 3:2 film). It carries the failed read-through, which keeps what
    the sample said (its word and its finding). `plan` itself where nothing
    is to be made again: the word stood, it needed no read-through, or it is
    a remade plan already (whose word needs none), so a title is made again
    once at most."""
    v, word = plan.verification, plan.remade_done
    if v is None or word is None:
        return plan
    if word == "deinterlaced-frame" and plan.fields.found == "fields":
        remade = _plan(probe, item, settings, plan.fields, "frame")
    else:
        fields = plan.fields
        if v.order and (plan.says_whole or not fields.order_named):
            # The sample named no order, or by what little it saw; the whole
            # title does by its parts in fields.
            fields = replace(fields, order=v.order, order_by="pictures", order_seen=True)
        # What the whole title showed: fields where the sample saw whole
        # frames; a 3:2 film with parts decimate would thin, a film.
        found = {"progressive": "mixed", "fields": "mixed", "telecine": "film"}.get(
            fields.found, fields.found)
        remade = _plan(probe, item, settings, replace(
            fields, found=found, whole=plan.says_whole), plan.deinterlace)
    log.warning("transcoder.item.fields_remade", item_id=item.id, why=v.why,
                sample_done=plan.sample_done, done=remade.scan_done)
    return replace(remade, verification=v)


def _made_again(item: ClaimedItem | ClaimedExtra, inbox: Path, plan: Plan,
                settings: EncodeSettings, probe: dict, contract: Callable[[Plan, list], dict],
                ) -> tuple[Plan, tuple[list, str | None] | None]:
    """A title whose whole said otherwise than the sample, made again, once,
    with the chain that is safe for what it holds: its plan, whose record says
    that chain's word and what the sample said, and its results with why the
    source was decoded on the CPU. `plan` and None where nothing is to be made
    again (_remade).

    It is encoded in a folder of its own, as the first package was, and is put
    into the inbox in its place, its `contract` with it, once it is whole.
    Where that fails, the first one (or the copy) stands, its word its own, and
    its record says why the word is not borne out and that it could not be
    made again."""
    remade = _remade(plan, probe, item, settings)
    if remade is plan:
        return plan, None
    again = inbox / AGAIN_DIR
    try:
        results, remade, cpu_because = _encode(item, again, remade, settings, probe)
        return remade, (_placed(results, inbox, partial(contract, remade)), cpu_because)
    except (TranscodeError, OSError) as e:
        _drop_inbox(again, item.id)
        # A storage that failed it is no word on the title: nothing stands.
        storage.raise_if_storage("made again", e, reads=Path(item.path), writes=inbox)
        storage.raise_if_waits("made again", e, reads=Path(item.path), writes=inbox)
        log.exception("transcoder.encode.again_failed", item_id=item.id, error=str(e)[:300],
                      then="the first package stands")
        v = plan.verification
        assert v is not None
        return replace(plan, verification=replace(
            v, remake=False, why=f"{v.why}; made again for it, the encode failed")), None


def _placed(results: list, inbox: Path, contract: Callable[[list], dict]) -> list:
    """An encode's files put from their folder into the inbox with their
    `contract`, and the encodes' folders removed: what they hold is no part of
    it. First the lower rungs, then the contract, TOP_FILE last: a packager
    takes it alone for a handoff, so a kill in between leaves one that names a
    file that is not there yet, which it refuses, and never a top rung without
    its record. Where one cannot be moved or written, none is left there, and
    the error is raised. An older TOP_FILE goes before anything is moved
    (_remove_old_top): where it stays, nothing is changed."""
    placed = [replace(r, path=inbox / r.path.name) for r in results]
    _remove_old_top(inbox)
    try:
        for r in results:
            if r.path.name != TOP_FILE:
                r.path.replace(inbox / r.path.name)
        write_contract(inbox, contract(placed))
        for r in results:
            if r.path.name == TOP_FILE:
                r.path.replace(inbox / TOP_FILE)
    except (TranscodeError, OSError):
        storage.look_for_room()
        # The contract first, and each by itself: whatever stays behind, one
        # file that cannot be removed leaves no other in its place.
        for path in (inbox / RENDITIONS_FILE, *(r.path for r in placed)):
            with suppress(OSError):
                storage.ensure()
                path.unlink(missing_ok=True)
        raise
    for folder in (FIRST_DIR, AGAIN_DIR):
        _drop_inbox(inbox / folder, inbox.name)
    return placed


def _verify_dir(item_id: str) -> Path | None:
    """A new folder for a read-through's prints; None where there is no room
    for one: the title is made all the same, its record saying that it was
    not read through."""
    try:
        return Path(tempfile.mkdtemp(prefix="transcoder-verify-"))
    except OSError as e:
        log.warning("transcoder.fields.no_room", item_id=item_id, error=str(e)[:300])
        return None


def _not_read_through(plan: Plan) -> Plan:
    """`plan` with the read-through it needs and could not have."""
    return replace(plan, verification=FieldsVerification(
        ok=False, why="no room for the read-through", complete=False,
        sample_done=plan.sample_done, sample_found=plan.sample_found))


def _copy_read_through(item: ClaimedItem | ClaimedExtra, plan: Plan, probe: dict) -> Plan:
    """The plan of a copy with its read-through (verify_copy)."""
    verify_dir = _verify_dir(item.id)
    if verify_dir is None:
        return _not_read_through(plan)
    try:
        plan = replace(plan, verification=verify_copy(
            Path(item.path), probe.get("video_index"), verify_dir, plan,
            read_of(Path(item.path), probe, plan.source.fps)))
    finally:
        shutil.rmtree(verify_dir, ignore_errors=True)
    _log_verification(item.id, plan)
    if not plan.verification.complete:
        storage.raise_if_waits("read-through", None, reads=Path(item.path))
    return plan


def _encode(item: ClaimedItem | ClaimedExtra, inbox: Path, plan: Plan,
            settings: EncodeSettings, probe: dict) -> tuple[list, Plan, str | None]:
    """One encode of `plan` into `inbox` (its files cleared first), on the GPU
    where it can be with the CPU's command in reserve; a plan that needs it
    (Plan.needs_verification) is read through in the same run, whichever
    decodes it (a GPU run made again on the CPU writes the read-through's
    files anew), and comes back with its verification. (The results, the
    plan, why the source was decoded on the CPU.)

    A decimated title whose clock may jump is put on the grid of its frames'
    times only where those are the picture's own, which its packets tell once
    the run has ended (ffmpeg.sound_first): where they are not, it is made
    again with its frames counted (Plan.by_count)."""
    storage.make_inbox(inbox.parent)  # `inbox` is the encode's folder in it
    _clear_inbox_files(inbox, item.id)
    verify = plan.needs_verification
    cpu_because = cuda_decode_blocker(plan, settings)
    if cpu_because is None:
        # NVDEC's first frame must be the picture ffprobe says (its top or
        # left crop, which libavutil leaves on a hardware frame).
        cpu_because = cuda_frame_blocker(Path(item.path), plan, probe.get("video_index"))
    verify_dir = _verify_dir(item.id) if verify else None
    # What run_encode judges a finished run by: the file it read, and whether
    # what it made is as long as it.
    check = check_of(Path(item.path), probe)
    listed = None
    if (plan.made_progressive == "inverse_telecine" and plan.source.clock_jumps
            and not plan.by_count):
        listed = cache(partial(source_packets, Path(item.path), probe.get("video_index"),
                               sound=True))
        check = sound_first(listed, check)
    judged = {"source": Path(item.path), "check": check}
    try:
        subtitles, video_index = probe.get("subtitles") or [], probe.get("video_index")
        args, outputs = build_encode_command(Path(item.path), inbox, plan, settings,
                                             probe_subtitles=subtitles, video_index=video_index,
                                             verify_dir=verify_dir)
        if cpu_because is None:
            cuda_args, _ = build_encode_command(Path(item.path), inbox, plan, settings,
                                                probe_subtitles=subtitles,
                                                video_index=video_index, decoder="cuda",
                                                verify_dir=verify_dir)
            results, _elapsed = run_encode(cuda_args, outputs, log_label=item.id,
                                           cpu_fallback=args, **judged)
        else:
            results, _elapsed = run_encode(args, outputs, log_label=item.id, **judged)
        if verify_dir is not None:
            # The whole title, as the encode read it and made it: the
            # sample's word stands only where it bears it out.
            top = next((r.path for r in results if r.rung.id == "v0"), None)
            plan = replace(plan, verification=read_verification(
                plan, verify_dir, top, Path(item.path), video_index,
                next((r.decode_error for r in results if r.decode_error), ""),
                listed() if listed else None))
            _log_verification(item.id, plan)
            if not plan.verification.complete:
                storage.raise_if_waits("read-through", None, reads=Path(item.path),
                                       writes=inbox)
        elif verify:
            plan = _not_read_through(plan)
        return results, plan, cpu_because
    except PictureTimesMoved as e:
        log.warning("transcoder.item.picture_times_moved", item_id=item.id, why=str(e),
                    then="frames counted")
        return _encode(item, inbox, replace(plan, by_count=True), settings, probe)
    finally:
        if verify_dir is not None:
            shutil.rmtree(verify_dir, ignore_errors=True)


def _log_verification(item_id: str, plan: Plan) -> None:
    """One log line of the whole title's read-through, and what it made of
    the sample's word."""
    v = plan.verification
    if v is None:
        return
    emit = log.info if v.ok else log.warning
    emit("transcoder.item.fields_verified", item_id=item_id, ok=v.ok, why=v.why or None,
         sample_done=plan.sample_done, done=plan.scan_done, frames=v.frames,
         chunks_in_fields=v.chunks_in_fields, other_order=v.other_order,
         off_cadence=v.off_cadence, repeats=v.repeats, matched_unsure=v.matched_unsure,
         combed_out=v.combed_out, combed_out_run=v.combed_out_run,
         dropped_distinct=v.dropped_distinct)


def _decode_details(decoder: str, cpu_because: str | None) -> str:
    """Where the source was decoded, for a step's details: "cuda" (NVDEC),
    "cpu(<why not on the GPU>)" — "cpu(cuda off)", "cpu(4:2:2)",
    "cpu(interlaced)", "cpu(hevc_rungs=2)", ... (ffmpeg.cuda_decode_blocker),
    "cpu(nvdec_frame=1920x1080)" (ffmpeg.cuda_frame_blocker) — or
    "cpu(cuda failed)" when the GPU run failed, or made what it must not, and
    the CPU one made it."""
    if decoder == "cuda":
        return "cuda"
    return f"cpu({cpu_because or 'cuda failed'})"


def waited_out(errored: dict[tuple[int, int, bytes], float],
               place: tuple[int, int, bytes], error: Unavailable | Unrecorded) -> bool:
    """Whether the message at `place` has been waited on for long enough to
    fail its title. Where it has not, the wait that follows is counted
    (`errored`, seconds by message)."""
    if not error.limited:
        return False
    waited = errored.get(place, 0.0)
    if waited >= CATALOG_ERROR_SECONDS:
        return True
    errored[place] = waited + CATALOG_PAUSE_SECONDS
    return False


# How often in a row a run is made again that met a storage error when the file
# read whole at once after it, before its title fails.
STORAGE_MOMENT_RUNS = 4
# And how many looks in a row, over how long, fail at one place of a file
# while the storage gives its first bytes and takes a write, before the title
# fails: the file's trouble then, not the storage's.
STUCK_LOOKS = 20
STUCK_SECONDS = 600
# How often a title of a storage of several is run whose run's process ends
# without a word (apart.Died), before it fails: whatever ends it would end the
# next one too.
DIED_RUNS = 3


def waiting_details(why: str) -> str:
    """The step details of a title that waits for the storage."""
    return f"waiting=storage why={why}"[:500]


class StorageWaits:
    """The messages of a loop that wait for the storage, by their place."""

    def __init__(self) -> None:
        self._failed: dict[tuple[int, int, bytes], StorageFailed] = {}
        self._moments: dict[tuple[int, int, bytes], int] = {}
        # The place looks fail at: (byte, since when, how many in a row).
        self._stuck: dict[tuple[int, int, bytes], tuple[int, float, int]] = {}
        # How often the run's process of a message ended without a word.
        self._died: dict[tuple[int, int, bytes], int] = {}

    def died(self, place: tuple[int, int, bytes], error: Unavailable) -> reasons.Why | None:
        """Note that the run's process of the message at `place` ended without
        a word. Why its title fails, after DIED_RUNS runs; None where it is run
        again."""
        self._died[place] = self._died.get(place, 0) + 1
        if self._died[place] < DIED_RUNS:
            return None
        self.done(place)
        return reasons.Why(
            f"{error.reason}, {DIED_RUNS} times in a row: ended from outside each time, for "
            f"want of memory say; check the machine and the file, then try again", reasons.OTHER)

    def for_good(self, place: tuple[int, int, bytes],
                 error: StorageFailed) -> reasons.Why | None:
        """Note that the run of the message at `place` met `error`. None where
        it waits, which it does however often the storage fails it; why its
        title fails, after STORAGE_MOMENT_RUNS runs in a row that failed while
        the file could be read whole right after."""
        self._failed[place] = error
        if not error.moment:
            self._moments.pop(place, None)
            return None
        self._moments[place] = self._moments.get(place, 0) + 1
        if self._moments[place] < STORAGE_MOMENT_RUNS:
            return None
        self.done(place)
        return reasons.Why(
            (f"{error.reason}; {STORAGE_MOMENT_RUNS} runs failed while the file read "
             f"whole; check the storage and the file, then try again")[-500:], error.reason_code)

    def gone(self, place: tuple[int, int, bytes]) -> str | None:
        """Why the storage (of several) of the waiting message at `place` is
        not there now: then nothing of it is read or tried, and its step says
        that it waits (katalog.WAITS_AWAY)."""
        failed = self._failed.get(place)
        if failed is None or failed.storage is None:
            return None
        return apart.before(failed.storage)

    def still(self, place: tuple[int, int, bytes]) -> str | None:
        """Why the message at `place` is not run yet: what its run met is still
        so. Counts the looks in a row that fail at one place of the file while
        the storage gives its first bytes and takes a write (a storage that is
        away fails one of the two, and starts the count again). On a storage
        of several the look is watched (apart.looked)."""
        failed = self._failed.get(place)
        if failed is None:
            return None
        if failed.storage is None:
            return self._still(place, failed)
        try:
            return apart.looked(failed.storage, partial(self._still, place, failed))
        except apart.Waiting:
            self._stuck.pop(place, None)     # a storage that is gone, no place of a file
            return "its storage is away"

    def _still(self, place: tuple[int, int, bytes], failed: StorageFailed) -> str | None:
        why = failed.still()
        if not (failed.unread and failed.inbox is not None
                and storage.head_reads(failed.reads) and storage.takes_write(failed.inbox)):
            self._stuck.pop(place, None)
            return why
        now = time.monotonic()
        at, since, looks = self._stuck.get(place, (failed.at, now, 0))
        if at != failed.at:
            since, looks = now, 0
        self._stuck[place] = (failed.at, since, looks + 1)
        return why

    def unreadable(self, place: tuple[int, int, bytes], why: str) -> reasons.Why | None:
        """Why the title of the message at `place` fails although its file
        still cannot be read (`why`): STUCK_LOOKS looks in a row, over
        STUCK_SECONDS or more, failed at one place of it. None where it waits."""
        _, since, looks = self._stuck.get(place, (0, 0.0, 0))
        if looks < STUCK_LOOKS or time.monotonic() - since < STUCK_SECONDS:
            return None
        self.done(place)
        return reasons.Why(
            f"the file can't be read at one place ({why[-300:]}); "
            f"check the disk or replace the file", reasons.FILE_UNREADABLE)

    def done(self, place: tuple[int, int, bytes]) -> None:
        self._failed.pop(place, None)
        self._moments.pop(place, None)
        self._stuck.pop(place, None)
        self._died.pop(place, None)


def run_worker(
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
    """Blocking Kafka consume loop. Exits when `stop` is set (SIGTERM
    handler in main).

    Per-message flow (replaces the claim poll loop):
      1. Parse the JSON value -> itemId. Malformed -> warn + commit + skip.
      2. get_item(itemId). None/404/no-path -> log + commit + skip. A
         catalog that cannot answer this read or the step list's
         (katalog.Unavailable) -> log, leave uncommitted, wait, read the
         message again. One that keeps answering a plain 500 is waited on
         for CATALOG_ERROR_SECONDS in all, then the title fails.
         What became of a title (done, not_applicable, failed) is sent
         until the catalog takes it (katalog.Unrecorded), and the message
         stays uncommitted until then; nothing else is redone for it.
         A storage that fails a read or a write of the run
         (storage.StorageFailed) is waited for the same way, the step in
         progress: nothing of that run is kept, and the title is run again
         once the storage gives the file (StorageWaits).
      3. Non-video type -> the step `skipped` (`not-video`) + commit (no
         event).
      4. Idempotency guard: if transcode is already finished (`done`,
         `not_applicable` or `skipped`), skip the encode but STILL
         produce the next event, then commit. A retry the catalog sent
         for a step that has finished since does the same while the
         package step is pending, and is only committed (and logged) once
         the packager has the work.
      5. Run the encode body into the item's inbox (handoff_inbox; a v2
         record that names no usable one fails the step instead); keep
         every katalog step write.
      6. On success, produce stube.catalog.item.transcoded, and commit once
         the broker has taken it. While it does not (produce_event gives
         up after a while), the message stays uncommitted and comes again,
         and only the event is sent: the work is done. On failure, mark
         step failed then commit (no event) to avoid a poison loop.
    """
    consumer = build_consumer(
        kafka_brokers, kafka_group_id, consume_topic, security_protocol
    )
    producer = build_producer(kafka_brokers, security_protocol)
    # What a message is still owed once its work is over: the event the broker
    # has not taken, or what became of the title while the catalog has not.
    # By partition, offset and value, what sends it again. The value,
    # because a broker that lost its log gives the offset to another one.
    owed: dict[tuple[int, int, bytes], Callable[[], None]] = {}
    # And how long a message has been waited on for a catalog's 500.
    errored: dict[tuple[int, int, bytes], float] = {}
    # And the messages that wait for the storage.
    waits = StorageWaits()
    try:
        while not stop.is_set():
            msg = consumer.poll(POLL_TIMEOUT_SECONDS)
            if msg is None:
                continue
            if msg.error():
                # Transient consumer error (rebalance, broker blip). Log
                # and keep polling — no offset to commit for an errored
                # message.
                log.warning("transcoder.consume.error", error=str(msg.error()))
                continue

            raw = msg.value()
            item_id = parse_item_id(raw)
            if item_id is None:
                log.warning(
                    "transcoder.msg.malformed",
                    partition=msg.partition(),
                    offset=msg.offset(),
                )
                consumer.commit(message=msg)
                continue

            envelope = parse_envelope(raw)
            upstream_type = envelope.get("type") or None
            place = (msg.partition(), msg.offset(), raw)

            if place not in owed and (away := waits.gone(place)) is not None:
                # The next title goes on: the catalog sends this one again.
                log.warning("transcoder.storage.away", item_id=item_id, why=away)
                waits.done(place)
                owed[place] = partial(client.upsert_step, item_id, "pending",
                                      details=f"waits_for={WAITS_AWAY}")

            if place not in owed and (still := waits.still(place)) is not None:
                why = waits.unreadable(place, still)
                if why is None:
                    # The storage has not given the file yet: no run is made.
                    log.warning("transcoder.storage.waiting", item_id=item_id, reason=still)
                    client.upsert_step(item_id, "in_progress", details=waiting_details(still))
                    rewind(consumer, msg)
                    stop.wait(CATALOG_PAUSE_SECONDS)
                    continue
                log.error("transcoder.storage.given_up", item_id=item_id, reason=why)
                owed[place] = partial(client.upsert_step, item_id, "failed", error=why,
                                      reason_code=why.reason_code)

            try:
                try:
                    if place in owed:
                        owed[place]()
                    else:
                        _handle_item(
                            item_id=item_id,
                            upstream_type=upstream_type,
                            client=client,
                            producer=producer,
                            produce_topic=produce_topic,
                            packages_root=packages_root,
                            settings=settings,
                            retry=is_retry(envelope),
                            stop=stop,
                        )
                except Undelivered:
                    raise
                except (Unavailable, Unrecorded) as e:
                    if not waited_out(errored, place, e):
                        raise
                    # A read or a result's write failed for good. Nothing in
                    # the inbox is touched; only the failure is still owed.
                    log.error("transcoder.catalog.given_up", item_id=item_id, reason=e.reason)
                    owed[place] = partial(client.fail, item_id, f"catalog: {e.reason}",
                                          reason_code=reasons.OTHER)
                    owed[place]()
                except Exception as e:
                    # Anything that escapes _handle_item is a bug in this loop
                    # (the encode path already attributes its own errors to
                    # the step). Report a hard fail, then commit so we don't
                    # poison-loop on the same message forever.
                    log.exception(
                        "transcoder.process_unexpected",
                        item_id=item_id,
                        error=str(e)[:300],
                    )
                    owed[place] = partial(client.fail, item_id, f"worker bug: {e}"[:500],
                                          reason_code=reasons.OTHER)
                    owed[place]()
            except Undelivered as e:
                # Not a failure of the item: its step stands as reported.
                log.error("transcoder.handover.undelivered", item_id=item_id, step=NEXT_STEP,
                          reason=e.reason, tries=e.tries)
                owed[place] = e.again
                rewind(consumer, msg)
                continue
            except StorageFailed as e:
                why = waits.for_good(place, e)
                if why is not None:
                    log.error("transcoder.storage.given_up", item_id=item_id, reason=why)
                    owed[place] = partial(client.upsert_step, item_id, "failed", error=why,
                                          reason_code=why.reason_code)
                    rewind(consumer, msg)
                    continue
                log.error("transcoder.storage.waiting", item_id=item_id, reason=e.reason)
                client.upsert_step(item_id, "in_progress", details=waiting_details(e.reason))
                rewind(consumer, msg)
                stop.wait(CATALOG_PAUSE_SECONDS)
                continue
            except apart.Died as e:
                why = waits.died(place, e)
                if why is not None:
                    log.error("transcoder.run.given_up", item_id=item_id, reason=why)
                    owed[place] = partial(client.upsert_step, item_id, "failed", error=why,
                                          reason_code=why.reason_code)
                else:
                    log.error("transcoder.run.died", item_id=item_id, reason=e.reason)
                    stop.wait(CATALOG_PAUSE_SECONDS)
                rewind(consumer, msg)
                continue
            except Unavailable as e:
                log.error("transcoder.catalog.unavailable", item_id=item_id, reason=e.reason)
                rewind(consumer, msg)
                stop.wait(CATALOG_PAUSE_SECONDS)
                continue
            except Unrecorded as e:
                log.error("transcoder.catalog.unrecorded", item_id=item_id, reason=e.reason)
                # What is owed already stays: it may do more than the record.
                owed.setdefault(place, e.again)
                rewind(consumer, msg)
                stop.wait(CATALOG_PAUSE_SECONDS)
                continue

            # Commit AFTER the item is fully processed: the next event taken
            # by the broker, or what became of it by the catalog. A failed
            # title is committed too, to avoid a poison loop — the failed
            # step row is the durable record for operator triage.
            owed.pop(place, None)
            errored.pop(place, None)
            waits.done(place)
            consumer.commit(message=msg)
    finally:
        # flush any buffered produce before we tear the consumer down.
        try:
            producer.flush(5)
        except Exception:
            log.warning("transcoder.producer.flush_failed_on_shutdown")
        consumer.close()
        log.info("transcoder.consumer.closed")


def _handle_item(
    item_id: str,
    upstream_type: str | None,
    client: KatalogClient,
    producer: object,
    produce_topic: str,
    packages_root: Path,
    settings: EncodeSettings,
    retry: bool = False,
    stop: threading.Event | None = None,
) -> None:
    """Resolve + process a single itemId. Produces the next event on any
    terminal-success outcome (including the idempotent already-done and
    the not_applicable passthrough). Emits nothing on skip/failure, nor
    for a `retry` whose step has finished since the catalog sent it and
    whose work the packager has taken.

    The offset commit lives in the caller so this stays free to raise;
    the caller commits regardless to avoid poison loops, except on
    Undelivered, Unavailable and Unrecorded."""
    stop = stop or threading.Event()
    try:
        item = client.get_item(item_id)
    except Waits as e:
        log.warning("transcoder.item.storage_waits", item_id=item_id, reason=e.reason)
        return
    if item is None:
        # Unknown item, or metadata-only row with no primary path.
        log.warning("transcoder.item.unresolved", item_id=item_id)
        return

    if item.type not in VIDEO_TYPES:
        # Audio / non-video item — nothing to encode. Its step ends skipped,
        # once, and no event follows: the catalog ends the package step with
        # it.
        log.info(
            "transcoder.item.non_video_skip",
            item_id=item_id,
            type=item.type,
        )
        if client.get_steps(item_id).get(OWNING_STEP) not in FINISHED_STATUSES:
            client.upsert_step(item_id, "skipped", reason_code=reasons.NOT_VIDEO)
        return

    # Idempotency guard: if we already finished this item's transcode
    # step (a reprocessed message after a mid-flight crash, or a
    # duplicate event), don't probe or burn the GPU again — but still
    # push the chain forward so a stuck downstream recovers. A source
    # that needed no encode (not_applicable) is as finished as an encoded
    # one: running it again would only re-probe it and re-package it.
    steps = client.get_steps(item_id)
    status = steps.get(OWNING_STEP)
    if status in FINISHED_STATUSES and retry and steps.get(NEXT_STEP) != "pending":
        # The catalog retried a failed or silent transcode, it has finished
        # since (a run the reaper took for dead reported done after all)
        # and the packager has the work. Nothing to do here. While the
        # package step waits, the event goes again below: the finished run
        # may not have got it to the broker before a restart.
        log.info("transcoder.retry.already_finished", item_id=item_id, status=status)
        return
    if status in FINISHED_STATUSES:
        log.info(
            "transcoder.item.already_done",
            item_id=item_id,
            title=item.title,
            status=status,
        )
        _emit_transcoded(
            producer, produce_topic, item, upstream_type, stop
        )
        return

    if item.fault is not None:
        _unplaced(client, item.id, *item.fault)
        return

    try:
        inbox = handoff_inbox(item.library, item.id, _inbox_dir(packages_root, item.id))
        of = storage_of(item.library, inbox)
    except InboxError as e:
        # A v2 record whose inbox this worker will not write: no encode,
        # no event, and the step says why.
        log.warning("transcoder.item.inbox_refused", item_id=item.id, error=str(e))
        client.upsert_step(item.id, "failed", error=str(e)[:500], reason_code=reasons.OTHER)
        return
    try:
        advanced = (_process_one(item, client, inbox, settings) if of is None
                    else apart.process(of, item, client, inbox, settings))
    except apart.Waiting as e:
        client.upsert_step(item.id, "pending", details=f"waits_for={e.reason}")
        return
    except Unrecorded as e:
        if e.failure:
            raise
        # The run succeeded: the event follows the record of its result.
        raise e.followed_by(
            partial(_emit_transcoded, producer, produce_topic, item, upstream_type, stop)
        ) from e
    if advanced:
        _emit_transcoded(producer, produce_topic, item, upstream_type, stop)


def _emit_transcoded(
    producer: object,
    produce_topic: str,
    item: ClaimedItem,
    upstream_type: str | None,
    stop: threading.Event,
) -> None:
    """Produce stube.catalog.item.transcoded for `item`. Called only on a
    terminal-success outcome; the caller commits the consumed offset once
    the broker has taken the event, so a crash between step-write and
    delivery reprocesses (safely, via the idempotency guard). Raises
    Undelivered (kafka.hand_on)."""
    value = build_event(
        item.id,
        step=NEXT_STEP,
        status="done",
        type_=item.type,
        event_type=upstream_type,
        source=EVENT_SOURCE,
    )

    def send() -> None:
        produce_event(producer, produce_topic, item.id, value, stop)  # type: ignore[arg-type]
        log.info(
            "transcoder.event.produced",
            item_id=item.id,
            topic=produce_topic,
            step=NEXT_STEP,
        )

    hand_on(send)
