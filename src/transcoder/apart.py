"""A run on a storage of several, in a process of its own.

A thread that waits for a share whose server is off can't be ended, and what
it waits to do is still done when the server is back, on top of whatever was
done since. A process can be ended. So the run of a title on such a storage
(worker._process_one) is made in one, in a group of its own with the ffmpegs it
starts, and the loop that started it watches the storage's mark:

  * no read of the mark that answers "there" for GRACE_SECONDS: the group is
    killed, and the step waits for the storage. An ffmpeg that is merely slow
    says nothing of the storage: only the mark does, and an answer that comes
    late counts.
  * a process that does not end stays on the books (lingering): no title of
    its storage is begun while it does.

The process talks to the loop alone: what it would report on the step, the
loop reports, so a catalog that takes no report is waited for as ever.

The loop touches such a storage itself in one place, where it looks whether a
failed run can be made again (looked): on a thread, watched the same way."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import signal
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import structlog

from . import ffmpeg, mounts, reasons, storage
from .katalog import WAITS_AWAY, WAITS_NO_ROOM, Unavailable

log = structlog.get_logger(__name__)

# How a run's process starts: from a server with no threads of its own.
START_METHOD = "forkserver"
# How long a storage that goes away under a run is waited for.
GRACE_SECONDS = 120.0
# How often its mark is read while a run works.
PROBE_SECONDS = 5.0
# How long a killed process is given to end.
KILL_SECONDS = 10.0


class Waiting(Exception):
    """The title waits for its storage: its step is to say so (`reason`,
    katalog.WAITS), and no failure."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- the process

class _NotFlushed(Exception):
    """The handoff could not be flushed, and nothing else was wrong."""


class Died(Unavailable):
    """The run's process ended without a word on its title: ended from
    outside, for want of memory say (worker.StorageWaits.died)."""


class _Writes:
    """The run's StepWriter in its process. A heartbeat goes to the loop at
    once; the step's end is kept for when the run is over, and is judged
    first: a failure says nothing while the storage was away, or of a write
    that had no room, and a result stands once it is on the disk."""

    def __init__(self, pipe: Any, inbox: Path) -> None:
        self._pipe, self._inbox = pipe, inbox
        # status, error, details, reason code
        self.end: tuple[str, str | None, str | None, str | None] | None = None

    def upsert_step(self, id_: str, status: str, /, *, error: str | None = None,
                    details: str | None = None, reason_code: str | None = None) -> None:
        reasons.check(status, reason_code)
        if status == "in_progress":
            self._pipe.send(("step", status, error, details))
            return
        away = storage.wait_there()
        if status == "failed":
            if away:
                raise storage.StorageFailed("the storage was away", writes=self._inbox)
            if storage.no_room(error):
                raise storage.NoRoom(error)
        else:
            self._on_the_disk(id_)
        self.end = (status, error, details, reason_code)

    def _on_the_disk(self, id_: str) -> None:
        """Flush the handoff. One that did not all get there is not left for a
        packager; where neither the storage failed it nor is full, the step
        fails."""
        from . import worker

        try:
            storage.flush(self._inbox)
        except OSError as e:
            storage.look_for_room()
            worker._drop_inbox(self._inbox, id_)
            if storage.is_storage_error(e) or storage.no_room(e):
                raise
            self.end = ("failed", f"handoff: {e}"[:500], None, reasons.OTHER)
            raise _NotFlushed from None


def _run_here(pipe: Any, item: Any, inbox: Path, settings: Any) -> tuple:
    """The run, and what became of it, as the loop is told."""
    from . import worker

    writes = _Writes(pipe, inbox)
    try:
        advanced = worker._process_one(item, writes, inbox, settings)
        return ("ran", advanced, writes.end)
    except _NotFlushed:
        return ("ran", False, writes.end)
    except Exception as e:
        away = storage.wait_there()
        if isinstance(e, storage.NoRoom) or (not away and storage.no_room(e)):
            worker._drop_inbox(inbox, item.id)     # what the run wrote
            return ("no-room",)
        if isinstance(e, storage.StorageFailed):
            return ("storage", e.reason, e.reads, e.at, e.writes, e.moment, e.reason_code)
        if away:
            return ("storage", "the storage was away", None, 0, inbox, False, reasons.OTHER)
        log.exception("transcoder.run.bug", item_id=item.id, error=str(e)[:300])
        return ("bug", str(e)[:500])


def _child(pipe: Any, of: storage.Storage, item: Any, inbox: Path, settings: Any,
           tmp: str) -> None:
    os.setsid()                     # its tools end with it
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, signal.SIG_DFL)
    os.environ["TMPDIR"] = tempfile.tempdir = tmp
    storage.current = of
    if START_METHOD != "fork":
        from .main import _configure_logging

        _configure_logging()
    # its logs write names where the record had them
    mounts.speaking(getattr(item, "named", False))
    outcome = _run_here(pipe, item, inbox, settings)
    pipe.send(("end", ffmpeg.unkillable(), outcome))


# ---------------------------------------------------------------- its watcher

def _group_left(pid: int) -> bool:
    """Whether a process of the group `pid` led is still there. Orphans of it
    that are this process's to reap (the transcoder as a container's first)
    are reaped."""
    with suppress(ChildProcessError):
        while os.waitpid(-pid, os.WNOHANG)[0]:
            pass
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:       # macOS: only what has ended is left
        return False
    return True


class _Run:
    """One run's process."""

    def __init__(self, of: storage.Storage, item: Any, inbox: Path, settings: Any) -> None:
        self.of, self.id = of, item.id
        self._tmp = tempfile.mkdtemp(prefix="transcoder-run-")
        context = multiprocessing.get_context(START_METHOD)
        self.pipe, theirs = context.Pipe()
        self._process = context.Process(
            target=_child, args=(theirs, of, item, inbox, settings, self._tmp), daemon=True)
        self._process.start()
        theirs.close()

    def left(self) -> bool:
        """Whether something of the run is still there; what was not is
        cleared away."""
        if self._process.is_alive() or _group_left(self._process.pid or 0):
            return True
        shutil.rmtree(self._tmp, ignore_errors=True)      # this machine's, no storage
        return False

    def end(self) -> None:
        """Kill what is there of the run. What does not end is kept on the
        books of its storage."""
        if pid := self._process.pid:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
        if self._process.is_alive():      # it may not lead its group yet
            self._process.kill()
        deadline = time.monotonic() + KILL_SECONDS
        self._process.join(KILL_SECONDS)
        while self.left():
            if time.monotonic() >= deadline:
                _linger(self.of, self.left)
                log.error("transcoder.storage.run_left", storage=self.of.name, id=self.id)
                return
            time.sleep(0.05)


# What was given up on and has not ended, by storage: each says whether it is
# still there.
_lingering: dict[str, list[Callable[[], bool]]] = {}
_lingering_lock = threading.Lock()


def _linger(of: storage.Storage, there: Callable[[], bool]) -> None:
    with _lingering_lock:
        _lingering.setdefault(of.id, []).append(there)


def lingering(of: storage.Storage) -> bool:
    """Whether something that was given up on the storage is still there."""
    with _lingering_lock:
        left = [there for there in _lingering.get(of.id, []) if there()]
        _lingering[of.id] = left
        return bool(left)


def before(of: storage.Storage) -> str | None:
    """Why no run of the storage is begun now; None where one may."""
    if lingering(of):
        return "a run that was ended is still there"
    return storage.fault(of)


class _Watch:
    """A storage's mark, read every PROBE_SECONDS while something works on it.
    Slow is not away: the storage is gone once no read has answered that it
    is there for GRACE_SECONDS, and an answer counts however late it comes."""

    def __init__(self, of: storage.Storage) -> None:
        self.of = of
        self._began = time.monotonic()      # it began on a storage that was there
        self._looked = 0.0
        self._there = True

    def lost(self) -> bool:
        """Whether the storage has been gone for GRACE_SECONDS."""
        if time.monotonic() - self._looked >= PROBE_SECONDS:
            self._looked = time.monotonic()
            why = storage.fault(self.of)
            if why is not None and self._there:
                log.warning("transcoder.storage.not_there", storage=self.of.name, why=why)
            self._there = why is None
        right = max(self._began, storage.answered(self.of))
        return time.monotonic() - right >= GRACE_SECONDS


def looked(of: storage.Storage, ask: Callable[[], str | None]) -> str | None:
    """`ask`, a look the loop itself takes at the storage `of`, which may
    read and write there: on a thread of its own, watched as a run is. Waiting
    where the storage is gone too long; the thread can't be ended, so no title
    of its storage is begun while it is there."""
    if before(of) is not None:
        raise Waiting(WAITS_AWAY)
    said: list[tuple[str | None, Exception | None]] = []

    def run() -> None:
        try:
            said.append((ask(), None))
        except Exception as e:
            said.append((None, e))

    thread = threading.Thread(target=run, daemon=True, name="transcoder-look")
    thread.start()
    watch = _Watch(of)
    while True:
        thread.join(min(PROBE_SECONDS, 1.0))
        if not thread.is_alive():
            break
        if watch.lost():
            _linger(of, thread.is_alive)
            log.error("transcoder.storage.look_left", storage=of.name)
            raise Waiting(WAITS_AWAY)
    answer, error = said[0]
    if error is not None:
        raise error
    return answer


def _watched(run: _Run, client: Any) -> tuple:
    """The run's last word, its heartbeats passed on, and its storage watched
    meanwhile: Waiting where that is gone too long."""
    watch = _Watch(run.of)
    while True:
        if watch.lost():
            log.error("transcoder.storage.run_ended", storage=run.of.name, id=run.id)
            raise Waiting(WAITS_AWAY)
        if run.pipe.poll(min(PROBE_SECONDS, 1.0)):
            said = run.pipe.recv()
            if said[0] != "step":
                return said
            client.upsert_step(run.id, said[1], error=said[2], details=said[3])


def process(of: storage.Storage, item: Any, client: Any, inbox: Path, settings: Any) -> bool:
    """worker._process_one of a title on the storage `of`, in a process of its
    own, the same result and the same errors. Raises Waiting where the title
    waits for its storage."""
    if (why := before(of)) is not None:
        log.warning("transcoder.storage.away", storage=of.name, why=why, id=item.id)
        raise Waiting(WAITS_AWAY)
    run = _Run(of, item, inbox, settings)
    try:
        _, unkillable, outcome = _watched(run, client)
    except (EOFError, ConnectionError):
        raise Died("the run's process ended without a word") from None
    finally:
        run.end()
    if unkillable is not None and ffmpeg.unkillable() is None:
        ffmpeg._UNKILLED.append(unkillable)          # /healthz is this process's
    if outcome[0] == "ran":
        _, advanced, end = outcome
        if end is not None:
            client.upsert_step(item.id, end[0], error=end[1], details=end[2],
                               reason_code=end[3])
        return advanced
    if outcome[0] == "no-room":
        raise Waiting(WAITS_NO_ROOM)
    if outcome[0] == "storage":
        _, reason, reads, at, writes, moment, code = outcome
        failed = storage.StorageFailed(reason, reads=reads, at=at, writes=writes, moment=moment,
                                       reason_code=code)
        failed.inbox, failed.storage = inbox, of
        raise failed
    raise RuntimeError(outcome[1])
