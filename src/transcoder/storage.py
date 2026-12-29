"""A read or a write the storage fails: as a tool says it on stderr, and as
reads of the transcoder's own find it. A run that met one is no result,
whatever it ended with, and no title's fault: it raises StorageFailed, its
message waits, and the title is run again once the storage gives the file
(worker.StorageWaits; README "A source the storage fails").

A tool may go on after a failed read and end well with the part it had, and it
does not always say so: of a file that is merely cut it says the same words as
of some failed reads, or none. So words alone are not enough: a run that
failed or came out short is followed by a look, a read of the whole file."""

from __future__ import annotations

import errno
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import reasons
from .katalog import Unavailable

# The answers of a storage that fails (not of a file that is not there, or may
# not be read), and a tool's words for them: the system's, and ffmpeg's own.
STORAGE_ERRNOS = frozenset({
    errno.EIO, errno.ESTALE, errno.ENOTCONN, errno.ETIMEDOUT, errno.EHOSTDOWN,
    errno.EHOSTUNREACH, errno.ENETDOWN, errno.ENETUNREACH, errno.ECONNRESET,
    *filter(None, [getattr(errno, "EREMOTEIO", None)]),
})
STORAGE_WORDS = (*(os.strerror(n) for n in sorted(STORAGE_ERRNOS)), "Read error", "I/O error")
# Lines in which a tool repeats what a file is called and says of itself.
_OF_THE_FILE = (" ", "\t", "Input #", "Output #")
# What one read of a look takes, and how long it may take, seconds: a storage
# that gives no answer has failed it.
LOOK_BYTES = 4 * 1024 * 1024
LOOK_SECONDS = 120.0
# What is asked of a storage that gives all but one place of a file: its first
# bytes, and a file of as many written.
HEAD_BYTES = 64 * 1024


class StorageFailed(Unavailable):
    """The storage failed a run: nothing of it is kept, and the title waits.
    `reads`: the file it read, and `at` the byte a look of the transcoder's
    own failed at; `writes`: the folder it was writing to. `still()` says why
    the run cannot be made again yet. `moment`: the file read whole at once,
    so the storage is there again, or was never the cause: such a run is
    made again only so often. `inbox`: where the run's handoff goes.
    `unread`: the last still() could not read the file. `storage`: the
    storage of several the title is on (worker.StorageWaits.gone)."""

    storage: Storage | None = None

    def __init__(self, reason: str, *, reads: Path | None = None, at: int = 0,
                 writes: Path | None = None, moment: bool = False,
                 reason_code: str = reasons.OTHER) -> None:
        super().__init__(reason)
        # Why the title fails, where it does in the end (worker.StorageWaits).
        self.reason_code = reason_code
        self.reads, self.at, self.writes = reads, at, writes
        self.moment = moment
        self.inbox: Path | None = None
        self.unread = False

    def still(self) -> str | None:
        """Why the storage cannot be used yet, None once it can: the file is
        read from where it failed and then whole, and a file is written where
        the run writes."""
        self.unread = False
        if self.reads is not None:
            found = look(self.reads, self.at) or (look(self.reads) if self.at else None)
            if found is not None:
                why, self.at = found
                self.unread = True
                return why
        if self.writes is not None:
            return unwritable(self.writes)
        return None


class StoreMissing(StorageFailed):
    """The store of the handoff to `inbox` is not there and may not be made
    (store_missing): waited for as a storage that fails, without count."""

    def __init__(self, reason: str, inbox: Path) -> None:
        super().__init__(reason, writes=inbox)
        self.inbox = inbox

    def still(self) -> str | None:
        return store_missing(self.inbox) or super().still()


def store_missing(inbox: Path) -> str | None:
    """Why nothing may be made for `inbox`, None where it may. The store is
    the folder two above an item's inbox: `packages` of the legacy layout,
    the work root of v2. Where it is not there it is made only where the
    folder above it is there and holds something: the mount point of a share
    that is gone is an empty folder, or none, and a folder made in it would
    pass for the share."""
    store = inbox.parents[1]
    above = store.parent
    try:
        if store.exists() or (above.exists() and any(above.iterdir())):
            return None
    except OSError as e:
        return f"{e.strerror}: {store}"
    return f"folder missing: {store} (check the mount: {above} is empty or not there)"


def raise_if_store_missing(inbox: Path) -> None:
    if (why := store_missing(inbox)) is not None:
        raise StoreMissing(why, inbox)


def make_inbox(inbox: Path) -> None:
    """Make an item's inbox where it is not there yet: the store as
    store_missing allows, and below it one level at a time, never with
    parents, so that a store that goes meanwhile is not made again. Raises
    FileNotFoundError where it may not be made."""
    store = inbox.parents[1]
    if not store.exists():          # one that is there is never made again
        if (why := store_missing(inbox)) is not None:
            raise FileNotFoundError(errno.ENOENT, why, str(inbox))
        store.mkdir(exist_ok=True)
    for folder in (inbox.parent, inbox):
        folder.mkdir(exist_ok=True)


def is_storage_error(error: BaseException | None) -> bool:
    """Whether `error`, or what led to it, is an answer of a failing storage."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno in STORAGE_ERRNOS:
            return True
        error = error.__cause__ or error.__context__
    return False


def own_words(stderr: str | bytes | None, *paths: Path) -> list[str]:
    """The lines a tool says in its own words: not those in which it repeats
    what a file is called and says of itself, and without the names of the
    `paths` it was given."""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    lines = [line for line in (stderr or "").splitlines() if not line.startswith(_OF_THE_FILE)]
    for path in paths:
        lines = [line.replace(str(path), "") for line in lines]
    return lines


def said_failed(stderr: str | bytes | None, *paths: Path) -> str | None:
    """The line in which a tool says a read or a write of its failed, None for
    none. `paths`: the files it was given."""
    for line in own_words(stderr, *paths):
        if any(words in line for words in STORAGE_WORDS):
            return line.strip()[-300:]
    return None


def _reads(path: Path, start: int) -> Iterator[int]:
    """Read `path` from byte `start` to its end: the byte reached, after each
    read. Raises OSError."""
    fd = os.open(path, os.O_RDONLY)
    try:
        at = start
        yield at
        while chunk := os.pread(fd, LOOK_BYTES, at):
            at += len(chunk)
            yield at
    finally:
        os.close(fd)


def look(path: Path, start: int = 0) -> tuple[str, int] | None:
    """Read `path` from byte `start` to its end with reads of the
    transcoder's own: (why, the byte reached) where the storage fails one, or
    gives no answer within LOOK_SECONDS; None where every byte came, or where
    the answer is one about the file (not there, not allowed)."""
    reached, failed, moved = [start], [], threading.Event()

    def read() -> None:
        try:
            for at in _reads(path, start):
                reached[0] = at
                moved.set()
        except OSError as e:
            if e.errno in STORAGE_ERRNOS:
                failed.append(e.strerror or os.strerror(e.errno))
        finally:
            reached.append(-1)
            moved.set()

    threading.Thread(target=read, daemon=True).start()
    while reached[-1] != -1:
        if not moved.wait(LOOK_SECONDS):
            return f"{path}: no answer in {LOOK_SECONDS:g} s", reached[0]
        moved.clear()
    return (f"{failed[0]}: {path} at byte {reached[0]}", reached[0]) if failed else None


def head_reads(path: Path) -> bool:
    """Whether the first HEAD_BYTES of the file at `path` come within
    LOOK_SECONDS: from the storage, where the kernel can be told to forget
    what it keeps of them."""

    def read() -> bool:
        fd = os.open(path, os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, HEAD_BYTES, os.POSIX_FADV_DONTNEED)
            return bool(os.pread(fd, HEAD_BYTES, 0))
        finally:
            os.close(fd)

    return _comes(read)


def _comes(ask: Callable[[], bool]) -> bool:
    """`ask`'s answer, in a thread of its own: False where it raises OSError or
    gives none within LOOK_SECONDS."""
    came: list[bool] = []

    def run() -> None:
        try:
            came.append(ask())
        except OSError:
            pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(LOOK_SECONDS)
    return came == [True]


def _write(folder: Path) -> None:
    """Write a file in `folder`, through to the storage, and remove it. Raises
    OSError."""
    with tempfile.TemporaryFile(dir=folder, prefix=".transcoder-") as f:
        f.write(b"\0" * HEAD_BYTES)
        f.flush()
        os.fsync(f.fileno())


def takes_write(folder: Path) -> bool:
    """Whether an fsynced write comes through within LOOK_SECONDS in `folder`,
    or where that is not there in one of the two above it (an item's inbox, its
    inbox root and the root that holds it)."""

    def write() -> bool:
        for at in (folder, *folder.parents[:2]):
            try:
                _write(at)
            except FileNotFoundError:
                continue
            return True
        return False

    return _comes(write)


def unwritable(folder: Path) -> str | None:
    """Why the storage takes no file in `folder`, or in the nearest folder
    above it that is there; None where it does, or where the answer is not a
    failing storage's."""
    while True:
        try:
            _write(folder)
            return None
        except FileNotFoundError:
            if folder.parent == folder:
                return None
            folder = folder.parent
        except OSError as e:
            return f"{e.strerror}: {folder}" if e.errno in STORAGE_ERRNOS else None


def judge(what: str, stderr: str | bytes | None, path: Path, *, failed: bool = False,
          writes: Path | None = None) -> None:
    """After a tool's run over the file at `path`, however it ended: raise
    StorageFailed where the storage failed it. It did where the tool says so;
    and where the run `failed` (a non-zero exit, a result short of what it
    should hold) and a look of the transcoder's own cannot read the file.
    Returns where what became of the run is the file's doing."""
    said = said_failed(stderr, *(p for p in (path, writes) if p is not None))
    if said is None and not failed:
        return
    found = look(path)
    if found is not None:
        why, at = found
        raise StorageFailed(f"{what}: {why}", reads=path, at=at, writes=writes)
    if said is not None:
        raise StorageFailed(f"{what}: {said}", reads=path, writes=writes, moment=True)


def raise_if_storage(what: str, error: BaseException, *, reads: Path | None = None,
                     writes: Path | None = None) -> None:
    """Raise StorageFailed, from `error`, where it is a failing storage's."""
    if is_storage_error(error):
        failed = StorageFailed(f"{what}: {error}"[:500], reads=reads, writes=writes)
        failed.moment = failed.still() is None
        raise failed from error


# ------------------------------------------------------------ a storage of several
#
# Where the catalog keeps titles on several storages, a worker record names its
# title's as library.storage; with one storage it names none, and nothing below
# is asked. Such a storage is a network share that may be away: an access to it
# then waits, with no error, until its server is back. A run on one has a
# process of its own (apart.py), which can be ended; here is the storage's mark,
# which says whether it is there.

# A storage's mark, at its top: {"platform", "storage", "name"}.
MARK = ".storage.json"
# How long a mark may take to answer.
MARK_SECONDS = 10.0
# The answers of a storage with no room for a write, and a tool's words for them.
NO_ROOM_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT})
# A storage with less than this free has too little room for a run's writes.
ROOM_BYTES = 1 << 30


@dataclass(frozen=True)
class Storage:
    id: str
    name: str
    platform: str
    root: str

    def holds(self, path: str | os.PathLike[str]) -> bool:
        """Whether a path is on the storage, by its name alone."""
        return Path(os.path.normpath(path)).is_relative_to(self.root)


def parse(raw: Any) -> Storage:
    """library.storage of a worker record; ValueError where it can't be
    checked against a mark."""
    if not isinstance(raw, dict):
        raise ValueError("is not an object")
    said = {}
    for key in ("id", "name", "platform", "root"):
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"names no {key}")
        said[key] = value
    if not os.path.isabs(said["root"]) or os.path.normpath(said["root"]) != said["root"]:
        raise ValueError(f"root is not an absolute path: {said['root']!r}")
    return Storage(**said)


# The storage of the run of this process: set in a run's own process
# (apart.py), None everywhere else and with one storage.
current: Storage | None = None


def _read(root: str) -> tuple[Any, str | None]:
    """The mark at the top of `root`, and None; else why not: "" where none
    is there. The volume is asked for its room after it, which a share's
    client answers from no cache. Waits as long as the storage does."""
    try:
        doc = json.loads((Path(root) / MARK).read_bytes())
        os.statvfs(root)
    except (FileNotFoundError, NotADirectoryError):
        return None, ""
    except (OSError, ValueError) as e:
        return None, str(e)[:200]
    return doc, None


def _judged(of: Storage, doc: Any, why: str | None) -> str | None:
    if why == "":
        return "its mark is not there"
    if why is not None:
        return why if why == NO_ANSWER else f"its mark can't be read: {why}"
    if not isinstance(doc, dict) or doc.get("platform") != of.platform \
            or doc.get("storage") != of.id:
        return "another storage's mark is in its place"
    return None


def mark_fault(of: Storage) -> str | None:
    """None where the storage's own mark is there; else why not. Waits as
    long as the storage does: for a run's own process, which can be ended."""
    return _judged(of, *_read(of.root))


class _Look:
    """One read of a mark, on a thread of its own, for as long as it takes."""

    def __init__(self, of: Storage) -> None:
        self.began = time.monotonic()
        self.done = threading.Event()
        self.doc: Any = None
        self.why: str | None = None
        threading.Thread(target=self._ask, args=(of,), daemon=True,
                         name="transcoder-mark").start()

    def _ask(self, of: Storage) -> None:
        self.doc, self.why = _read(of.root)
        if _judged(of, self.doc, self.why) is None:
            _right[of] = time.monotonic()       # late or not: it is there
        self.done.set()


_looks: dict[str, _Look] = {}
_looks_lock = threading.Lock()
# When a read of each storage's mark last answered that it is there.
_right: dict[Storage, float] = {}

# What a look says that got no answer in time.
NO_ANSWER = "it does not answer"


def fault(of: Storage) -> str | None:
    """mark_fault with a limit, MARK_SECONDS, by a read begun after this
    call: for whoever must go on. While a read of a storage's mark is out, no
    other is begun: one that is over its limit is answered at once."""
    deadline = time.monotonic() + MARK_SECONDS
    while True:
        with _looks_lock:
            asked = _looks.get(of.root)
            own = asked is None or asked.done.is_set()
            if asked is None or own:
                asked = _looks[of.root] = _Look(of)
        if not own and time.monotonic() - asked.began >= MARK_SECONDS:
            return NO_ANSWER
        if not asked.done.wait(max(0.0, deadline - time.monotonic())):
            return NO_ANSWER
        if own:
            return _judged(of, asked.doc, asked.why)
        if time.monotonic() >= deadline:
            return NO_ANSWER


def answered(of: Storage) -> float:
    """When (time.monotonic) a read that fault began last answered that the
    storage is there, however long it took; 0 where none has."""
    return _right.get(of, 0.0)


def ensure() -> None:
    """Right before a run deletes a handoff: OSError where its storage's mark
    is not there. Nothing without a storage."""
    if current is not None and (why := mark_fault(current)) is not None:
        raise OSError(errno.ENOTCONN, f"the storage {current.name} is away: {why}", current.root)


def wait_there() -> bool:
    """In a run's own process: wait while its storage is not there, and say
    whether it was away. Whoever watches the run ends it when that is too
    long (apart.GRACE_SECONDS)."""
    away = False
    while current is not None and mark_fault(current) is not None:
        away = True
        time.sleep(1)
    return away


class NoRoom(Exception):
    """A write of a run had no room on its storage."""


def raise_if_waits(what: str, error: BaseException | None, *, reads: Path | None = None,
                   writes: Path | None = None) -> None:
    """In a run on a storage of several, at a failure the run would go on from
    with a lesser result: raise where the failure is the storage's, which was
    away (StorageFailed) or has no room (NoRoom). Nothing without a storage."""
    if current is None:
        return
    if wait_there():
        raise StorageFailed(f"{what}: the storage was away", reads=reads, writes=writes) from error
    if no_room(error):
        raise NoRoom(f"{what}: {error}"[:500]) from error


def flush(folder: Path) -> None:
    """Every file and folder under `folder` on the disk, or an OSError: what
    a tool wrote may still fail after it ended. A handoff that is not there
    is nothing to flush."""
    if not folder.exists():
        return

    def failed(e: OSError) -> None:
        raise e

    for path, _dirs, files in os.walk(folder, onerror=failed):
        for name in [*files, "."]:
            fd = os.open(os.path.join(path, name), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def _says_no_room(said: BaseException | str | None) -> bool:
    """Whether an error, or what led to it, or a tool's words, say that a
    write had no room or was over a quota."""
    if isinstance(said, str):
        return any(os.strerror(n) in said for n in NO_ROOM_ERRNOS)
    seen: set[int] = set()
    while said is not None and id(said) not in seen:
        seen.add(id(said))
        if isinstance(said, OSError) and said.errno in NO_ROOM_ERRNOS:
            return True
        if _says_no_room(str(said)):
            return True
        said = said.__cause__ or said.__context__
    return False


# Whether the run's storage was short of room when it was last looked at.
_short = False


def free_bytes(root: str) -> int:
    """What of the volume at `root` is free to this process."""
    volume = os.statvfs(root)
    return volume.f_bavail * volume.f_frsize


def forget_room() -> None:
    """A tool is started: what was seen of the room is of before it."""
    global _short
    _short = False


def look_for_room() -> None:
    """In a run on a storage, after a tool ran and before anything the run
    wrote is removed: note a storage that has less than ROOM_BYTES free."""
    global _short
    if current is not None:
        with suppress(OSError):
            _short = _short or free_bytes(current.root) < ROOM_BYTES


def no_room(said: BaseException | str | None) -> bool:
    """Whether a failure is for want of room on the run's storage: it says a
    write had no room or was over a quota, and the storage itself showed too
    little (look_for_room). The words alone are no proof: they may be of the
    temporary folder, or of a limit the storage's figures do not show."""
    if not _says_no_room(said):
        return False
    look_for_room()
    return _short
