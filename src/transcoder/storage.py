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
import os
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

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
    `unread`: the last still() could not read the file."""

    def __init__(self, reason: str, *, reads: Path | None = None, at: int = 0,
                 writes: Path | None = None, moment: bool = False) -> None:
        super().__init__(reason)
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
