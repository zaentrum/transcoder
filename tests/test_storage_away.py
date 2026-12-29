"""A title on a storage of several (library.storage in its record): its run is
made in a process of its own, and a storage that is missing, empty, another
one's or does not answer is never taken for one that lost its files. With one
storage, nothing of this: the record names none.

The catalog is test_inbox.py's and lives in the loop's process, which alone
talks to it. A stand-in for the run (worker._run_one) is carried into the run's
process by starting it as a fork (one test starts it as it is started in the
image). A storage that does not answer is a FIFO in the mark's place: reading
it blocks, as reading a share does whose server is off."""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_fields_read_through import REFUSED, Run
from test_inbox import EXTRA, ITEM, Catalog, Producer, extra_library, item_library

from transcoder import apart, extras, ffmpeg, storage, worker
from transcoder.decision import FieldsVerification, FieldsWindow
from transcoder.ffmpeg import EncodeSettings, TranscodeError
from transcoder.katalog import KatalogClient, Unavailable, Waits

PLATFORM, STORAGE_ID = "6b1f0f9e-platform", "1d9c4a7b-storage"
AWAY, NO_ROOM = "waits_for=storage-away", "waits_for=no-room"
BASE = "http://catalog.test"


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The limits of a few seconds, and nothing of one test left to the next."""
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(apart, "START_METHOD", "fork")
    monkeypatch.setattr(apart, "PROBE_SECONDS", 0.1)
    monkeypatch.setattr(apart, "GRACE_SECONDS", 1.5)
    monkeypatch.setattr(storage, "MARK_SECONDS", 0.5)
    monkeypatch.setattr(worker, "CATALOG_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(extras, "CATALOG_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(storage, "_looks", {})
    monkeypatch.setattr(apart, "_lingering", {})
    monkeypatch.setattr(ffmpeg, "_UNKILLED", [])
    monkeypatch.setattr(storage, "_short", False)
    yield


def mark(root: Path, storage_id: str = STORAGE_ID, platform: str = PLATFORM) -> None:
    path = root / storage.MARK
    path.unlink(missing_ok=True)
    path.write_text(json.dumps({"platform": platform, "storage": storage_id, "name": "media"}))


def hang(root: Path) -> Path:
    """The mark's place becomes one whose read does not return."""
    path = root / storage.MARK
    path.unlink(missing_ok=True)
    os.mkfifo(path)
    return path


def release(fifo: Path) -> None:
    with suppress(OSError):
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))


class Message:
    def __init__(self, value: dict, offset: int) -> None:
        self._value, self._offset = json.dumps(value).encode(), offset

    def value(self) -> bytes:
        return self._value

    def error(self) -> None:
        return None

    def topic(self) -> str:
        return "queued"

    def partition(self) -> int:
        return 0

    def offset(self) -> int:
        return self._offset


class Broker(Producer):
    """One message, handed out again where the loop rewinds. The loop is
    stopped once it is committed, or after `polls` of them."""

    def __init__(self, event: dict, stop: threading.Event) -> None:
        super().__init__()
        self.message, self.stop = Message(event, 0), stop
        self.due, self.committed, self.rewound, self.polls = True, 0, 0, 20
        self.on_rewind: Callable[[], None] = lambda: None

    def poll(self, _timeout: float) -> Message | None:
        self.polls -= 1
        if not self.due or self.polls < 0:
            self.stop.set()
            return None
        self.due = False
        return self.message

    def seek(self, _to: object) -> None:
        self.rewound += 1
        self.due = True
        self.on_rewind()

    def commit(self, message: object = None) -> None:
        self.committed += 1

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class Planned:
    """A plan, as far as a copy's read-through takes one."""
    source: object
    verification: FieldsVerification | None = None


class Title:
    """One item (or extra) whose storage is the share under tmp_path."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
                 extra: bool = False, several: bool = True) -> None:
        self.monkeypatch, self.extra = monkeypatch, extra
        self.root = tmp_path / "katalog"
        work = self.root / ".work"
        name = f"extra-{EXTRA}" if extra else ITEM
        self.inbox = work / "inbox" / name
        source = work / "incoming" / "clip.mkv"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"not a film")
        block = (extra_library if extra else item_library)(inboxDir=str(self.inbox))
        if several:
            block["storage"] = {"id": STORAGE_ID, "name": "media", "platform": PLATFORM,
                                "root": str(self.root)}
            mark(self.root)
        self.block = block
        self.catalog = Catalog(library=block)
        self.catalog.item["path"] = self.catalog.extra["path"] = str(source)
        self.refused: list[httpx.Response] = []       # answers to step writes, first
        self.record: httpx.Response | None = None     # the record's read, instead
        self.packages = tmp_path / "packages"
        self.ran = tmp_path / "ran"                   # who made a run, one pid a line
        self.during: list[Callable[[Path], None]] = []
        self.said: Callable[[str], None] | None = None
        monkeypatch.setattr(worker, "_run_one", self._run)

    def _run(self, item, client, inbox: Path, _settings) -> bool:
        client.upsert_step(item.id, "in_progress")
        with open(self.ran, "a") as f:
            f.write(f"{os.getpid()}\n")
        storage.make_inbox(inbox)
        (inbox / "v1.mkv").write_bytes(b"a rung")
        try:
            for hook in self.during:
                hook(inbox)
        except (TranscodeError, OSError) as e:
            worker._drop_inbox(inbox, item.id)
            storage.raise_if_storage("encode", e, reads=Path(item.path), writes=inbox)
            client.upsert_step(item.id, "failed", error=str(e)[:500], reason_code="other")
            return False
        (inbox / "renditions.json").write_text("{}")
        client.upsert_step(item.id, "done", details="made", reason_code="complete")
        return True

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and not request.url.path.endswith("/steps") \
                and self.record is not None and request.url.path != "/token":
            return self.record
        if request.method == "PUT" and self.refused \
                and json.loads(request.content)["status"] != "in_progress":
            return self.refused.pop(0)
        return self.catalog(request)

    def builders(self) -> list[int]:
        return [int(line) for line in self.ran.read_text().split()] if self.ran.exists() else []

    def run(self, **broker: object) -> Broker:
        stop = threading.Event()
        event = ({"eventId": "e1", "extraId": EXTRA, "parentId": ITEM, "type": "extra",
                  "status": "queued"} if self.extra else
                 {"eventId": "e1", "itemId": ITEM, "type": "movie", "status": "done"})
        made = Broker(event, stop)
        vars(made).update(broker)
        module = extras if self.extra else worker
        self.monkeypatch.setattr(module, "build_consumer", lambda *a, **k: made)
        self.monkeypatch.setattr(module, "build_producer", lambda *a, **k: made)
        client = KatalogClient(BASE, f"{BASE}/token", "worker", "not-a-secret")
        client._http = httpx.Client(transport=httpx.MockTransport(self._answer))
        loop = extras.run_extras_worker if self.extra else worker.run_worker
        loop(client, self.packages, "broker.test:9092", "group", "queued", "made", "PLAINTEXT",
             EncodeSettings(), stop)
        return made

    def reports(self) -> list[tuple[str, str | None]]:
        """Every step write that is no heartbeat, as (status, details)."""
        return [(body["status"], body.get("details")) for _, _, body in self.catalog.writes
                if body["status"] != "in_progress"]

    def files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")
                      if p.name != storage.MARK)


@pytest.fixture
def title(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Title:
    return Title(tmp_path, monkeypatch)


def waited_away(t: Title, broker: Broker) -> None:
    """The step waits for the storage, no failure, and the message is done."""
    assert t.reports() == [("pending", AWAY)]
    assert broker.committed == 1 and broker.produced == []


def _ended(pid: int) -> bool:
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------- one storage

@pytest.mark.parametrize("extra", [False, True])
def test_one_storage_is_as_before_and_several_make_the_same(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool) -> None:
    one = Title(tmp_path / "one", monkeypatch, extra=extra, several=False)

    def never(*_args: object) -> None:
        raise AssertionError("asked of one storage")

    with monkeypatch.context() as m:             # not one access more
        m.setattr(storage, "_read", never)
        m.setattr(storage, "flush", never)
        m.setattr(apart, "_Run", never)
        first = one.run()
    assert one.builders() == [os.getpid()] and first.committed == 1
    assert one.reports() == [("done", "made")] and len(first.produced) == 1

    several = Title(tmp_path / "several", monkeypatch, extra=extra)
    second = several.run()
    assert len(several.builders()) == 1 and several.builders() != [os.getpid()]
    assert several.files() == one.files()                        # the same paths
    assert several.catalog.writes == one.catalog.writes          # the same words
    assert second.produced == first.produced and second.committed == 1


def test_a_run_started_as_in_the_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not as a fork: what a run's process is started with reaches it."""
    real = worker._run_one
    monkeypatch.setattr(apart, "START_METHOD", "forkserver")
    monkeypatch.setattr(apart, "GRACE_SECONDS", 60.0)
    t = Title(tmp_path, monkeypatch)
    monkeypatch.setattr(worker, "_run_one", real)
    t.catalog.item["path"] = str(t.root / "not-there.mkv")
    broker = t.run()
    assert [(b["status"], "not-there.mkv" in b.get("error", ""))
            for _, _, b in t.catalog.writes] == [("failed", True)]
    assert broker.committed == 1


# ---------------------------------------------------------------- before a run

@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("reason", ["storage-away", "no-room"])
def test_a_503_that_says_it_waits_fails_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool, reason: str) -> None:
    t = Title(tmp_path, monkeypatch, extra=extra)
    t.record = httpx.Response(503, json={"error": "it waits for its storage", "reason": reason})
    broker = t.run()
    assert broker.committed == 1 and broker.rewound == 0
    assert t.catalog.writes == [] and t.builders() == [] and broker.produced == []


def test_any_other_503_keeps_the_message(title: Title) -> None:
    client = KatalogClient(BASE, f"{BASE}/token", "worker", "not-a-secret")
    client._http = httpx.Client(transport=httpx.MockTransport(title._answer))
    for body in ({"error": "starting"}, {"reason": "starting"}):
        title.record = httpx.Response(503, json=body)
        with pytest.raises(Unavailable):
            client.get_item(ITEM)
    title.record = httpx.Response(503, json={"reason": "no-room"})
    with pytest.raises(Waits):
        client.get_item(ITEM)


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("how", ["missing", "empty", "other platform", "other storage", "hangs",
                                 "garbage"])
def test_a_storage_that_is_not_there_gets_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, extra: bool) -> None:
    t = Title(tmp_path, monkeypatch, extra=extra)
    if how == "missing":
        (t.root / storage.MARK).unlink()
    elif how == "empty":
        for path in sorted(t.root.rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
    elif how == "other platform":
        mark(t.root, platform="another")
    elif how == "other storage":
        mark(t.root, storage_id="another")
    elif how == "garbage":
        (t.root / storage.MARK).write_text("{")
    elif how == "hangs":
        fifo = hang(t.root)
    before = t.files()
    monkeypatch.setattr(apart, "GRACE_SECONDS", 30.0)        # said at once, not after it
    began = time.monotonic()
    broker = t.run()
    assert time.monotonic() - began < 10
    waited_away(t, broker)
    assert t.builders() == [] and t.files() == before
    if how == "hangs":
        release(fifo)


def test_one_read_of_a_mark_is_out_at_a_time(title: Title) -> None:
    fifo = hang(title.root)
    reads = threading.active_count()
    for _ in range(3):
        title.run()
    assert title.reports() == [("pending", AWAY)] * 3
    assert threading.active_count() <= reads + 1
    release(fifo)
    assert storage._looks[str(title.root)].done.wait(30)   # the read that was out is over
    mark(title.root)
    title.run()
    assert title.reports()[-1] == ("done", "made")


# ---------------------------------------------------------------- under a run

@pytest.mark.parametrize("how", ["missing", "hangs"])
def test_a_storage_that_goes_under_a_run_ends_it(title: Title, how: str) -> None:
    def goes(_inbox: Path) -> None:
        tool = subprocess.Popen(["sleep", "60"])
        (title.root.parent / "tool").write_text(str(tool.pid))
        if how == "missing":
            (title.root / storage.MARK).unlink()
        else:
            hang(title.root)
        time.sleep(600)                              # a call that does not return

    title.during.append(goes)
    began = time.monotonic()
    broker = title.run()
    took = time.monotonic() - began
    assert apart.GRACE_SECONDS <= took < 30
    waited_away(title, broker)
    [run] = title.builders()
    assert _ended(run) and _ended(int((title.root.parent / "tool").read_text()))
    assert (title.inbox / "v1.mkv").is_file()        # nothing is cleaned on it
    assert apart._lingering.get(STORAGE_ID, []) == []
    if how == "hangs":
        release(title.root / storage.MARK)


def test_a_storage_that_comes_back_in_time_is_waited_for(title: Title) -> None:
    def blinks(_inbox: Path) -> None:
        kept = title.root / "kept-mark"
        os.rename(title.root / storage.MARK, kept)
        time.sleep(0.5)
        os.rename(kept, title.root / storage.MARK)

    title.during.append(blinks)
    broker = title.run()
    assert title.reports() == [("done", "made")] and len(broker.produced) == 1


def test_a_tool_that_is_slow_is_no_storage_that_is_away(title: Title) -> None:
    title.during.append(lambda _inbox: time.sleep(apart.GRACE_SECONDS * 2))
    title.run()
    assert title.reports() == [("done", "made")]


@pytest.mark.parametrize("times", [0.8, 1.4])
def test_a_mark_that_answers_late_each_time_is_a_storage_that_is_there(
        title: Title, monkeypatch: pytest.MonkeyPatch, times: float) -> None:
    """Slow is not away: under a run, a read that is over its limit counts all
    the same once it answers."""
    real, loop, seconds = storage._read, os.getpid(), storage.MARK_SECONDS * times
    slow = title.root.parent / "slow"

    def read(root: str) -> tuple:
        if os.getpid() == loop and slow.exists():
            time.sleep(seconds)
        return real(root)

    def works(_inbox: Path) -> None:
        slow.touch()
        time.sleep(apart.GRACE_SECONDS * 3)
        slow.unlink()

    monkeypatch.setattr(storage, "_read", read)
    title.during.append(works)
    title.run()
    assert title.reports() == [("done", "made")]


def test_a_mark_seen_again_ends_the_absence(title: Title) -> None:
    """Gone for longer than the grace in all, never at a stretch."""
    def blinks(_inbox: Path) -> None:
        kept = title.root / "kept-mark"
        for _ in range(3):
            os.rename(title.root / storage.MARK, kept)
            time.sleep(apart.GRACE_SECONDS * 0.6)
            os.rename(kept, title.root / storage.MARK)
            time.sleep(apart.PROBE_SECONDS * 4)

    title.during.append(blinks)
    title.run()
    assert title.reports() == [("done", "made")]


# ---------------------------------------------------------------- the mark

def test_a_read_that_was_out_already_is_no_answer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whoever asks waits for it, and then reads the mark itself."""
    of = storage.Storage(STORAGE_ID, "media", PLATFORM, str(tmp_path))
    held, reads, first_said = threading.Event(), [], []

    def read(_root: str) -> tuple:
        reads.append(None)
        if len(reads) == 1:
            held.wait(10)
            return {"platform": PLATFORM, "storage": STORAGE_ID}, None
        return None, ""                                  # gone since

    monkeypatch.setattr(storage, "_read", read)
    monkeypatch.setattr(storage, "MARK_SECONDS", 10.0)
    first = threading.Thread(target=lambda: first_said.append(storage.fault(of)))
    first.start()
    while not reads:
        time.sleep(0.01)
    threading.Timer(0.2, held.set).start()
    assert storage.fault(of) == "its mark is not there" and len(reads) == 2
    first.join(10)
    assert first_said == [None]


def test_the_volume_is_asked_for_its_room_after_the_mark(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A share's client may answer the mark from its cache, the room never."""
    mark(tmp_path)
    of = storage.Storage(STORAGE_ID, "media", PLATFORM, str(tmp_path))
    asked: list[str] = []
    read_bytes, statvfs = Path.read_bytes, os.statvfs

    def stale(root: str) -> os.statvfs_result:
        asked.append("room")
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), root)

    monkeypatch.setattr(Path, "read_bytes", lambda p: asked.append("mark") or read_bytes(p))
    monkeypatch.setattr(os, "statvfs", lambda root: asked.append("room") or statvfs(root))
    assert storage.mark_fault(of) is None and asked == ["mark", "room"]
    monkeypatch.setattr(os, "statvfs", stale)
    assert "can't be read" in storage.mark_fault(of)


# ---------------------------------------------------------------- the flush

def test_every_file_and_folder_of_the_handoff_reaches_the_disk(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inbox = tmp_path / "inbox"
    (inbox / "first").mkdir(parents=True)
    (inbox / "v1.mkv").write_bytes(b"x")
    (inbox / "first" / "v2.mkv").write_bytes(b"x")
    flushed: list[int] = []
    real = os.fsync

    def fsync(fd: int) -> None:
        flushed.append(os.fstat(fd).st_ino)
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    storage.flush(inbox)
    assert set(flushed) == {p.stat().st_ino for p in [inbox, *inbox.rglob("*")]}


def test_a_folder_that_cannot_be_listed_fails_the_flush(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "first").mkdir()
    real = os.scandir

    def scandir(path: str = ".") -> object:
        if str(path).endswith("first"):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(OSError):
        storage.flush(tmp_path)


@pytest.mark.parametrize("gone", [False, True])
def test_a_run_that_fails_with_its_storage_gone_is_no_failure(title: Title, gone: bool) -> None:
    """An empty mount answers at once: an error, not a hang."""
    def fails(_inbox: Path) -> None:
        if gone:
            (title.root / storage.MARK).unlink()
        raise TranscodeError("ffmpeg exited 1: No such file or directory")

    title.during.append(fails)
    broker = title.run()
    if gone:
        waited_away(title, broker)
    else:
        assert [status for status, _ in title.reports()] == ["failed"]


def test_an_error_after_an_absence_waits(title: Title) -> None:
    """Also one the run does not handle: it met an empty mount."""
    def fails_once(_inbox: Path) -> None:
        flag = title.root.parent / "failed"
        if flag.exists():
            return
        flag.touch()
        kept = title.root / "kept-mark"
        os.rename(title.root / storage.MARK, kept)
        threading.Timer(0.6, os.rename, (kept, title.root / storage.MARK)).start()
        raise RuntimeError("nothing where the title was")

    title.during.append(fails_once)
    broker = title.run()
    assert title.reports() == [("done", "made")] and len(title.builders()) == 2
    assert broker.rewound == 1 and broker.committed == 1


def test_a_storage_back_after_a_failed_run_is_tried_again(title: Title) -> None:
    def fails_once(_inbox: Path) -> None:
        flag = title.root.parent / "failed"
        if flag.exists():
            return
        flag.touch()
        kept = title.root / "kept-mark"
        os.rename(title.root / storage.MARK, kept)
        threading.Timer(0.6, os.rename, (kept, title.root / storage.MARK)).start()
        raise TranscodeError("ffmpeg exited 1: No such file or directory")

    title.during.append(fails_once)
    broker = title.run()
    assert title.reports() == [("done", "made")] and len(title.builders()) == 2
    assert broker.rewound == 1 and broker.committed == 1


def test_a_message_that_waits_for_a_storage_that_goes_is_put_off(title: Title) -> None:
    def fails(_inbox: Path) -> None:
        raise storage.StorageFailed("encode: Input/output error", writes=title.inbox)

    title.during.append(fails)
    broker = title.run(on_rewind=lambda: (title.root / storage.MARK).unlink(missing_ok=True))
    waited_away(title, broker)
    assert len(title.builders()) == 1


def test_a_look_of_the_loop_s_own_that_does_not_return_is_given_up(
        title: Title, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed run the loop looks whether the storage takes a write."""
    held = threading.Event()

    def unwritable(_folder: Path) -> None:
        (title.root / storage.MARK).unlink()
        held.wait(30)                                # a write that does not return

    def fails(_inbox: Path) -> None:
        raise storage.StorageFailed("encode: Input/output error", writes=title.inbox)

    monkeypatch.setattr(storage, "unwritable", unwritable)
    title.during.append(fails)
    broker = title.run()
    waited_away(title, broker)
    mark(title.root)                                 # back, with the look still out
    title.during.clear()
    title.run()
    assert title.reports() == [("pending", AWAY)] * 2 and len(title.builders()) == 1
    [still_there] = apart._lingering[STORAGE_ID]
    held.set()
    still_there.__self__.join(10)
    title.run()
    assert title.reports()[-1] == ("done", "made")


def test_a_run_whose_process_ends_by_itself_is_made_again(title: Title) -> None:
    def dies_once(_inbox: Path) -> None:
        flag = title.root.parent / "died"
        if not flag.exists():
            flag.touch()
            os.kill(os.getpid(), signal.SIGKILL)

    title.during.append(dies_once)
    broker = title.run()
    assert title.reports() == [("done", "made")] and len(title.builders()) == 2
    assert broker.rewound == 1


@pytest.mark.parametrize("extra", [False, True])
def test_a_run_whose_process_ends_by_itself_each_time_fails_its_title(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool) -> None:
    t = Title(tmp_path, monkeypatch, extra=extra)
    t.during.append(lambda _inbox: os.kill(os.getpid(), signal.SIGKILL))
    broker = t.run(polls=12)
    [(_, _, said)] = [w for w in t.catalog.writes if w[2]["status"] != "in_progress"]
    assert said["status"] == "failed" and "without a word, 3 times" in said["error"]
    assert len(t.builders()) == 3 and broker.committed == 1 and broker.produced == []


def test_a_run_s_own_bug_fails_its_title(title: Title) -> None:
    def bug(_inbox: Path) -> None:
        raise RuntimeError("a bug of ours")

    title.during.append(bug)
    broker = title.run()
    [(_, path, said)] = [w for w in title.catalog.writes if "status" not in w[2]]
    assert path.endswith(f"/items/{ITEM}/fail")
    assert said == {"reason": "worker bug: a bug of ours", "reasonCode": "other"}
    assert len(title.builders()) == 1 and broker.committed == 1 and broker.produced == []


def test_a_run_that_does_not_end_stays_on_the_books(
        title: Title, monkeypatch: pytest.MonkeyPatch) -> None:
    def goes(_inbox: Path) -> None:
        (title.root / storage.MARK).unlink()
        time.sleep(600)

    real = apart._group_left
    monkeypatch.setattr(apart, "KILL_SECONDS", 0.2)
    monkeypatch.setattr(apart, "_group_left", lambda _pid: True)
    title.during.append(goes)
    title.run()
    assert len(apart._lingering[STORAGE_ID]) == 1
    mark(title.root)                             # back, with the run still there
    title.during.clear()
    title.run()
    assert title.reports() == [("pending", AWAY)] * 2 and len(title.builders()) == 1
    monkeypatch.setattr(apart, "_group_left", real)
    title.run()
    assert title.reports()[-1] == ("done", "made")


def test_a_result_the_catalog_has_not_taken_is_sent_again(title: Title) -> None:
    title.refused.append(httpx.Response(503, json={"error": "starting"}))
    broker = title.run()
    assert title.reports() == [("done", "made")] and len(title.builders()) == 1
    assert broker.rewound == 1 and len(broker.produced) == 1 and broker.committed == 1


def test_an_ffmpeg_that_will_not_die_makes_the_pod_unhealthy(title: Title) -> None:
    title.during.append(lambda _inbox: ffmpeg._UNKILLED.append("ffmpeg had not died"))
    title.run()
    assert title.builders() != [os.getpid()]
    assert ffmpeg.unkillable() == "ffmpeg had not died"


# ---------------------------------------------------------------- no room

@pytest.mark.parametrize("what", ["ENOSPC", "EDQUOT", "ffmpeg's words"])
def test_a_write_without_room_waits_and_leaves_nothing(
        title: Title, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    # the storage is short of room for as long as what the run wrote is on it
    monkeypatch.setattr(storage, "free_bytes",
                        lambda _root: 0 if (title.inbox / "v1.mkv").exists() else 1 << 40)

    def full(inbox: Path) -> None:
        if what == "ffmpeg's words":
            raise TranscodeError("libx265 exited 1: av_interleaved_write_frame(): "
                                 "No space left on device")
        number = errno.ENOSPC if what == "ENOSPC" else errno.EDQUOT
        raise OSError(number, os.strerror(number), str(inbox / "v1.mkv"))

    title.during.append(full)
    broker = title.run()
    assert title.reports() == [("pending", NO_ROOM)] and not title.inbox.exists()
    assert broker.committed == 1 and broker.produced == []


def test_what_a_run_without_room_wrote_is_taken_away(
        title: Title, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also where the write that failed is none the run handles itself."""
    monkeypatch.setattr(storage, "free_bytes", lambda _root: 0)

    def full(item: object, client: object, inbox: Path, _settings: object) -> bool:
        client.upsert_step(item.id, "in_progress")
        storage.make_inbox(inbox)
        (inbox / "v1.mkv").write_bytes(b"a rung")
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(worker, "_run_one", full)
    title.run()
    assert title.reports() == [("pending", NO_ROOM)] and not title.inbox.exists()


@pytest.mark.parametrize("named", [None, os.path.join(tempfile.gettempdir(), "x")])
def test_a_full_temporary_folder_is_no_full_storage(
        title: Title, monkeypatch: pytest.MonkeyPatch, named: str | None) -> None:
    """A write's own error names no file: only the storage's figures tell."""
    monkeypatch.setattr(storage, "free_bytes", lambda _root: storage.ROOM_BYTES)

    def full(_inbox: Path) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), *filter(None, [named]))

    title.during.append(full)
    title.run()
    assert [status for status, _ in title.reports()] == ["failed"]


def test_a_full_storage_is_one_whatever_else_the_tool_says(
        title: Title, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "free_bytes", lambda _root: storage.ROOM_BYTES - 1)
    said = (f"libx265 exited 228: Output #1, null, to {tempfile.gettempdir()}/verify/raw.txt\n"
            f"[matroska] Error writing trailer of v1.mkv: {os.strerror(errno.ENOSPC)}")

    def full(_inbox: Path) -> None:
        raise TranscodeError(said)

    title.during.append(full)
    title.run()
    assert title.reports() == [("pending", NO_ROOM)]


def test_the_room_is_looked_at_while_an_encode_s_partials_are_there(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ffmpeg's failed run is removed before anyone reads what it said."""
    on_a_storage(tmp_path, monkeypatch)
    rung = SimpleNamespace(id="v0", encoder="libx265", mode="encode", width=720, height=576)
    out = ffmpeg.EncodeOutput(rung=rung, partial=tmp_path / "v1.mkv.partial",
                              final=tmp_path / "v1.mkv")
    monkeypatch.setattr(storage, "free_bytes",
                        lambda _root: 0 if out.partial.exists() else 1 << 40)
    said = f"Error writing trailer: {os.strerror(errno.ENOSPC)}"

    def run(args: list[str]) -> tuple:
        out.partial.write_bytes(b"cut short")
        return subprocess.CompletedProcess(args, 228, "", said), False

    monkeypatch.setattr(ffmpeg, "_run_watched", run)
    with pytest.raises(TranscodeError) as failed:
        ffmpeg.run_encode(["ffmpeg"], [out], log_label=ITEM)
    assert not out.partial.exists() and storage.no_room(failed.value)
    # the storage has room again: the next tool's run is judged by itself
    monkeypatch.setattr(storage, "free_bytes", lambda _root: 1 << 40)
    with pytest.raises(TranscodeError) as again:
        ffmpeg.run_encode(["ffmpeg"], [out], log_label=ITEM)
    assert not storage.no_room(again.value)


def test_what_does_not_reach_the_disk_is_not_reported(
        title: Title, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(_fd: int) -> None:
        raise OSError(errno.EDQUOT, os.strerror(errno.EDQUOT))

    monkeypatch.setattr(storage, "free_bytes", lambda _root: 0)
    title.during.append(lambda _inbox: monkeypatch.setattr(os, "fsync", full))
    broker = title.run()
    assert title.reports() == [("pending", NO_ROOM)] and broker.produced == []
    assert not title.inbox.exists()


@pytest.mark.parametrize("number", [errno.EIO, errno.EDQUOT])
def test_a_handoff_that_did_not_all_reach_the_disk_is_not_left(
        title: Title, monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    """The storage fails the flush, or a quota does that its figures do not
    show: no packager finds what was written."""
    def fails(_fd: int) -> None:
        raise OSError(number, os.strerror(number))

    monkeypatch.setattr(storage, "free_bytes", lambda _root: 1 << 40)
    title.during.append(lambda _inbox: monkeypatch.setattr(os, "fsync", fails))
    broker = title.run(polls=6)
    assert ("done", "made") not in title.reports() and broker.produced == []
    assert not title.inbox.exists()
    if number == errno.EDQUOT:                        # an ordinary failure
        [(_, _, said)] = [w for w in title.catalog.writes if w[2]["status"] != "in_progress"]
        assert said["status"] == "failed" and said["error"].startswith("handoff: ")
        assert broker.committed == 1


# ---------------------------------------------------------------- no lesser result

def on_a_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """This process as a run's on the storage under tmp_path. Returns what takes
    its mark away for a moment."""
    mark(tmp_path)
    monkeypatch.setattr(storage, "current",
                        storage.Storage(STORAGE_ID, "media", PLATFORM, str(tmp_path)))

    def goes() -> None:
        aside = tmp_path / "aside"
        (tmp_path / storage.MARK).rename(aside)
        threading.Timer(0.6, aside.rename, (tmp_path / storage.MARK,)).start()

    return goes


@pytest.mark.parametrize("codec", ["mpeg2video", "hevc"])
@pytest.mark.parametrize("how", ["no room", "away"])
def test_a_second_encode_the_storage_fails_is_no_done_title(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, how: str) -> None:
    """The whole says otherwise than the sample and the title is made again:
    where the storage fails that encode, the first package does not stand."""
    goes = on_a_storage(tmp_path, monkeypatch)
    if how == "no room":
        monkeypatch.setattr(storage, "free_bytes", lambda _root: 0)
    real, outcomes = worker._process_one, []

    class Pipe:
        def send(self, _what: object) -> None:
            pass

    def one(item, _steps, inbox: Path, settings) -> bool:
        encode = worker.run_encode

        def fails(*args: object, **kwargs: object) -> object:
            try:
                return encode(*args, **kwargs)
            except TranscodeError:
                if how == "no room":
                    raise TranscodeError("ffmpeg exited 228: No space left on device") from None
                goes()
                raise TranscodeError("ffmpeg exited 1: No such file or directory") from None

        monkeypatch.setattr(worker, "run_encode", fails)
        monkeypatch.setattr(worker, "_process_one", real)
        outcomes.append(apart._run_here(Pipe(), item, inbox, settings))
        return False

    monkeypatch.setattr(worker, "_process_one", one)
    Run(tmp_path, monkeypatch, codec, [REFUSED], (2,) if codec == "mpeg2video" else (1,))
    assert outcomes[0][0] == ("no-room" if how == "no room" else "storage"), outcomes


@pytest.mark.parametrize("gone", [False, True])
def test_a_fields_examination_that_failed_with_the_storage_gone_is_no_verdict(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: bool) -> None:
    """A source that could not be examined is made the safe way; not one whose
    storage was away."""
    goes = on_a_storage(tmp_path, monkeypatch)
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"not a film")

    def window(*_args: object) -> tuple:
        if gone and (tmp_path / storage.MARK).exists():
            goes()
        return FieldsWindow(failed=True), "exit 1"

    monkeypatch.setattr(ffmpeg, "_idet_window", window)
    probe = {"duration_ms": 600_000, "video_index": 0,
             "video": {"codec_name": "mpeg2video", "width": 720, "height": 576,
                       "avg_frame_rate": "25/1", "field_order": "tt"}}
    if gone:
        with pytest.raises(storage.StorageFailed, match="was away"):
            ffmpeg.examine_fields(source, probe)
    else:
        assert ffmpeg.examine_fields(source, probe).by == "failed"


@pytest.mark.parametrize("gone", [False, True])
def test_a_read_through_cut_short_with_the_storage_gone_is_no_verdict(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: bool) -> None:
    goes = on_a_storage(tmp_path, monkeypatch)

    def short(*_args: object) -> FieldsVerification:
        if gone:
            goes()
        return FieldsVerification(ok=False, why="the read-through exit 1", complete=False,
                                  sample_done="none", sample_found="progressive")

    monkeypatch.setattr(worker, "verify_copy", short)
    monkeypatch.setattr(worker, "read_of", lambda *_args: None)
    monkeypatch.setattr(worker, "_log_verification", lambda *_args: None)
    item = SimpleNamespace(id=ITEM, path=str(tmp_path / "clip.mkv"))
    plan = Planned(source=SimpleNamespace(fps=25.0))
    if gone:
        with pytest.raises(storage.StorageFailed, match="was away"):
            worker._copy_read_through(item, plan, {})
    else:
        assert worker._copy_read_through(item, plan, {}).verification.complete is False


# ---------------------------------------------------------------- deletions

def test_a_deletion_asks_for_the_mark_right_before(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inbox = tmp_path / "inbox" / ITEM
    inbox.mkdir(parents=True)
    (inbox / "prepared.mkv").write_bytes(b"x")
    (inbox / "renditions.json").write_text("{}")
    monkeypatch.setattr(storage, "current",
                        storage.Storage(STORAGE_ID, "media", PLATFORM, str(tmp_path)))
    for make in (lambda: None, lambda: mark(tmp_path, platform="another")):
        make()
        worker._drop_inbox(inbox, ITEM)
        with pytest.raises(OSError, match="is away"):
            worker._remove_old_top(inbox)
        assert (inbox / "prepared.mkv").is_file() and (inbox / "renditions.json").is_file()
    mark(tmp_path)
    worker._drop_inbox(inbox, ITEM)
    assert not inbox.exists()


# ---------------------------------------------------------------- the record

@pytest.mark.parametrize("extra", [False, True])
def test_an_inbox_off_its_storage_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool) -> None:
    t = Title(tmp_path, monkeypatch, extra=extra)
    t.block["storage"]["root"] = str(t.root / "movies")
    t.run()
    [(_, _, said)] = t.catalog.writes
    assert said["status"] == "failed" and "is not on its storage" in said["error"]
    assert t.builders() == []


def test_a_storage_that_names_no_root_is_refused(title: Title) -> None:
    del title.block["storage"]["root"]
    title.run()
    [(_, _, said)] = title.catalog.writes
    assert said["status"] == "failed" and "names no root" in said["error"]
