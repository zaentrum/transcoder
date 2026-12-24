"""The inbox's folders (README "Inbox"): a share that is gone leaves an empty
mount point, or none, and nothing is made in it; the message waits. A new
installation has no store folder yet and is made one.

The share is a folder; its server going away is its content moved aside, and
coming back is the content moved back. The sources lie elsewhere."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import httpx
import pytest
from test_encode_real import StubKatalog, _ffmpeg_major, _make_clip
from test_redelivery import BASE, ITEM, Broker, Catalog, event

from transcoder import renditions, storage, worker
from transcoder.decision import CPU_ENCODERS, parse_ladder
from transcoder.ffmpeg import EncodeSettings, TranscodeError
from transcoder.katalog import ClaimedItem, KatalogClient
from transcoder.storage import StorageFailed

needs_ffmpeg = pytest.mark.skipif(_ffmpeg_major() < 7, reason="needs ffmpeg >= 7")

SETTINGS = EncodeSettings(
    encoders=CPU_ENCODERS, ladder=parse_ladder("source:hevc,360p"), x264_preset="ultrafast",
    x265_preset="ultrafast", segment_seconds=2)

# Where each layout has its inbox, below the share.
INBOXES = {
    "legacy": Path("packages", "_inbox", ITEM),
    "legacy extra": Path("packages", "_inbox", f"extra-{ITEM}"),
    "v2": Path(".work", "inbox", ITEM),
}


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_clip(tmp_path_factory.mktemp("src") / "clip.mkv",
                      ["-c:v", "mpeg4", "-q:v", "5"], seconds=4, size="640x360")


def share(tmp_path: Path) -> Path:
    """A mounted share that holds something, the store's folder not on it."""
    root = tmp_path / "katalog"
    (root / "media").mkdir(parents=True)
    return root


def gone(root: Path, *, mount_point: bool = True) -> None:
    root.rename(root.with_name("away"))
    if mount_point:
        root.mkdir()


def back(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)
    root.with_name("away").rename(root)


def left(root: Path) -> list[Path]:
    """What is in the bare mount point."""
    return sorted(root.rglob("*")) if root.exists() else []


def item(path: Path) -> ClaimedItem:
    return ClaimedItem(id=ITEM, type="movie", title="Clip", year=2020, duration_ms=4_000,
                       path=str(path))


# ------------------------------------------------------------ the writers


@pytest.mark.parametrize("layout", INBOXES)
@pytest.mark.parametrize("mount_point", [True, False])
def test_a_contract_is_not_written_into_a_share_that_is_gone(
    tmp_path: Path, layout: str, mount_point: bool,
) -> None:
    root = share(tmp_path)
    gone(root, mount_point=mount_point)
    assert storage.store_missing(root / INBOXES[layout]).startswith("folder missing: ")
    with pytest.raises(FileNotFoundError):
        renditions.write_contract(root / INBOXES[layout], {})
    assert left(root) == []
    assert root.exists() is mount_point


@pytest.mark.parametrize("layout", INBOXES)
def test_a_new_share_gets_the_folders(tmp_path: Path, layout: str) -> None:
    inbox = share(tmp_path) / INBOXES[layout]
    renditions.write_contract(inbox, {"a": 1})
    assert json.loads((inbox / "renditions.json").read_text()) == {"a": 1}


def test_a_store_that_is_there_and_empty_is_used(tmp_path: Path) -> None:
    # A volume mounted at the store itself, or a folder made by hand.
    store = tmp_path / "katalog" / "packages"
    store.mkdir(parents=True)
    renditions.write_contract(store / "_inbox" / ITEM, {})
    assert (store / "_inbox" / ITEM / "renditions.json").is_file()


def test_a_store_that_is_there_is_used_where_the_share_cannot_be_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = share(tmp_path) / "packages"
    store.mkdir()

    def refused(_path: Path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", refused)
    assert storage.store_missing(store / "_inbox" / ITEM) is None


def test_a_store_that_goes_between_two_levels_is_not_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = share(tmp_path)
    (root / "packages").mkdir()
    real = Path.mkdir

    went: list[Path] = []

    def it_goes_then(folder: Path, *args: object, **kw: object) -> None:
        if not went and root in folder.parents:    # at the first folder asked for
            went.append(folder)
            gone(root)
        real(folder, *args, **kw)

    monkeypatch.setattr(Path, "mkdir", it_goes_then)
    with pytest.raises(FileNotFoundError):
        storage.make_inbox(root / INBOXES["legacy"])
    assert left(root) == []


def test_a_store_that_cannot_be_looked_at_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The loop asks this outside any run: it must answer, not raise.
    def stale(_path: Path) -> bool:
        raise OSError(116, "Stale file handle")

    monkeypatch.setattr(Path, "exists", stale)
    failed = storage.StoreMissing("x", tmp_path / INBOXES["v2"])
    assert "Stale file handle" in failed.still()


# ---------------------------------------------------------------- the run


@needs_ffmpeg
@pytest.mark.parametrize("layout", INBOXES)
def test_a_run_waits_for_its_share_and_converts_once_it_is_back(
    tmp_path: Path, clip: Path, layout: str,
) -> None:
    root = share(tmp_path)
    inbox = root / INBOXES[layout]
    gone(root)
    client = StubKatalog()
    with pytest.raises(StorageFailed) as raised:
        worker._process_one(item(clip), client, inbox, SETTINGS)
    failed = raised.value
    assert client.steps == [] and left(root) == []
    assert not failed.moment          # waited for, however long
    assert failed.still() == (f"folder missing: {root / INBOXES[layout].parts[0]} "
                              f"(check the mount: {root} is empty or not there)")
    assert left(root) == []
    back(root)
    assert failed.still() is None
    assert worker._process_one(item(clip), client, inbox, SETTINGS)
    assert [s for s, _ in client.steps] == ["in_progress", "done"]
    assert {p.name for p in inbox.iterdir()} == {"prepared.mkv", "v1.mkv", "renditions.json"}


@needs_ffmpeg
def test_a_source_that_went_with_the_share_is_no_missing_file(tmp_path: Path, clip: Path) -> None:
    root = share(tmp_path)
    src = Path(shutil.copy(clip, root / "media" / "clip.mkv"))
    gone(root)
    client = StubKatalog()
    with pytest.raises(StorageFailed):
        worker._process_one(item(src), client, root / INBOXES["legacy"], SETTINGS)
    assert client.steps == []


@needs_ffmpeg
def test_a_share_that_goes_during_the_encode_fails_no_title(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = share(tmp_path)

    def encode(*_args: object, **_kw: object):
        gone(root)
        raise TranscodeError("ffmpeg exited 1: No such file or directory")

    monkeypatch.setattr(worker, "run_encode", encode)
    client = StubKatalog()
    with pytest.raises(StorageFailed):
        worker._process_one(item(clip), client, root / INBOXES["legacy"], SETTINGS)
    assert [s for s, _ in client.steps] == ["in_progress"]
    assert left(root) == []


@needs_ffmpeg
@pytest.mark.parametrize("when", ["before ffmpeg starts", "before the handoff"])
def test_a_share_that_goes_during_a_run_gets_nothing_made(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch, when: str,
) -> None:
    root = share(tmp_path)
    real = worker.run_encode

    def encode(*args: object, **kw: object):
        if when == "before ffmpeg starts":
            gone(root)
        made = real(*args, **kw)
        gone(root)
        return made

    monkeypatch.setattr(worker, "run_encode", encode)
    client = StubKatalog()
    with pytest.raises(StorageFailed) as raised:
        worker._process_one(item(clip), client, root / INBOXES["legacy"], SETTINGS)
    assert [s for s, _ in client.steps] == ["in_progress"]
    assert left(root) == []
    back(root)
    assert raised.value.still() is None
    monkeypatch.setattr(worker, "run_encode", real)
    assert worker._process_one(item(clip), client, root / INBOXES["legacy"], SETTINGS)
    assert client.steps[-1][0] == "done"


# ----------------------------------------------------------- the messages


@needs_ffmpeg
def test_the_message_waits_uncommitted_and_is_converted_once(
    tmp_path: Path, clip: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = share(tmp_path)
    gone(root)
    stop = threading.Event()
    broker = Broker([event()], stop)
    delivered = broker.pending[0]
    delivered.topic = lambda: "stube.catalog.item.analyzed"
    waited: list[int] = []

    def seek(_to: object) -> None:
        broker.pending.insert(0, delivered)

    def pause(_timeout: float | None = None) -> bool:
        waited.append(len(broker.committed))
        if len(waited) == 6:          # more often than a title is run again for a moment
            back(root)
        return stop.is_set()

    catalog = Catalog({})
    broker.seek = seek
    monkeypatch.setattr(stop, "wait", pause)
    monkeypatch.setattr(worker, "build_consumer", lambda *a, **k: broker)
    monkeypatch.setattr(worker, "build_producer", lambda *a, **k: broker)
    monkeypatch.setattr(worker, "parse_item_id", lambda _raw: ITEM)
    real = worker._process_one
    monkeypatch.setattr(worker, "_process_one",
                        lambda i, c, inbox, s: real(item(clip), c, inbox, s))
    client = KatalogClient(BASE, f"{BASE}/token", "worker", "not-a-secret")
    client._http = httpx.Client(transport=httpx.MockTransport(catalog))
    worker.run_worker(client, root / "packages", "broker.test:9092", "transcoder-workers",
                      "stube.catalog.item.analyzed", "stube.catalog.item.transcoded",
                      "PLAINTEXT", SETTINGS, stop)
    written = [body["status"] for _m, _p, body in catalog.writes]
    assert "failed" not in written and written[-1] == "done"
    assert written.count("done") == 1
    assert waited == [0] * 6 and broker.committed == [0]
    assert len(broker.produced) == 1
    assert (root / INBOXES["legacy"] / "prepared.mkv").is_file()
