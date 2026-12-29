"""A catalog that names files by volume and path (zaentrum#946), against this transcoder's
own mount table: the share is mounted at another place than any catalog's, each run opens
the files it opened before, and what goes back is names.

test_one_storage_golden.py holds the run with a catalog that sends no names."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import structlog
from test_inbox import EXTRA, ITEM
from test_one_storage_golden import GOLDEN, SCENARIOS, World, _encoder

from transcoder import apart, config, main, mounts, storage
from transcoder.katalog import RECORD_OPENED, RECORD_PLACES

HEADER = {"Zaentrum-File-Names": "1"}


def named(body: dict, root: str, volume: str = "media") -> dict:
    """`body` as a catalog that names files answers it: every path below `root` a name of
    `volume`."""
    def turned(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: turned(v) for k, v in value.items()}
        if isinstance(value, list):
            return [turned(v) for v in value]
        if isinstance(value, str) and (value == root or value.startswith(root + "/")):
            return f"{volume}:/{value[len(root) + 1:]}"
        return value

    return turned(body)


class NamedWorld(World):
    """The golden test's world, its catalog answering with names."""

    volume = "media"

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__(tmp_path, monkeypatch)
        self.asked: list[str | None] = []

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return super()._answer(request)
        self.asked.append(request.headers.get("Zaentrum-File-Names"))
        answer = super()._answer(request)
        if request.method != "GET" or request.url.path.endswith("/steps"):
            return answer
        body = named(json.loads(answer.content), str(self.share), self.volume)
        return httpx.Response(200, json=body, headers=HEADER)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("MEDIA_VOLUMES", raising=False)
    monkeypatch.setattr(mounts, "_said", threading.local())
    monkeypatch.setattr(mounts, "_last", False)
    yield
    structlog.reset_defaults()


def _listen(w: World) -> None:
    main._configure_logging()
    before = structlog.get_config()
    kept = [p for p in before["processors"][:-1]
            if not isinstance(p, structlog.processors.TimeStamper)]

    def keep(_logger: Any, _method: str, event: dict) -> dict:
        w.said.append(["log", json.loads(json.dumps(event, default=str))])
        raise structlog.DropEvent

    structlog.configure(processors=[*kept, keep], wrapper_class=before["wrapper_class"])


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: type[World]) -> World:
    monkeypatch.setenv("MEDIA_VOLUMES", f"media={tmp_path / 'katalog'}")
    w = kind(tmp_path, monkeypatch)
    _listen(w)
    return w


def _by_names(entries: list) -> list:
    """What the golden file holds, with the names a catalog that answers with names hears
    and the log writes; the files renamed, removed and left are the same."""
    out = []
    for entry in entries:
        if entry[0] in ("request", "log"):
            text = json.dumps(entry).replace("{tmp}/katalog/", "media:/")
            entry = json.loads(text.replace("{tmp}/katalog", "media:/"))
        out.append(entry)
    return out


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.__name__ for s in SCENARIOS])
def test_names_make_the_same_run_and_come_back_as_names(
    scenario: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    scenario(w, monkeypatch)
    said = json.loads(w.text())
    golden = json.loads(GOLDEN.read_text())[scenario.__name__]
    assert said == _by_names(golden)
    assert w.asked and set(w.asked) == {"1"}                # every request asks for names
    spoken = json.dumps([e for e in w.said if e[0] in ("request", "log")], default=str)
    assert f"{w.share}/" not in spoken                      # no path of this container


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.__name__ for s in SCENARIOS])
def test_an_answer_without_the_header_is_used_as_before_with_a_table(
    scenario: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, World)
    scenario(w, monkeypatch)
    assert json.loads(w.text()) == json.loads(GOLDEN.read_text())[scenario.__name__]


# ------------------------------------------- what can't be opened

def _tree(root: Path) -> dict[str, bytes | str]:
    return {str(p.relative_to(root)): (os.readlink(p) if p.is_symlink() else p.read_bytes())
            for p in sorted(root.rglob("*")) if p.is_symlink() or p.is_file()}


def _refused(w: World, monkeypatch: pytest.MonkeyPatch, **record: Any) -> dict:
    """An item's and an extra's trigger over a record that says `record`: nothing is
    encoded, sent on, renamed or removed; what each step is told (the same of both)."""
    _encoder(monkeypatch, "mpeg2video")
    w.v2()
    w.old_handoff(w.inbox)
    w.item.update(record)
    w.extra.update(record)
    before = _tree(w.share)
    w.item_event()
    w.extra_event()
    assert _tree(w.share) == before
    assert not [e for e in w.said if e[0] in ("event", "unlink", "rmdir", "rmtree", "rename",
                                              "replace")]
    puts = [e[3] for e in w.said if e[0] == "request" and e[1] == "PUT"]
    assert len(puts) == 2 and puts[0] == puts[1], puts
    return puts[0]


def test_a_volume_this_transcoder_has_not_got_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    assert _refused(w, monkeypatch, path="fast:/clip.mkv") == {
        "status": "pending", "details": "waits_for=not-mounted:fast"}


def test_a_volume_of_the_default_table_that_is_not_mounted_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    monkeypatch.delenv("MEDIA_VOLUMES")
    assert _refused(w, monkeypatch, path="fast:/clip.mkv") == {
        "status": "pending", "details": "waits_for=not-mounted:fast"}


def test_a_volume_whose_folder_is_gone_is_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    monkeypatch.setenv("MEDIA_VOLUMES", f"media={w.share},fast={tmp_path / 'gone'}")
    assert _refused(w, monkeypatch, path="fast:/clip.mkv") == {
        "status": "pending", "details": "waits_for=storage-away"}


@pytest.mark.parametrize("name", ["media:/../clip.mkv", "clip.mkv", "Media:/clip.mkv"])
def test_a_name_that_is_none_fails_with_the_reason_and_no_name(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    assert _refused(w, monkeypatch, path=name) == {
        "status": "failed",
        "error": "worker record: a name in it is not a file's name (malformed)",
        "reasonCode": "other"}


def test_a_name_that_leads_out_of_the_volumes_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    elsewhere = tmp_path / "elsewhere.mkv"
    elsewhere.write_bytes(b"not the library's")
    os.symlink(elsewhere, w.share / "out.mkv")
    assert _refused(w, monkeypatch, path="media:/out.mkv") == {
        "status": "failed",
        "error": "worker record: a name in it leads out of the volumes this transcoder "
                 "reads (outside)", "reasonCode": "other"}


def test_an_inbox_on_a_volume_it_has_not_got_waits_and_is_not_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    _encoder(monkeypatch, "mpeg2video")
    w.v2()
    w.item["library"] = {**w.item["library"], "inboxDir": f"fast:/.work/inbox/{ITEM}"}
    w.item_event()
    [put] = [e[3] for e in w.said if e[0] == "request" and e[1] == "PUT"]
    assert put == {"status": "pending", "details": "waits_for=not-mounted:fast"}
    assert not w.inbox.exists()


def test_a_finished_step_is_passed_on_and_not_said_to_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    answer = w._answer

    def done(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/steps"):
            return httpx.Response(200, json={"steps": {"transcode": "done"}})
        return answer(request)

    w.client._http = httpx.Client(transport=httpx.MockTransport(done))
    w.item["path"] = "fast:/clip.mkv"
    w.item_event()
    assert [e for e in w.said if e[0] == "event"]
    assert not [e for e in w.said if e[0] == "request" and e[1] == "PUT"]


# ------------------------------------------- the table and the record

def test_the_record_is_turned_into_paths_where_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEDIA_VOLUMES", "media=/srv/a,fast=/srv/b")
    body = {"id": "i", "type": "movie", "path": "fast:/movies/ab/i/versions/v/original.mkv",
            "library": {"contract": 1, "inboxDir": f"media:/.work/inbox/{ITEM}",
                        "storage": {"root": "fast:/", "id": "s"}}}
    record = mounts.read(body, HEADER, RECORD_PLACES, RECORD_OPENED)
    assert record.body["path"] == "/srv/b/movies/ab/i/versions/v/original.mkv"
    assert record.body["library"]["inboxDir"] == f"/srv/a/.work/inbox/{ITEM}"
    assert record.body["library"]["storage"]["root"] == "/srv/b"
    assert record.opened == (body["path"], body["library"]["inboxDir"])
    assert body["path"].startswith("fast:/")                 # the answer is left as it is


def test_of_two_volumes_that_hold_a_path_the_named_one_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    other = tmp_path / "other"
    for relative in (".work/incoming/clip.mkv", f".work/inbox/{ITEM}/v1.mkv",
                     f".work/inbox/extra-{EXTRA}/v1.mkv"):
        (other / relative).parent.mkdir(parents=True, exist_ok=True)
        (other / relative).write_bytes(b"of the other volume")
    monkeypatch.setenv("MEDIA_VOLUMES", f"media={other},fast={w.share}")
    w.volume = "fast"
    untouched = _tree(other)
    _encoder(monkeypatch, "mpeg2video")
    w.v2()
    w.item_event()
    w.extra_event()
    assert _tree(other) == untouched
    assert (w.inbox / "renditions.json").is_file()
    assert (w.extra_inbox / "renditions.json").is_file()


# ------------------------------------------- what is written, and where packages go

def test_the_reason_of_a_failure_is_written_in_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _world(tmp_path, monkeypatch, NamedWorld)
    mounts.speaking(True)
    w.client.fail(ITEM, f"no video stream in {w.share}/movies/clip.mkv", reason_code="other")
    [post] = [e[3] for e in w.said if e[0] == "request" and e[1] == "POST"]
    assert post == {"reason": "no video stream in media:/movies/clip.mkv", "reasonCode": "other"}


def test_the_packages_are_on_the_first_volume_of_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("KATALOG_API_URL", "OIDC_TOKEN_URL", "OIDC_CLIENT_ID", "OIDC_CLIENT_SECRET"):
        monkeypatch.setenv(key, "http://catalog.test")
    monkeypatch.delenv("PACKAGES_ROOT", raising=False)
    monkeypatch.setenv("MEDIA_VOLUMES", "media=/srv/a")
    assert config.Config.from_env().packages_root == "/srv/a/packages"


def test_the_process_of_a_run_of_its_own_writes_names_in_its_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It read no record itself: it is told whether the one it works on holds names."""
    w = _world(tmp_path, monkeypatch, NamedWorld)
    monkeypatch.setattr(apart, "START_METHOD", "fork")
    monkeypatch.setattr(apart.os, "setsid", lambda: None)
    monkeypatch.setattr(apart.signal, "signal", lambda *_args: None)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(storage, "current", None)
    monkeypatch.setattr(apart, "_run_here", lambda _pipe, it, _inbox, _settings:
                        mounts.log_names(None, "", {"path": it.path}))
    sent: list[tuple] = []
    item = SimpleNamespace(named=True, path=f"{w.share}/clip.mkv")
    apart._child(SimpleNamespace(send=sent.append), None, item, tmp_path, None, str(tmp_path))
    assert sent[0][2] == {"path": "media:/clip.mkv"}


def test_a_table_that_is_refused_stops_the_start(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEDIA_VOLUMES", "")
    assert main.main() == 1
    assert "transcoder.mount_table_refused" in capsys.readouterr().out
