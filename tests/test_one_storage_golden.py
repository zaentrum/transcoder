"""With one storage and a catalog that answers without names, everything a run asks, says,
writes, renames and removes is what it was before names: the golden file was written by
this module from the code before them (GOLDEN_WRITE=1 writes it again).

The handlers run whole, with the real client against a fake catalog; ffprobe, the field
examination and the encoder are stubs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest
import structlog
from test_inbox import EXTRA, ITEM, PARENT, extra_library, item_library

from transcoder import extras, main, worker
from transcoder.decision import CPU_ENCODERS, Fields
from transcoder.ffmpeg import EncodeSettings, RungResult
from transcoder.katalog import KatalogClient

GOLDEN = Path(__file__).parent / "golden" / "one-storage.json"
BASE = "http://catalog.test"
MTIME = 1_700_000_000
WHOLE = Fields(found="progressive", by="pictures", frames=1500, progressive=1500,
               whole_windows=5)


def _probe(codec: str) -> dict:
    return {"container": "matroska,webm", "duration_ms": 60_000, "video_index": 0, "audio": [],
            "subtitles": [], "size_bytes": 200_000,
            "video": {"codec_name": codec, "width": 1920, "height": 1080, "pix_fmt": "yuv420p",
                      "profile": "Main", "field_order": "progressive", "avg_frame_rate": "25/1",
                      "r_frame_rate": "25/1"}}


class World:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.share = tmp_path / "katalog"
        self.packages = self.share / "packages"
        work = self.share / ".work"
        self.inbox = work / "inbox" / ITEM
        self.extra_inbox = work / "inbox" / f"extra-{EXTRA}"
        self.source = work / "incoming" / "clip.mkv"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"x" * 200_000)
        os.utime(self.source, (MTIME, MTIME))
        self.item: dict[str, Any] = {
            "id": ITEM, "type": "movie", "title": "Clip", "year": 2020, "durationMs": 60_000,
            "path": str(self.source)}
        self.extra: dict[str, Any] = {
            "id": EXTRA, "type": "extra", "parentId": PARENT, "kind": "trailer",
            "title": "Trailer", "path": str(self.source), "state": "queued", "removedAt": None}
        self.said: list[Any] = []
        self.client = KatalogClient(BASE, f"{BASE}/token", "transcoder", "secret")
        self.client._http = httpx.Client(transport=httpx.MockTransport(self._answer))
        self._watch(monkeypatch)

    def v2(self) -> None:
        self.item["library"] = item_library(
            root=str(self.share), inboxDir=str(self.inbox))
        self.extra["library"] = extra_library(inboxDir=str(self.extra_inbox))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        body = json.loads(request.content) if request.content else None
        self.said.append(["request", request.method, path, body])
        if request.method != "GET":
            return httpx.Response(200, json={})
        if path.endswith("/steps"):
            return httpx.Response(200, json={"steps": {}})
        return httpx.Response(200, json=self.extra if "/extras/" in path else self.item)

    def produce(self, topic: str, key: bytes, value: bytes, on_delivery: Any) -> None:
        event = json.loads(value)
        for moment in ("eventId", "occurredAt"):
            event.pop(moment, None)
        self.said.append(["event", topic, key.decode(), event])
        on_delivery(None, None)

    def flush(self, *_args: object) -> int:
        return 0

    def _watch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Every rename and removal under the test's folder, by os or by Path."""
        here, inside = str(self.tmp), [False]

        def watched(owner: Any, name: str, count: int, label: str) -> None:
            real = getattr(owner, name)

            def call(*args: Any, **kw: Any) -> Any:
                paths = [str(p) for p in args[:count]]
                if inside[0] or not any(p.startswith(here) for p in paths):
                    return real(*args, **kw)
                self.said.append([label, *paths])
                inside[0] = True     # Path calls os on some versions: written once
                try:
                    return real(*args, **kw)
                finally:
                    inside[0] = False

            monkeypatch.setattr(owner, name, call)

        for name, count in (("rename", 2), ("replace", 2), ("unlink", 1), ("rmdir", 1)):
            watched(os, name, count, name)
            watched(Path, name, count, name)
        watched(os, "remove", 1, "unlink")
        watched(shutil, "rmtree", 1, "rmtree")

    def item_event(self) -> None:
        worker._handle_item(item_id=ITEM, upstream_type="movie", client=self.client,
                            producer=self, produce_topic="made", packages_root=self.packages,
                            settings=EncodeSettings(encoders=CPU_ENCODERS))

    def extra_event(self) -> None:
        trigger = {"eventId": "9f2b", "extraId": EXTRA, "parentId": PARENT, "type": "extra",
                   "status": "queued"}
        extras._handle_extra(EXTRA, trigger, self.client, self, "made", self.packages,
                             EncodeSettings(encoders=CPU_ENCODERS))

    def old_handoff(self, inbox: Path) -> None:
        (inbox / "first").mkdir(parents=True)
        for name in ("prepared.mkv", "v1.mkv", "renditions.json", "first/v1.mkv"):
            (inbox / name).write_bytes(b"old")

    def text(self) -> str:
        """Everything said and what is left on the disk, the run's own folder and the
        times of the moment taken out."""
        left = {}
        for path in sorted(self.share.rglob("*")):
            if path.is_file() and path != self.source:
                left[str(path)] = (json.loads(path.read_text())
                                   if path.name == "renditions.json" else path.stat().st_size)
        out = json.dumps([*self.said, ["left", left]], indent=1, sort_keys=True, default=str)
        for folder in {os.path.realpath(self.tmp), str(self.tmp)}:
            out = out.replace(folder, "{tmp}")
        out = re.sub(r"\.[0-9a-f]{8}\.tmp", ".N.tmp", out)
        out = re.sub(r"dur_s=[0-9.]+", "dur_s=N", out)
        out = re.sub(r'("(?:seconds|elapsed_s|duration_s)": )[0-9.]+', r'\1"N"', out)
        out = re.sub(r'("(?:createdAt|encodedAt|generatedAt|created_at)": )"[^"]+"', r'\1"N"', out)
        return out


def _encoder(monkeypatch: pytest.MonkeyPatch, codec: str) -> None:
    monkeypatch.setattr(worker, "ffprobe", lambda _p: _probe(codec))
    monkeypatch.setattr(worker, "examine_fields", lambda *_a, **_k: WHOLE)

    def encode(_args: Any, outputs: Any, **_kw: Any) -> tuple[list[RungResult], float]:
        for out in outputs:
            out.final.parent.mkdir(parents=True, exist_ok=True)
            out.final.write_bytes(b"\0" * 1000)
        return [RungResult(rung=o.rung, path=o.final, size_bytes=1000, width=o.rung.width,
                           height=o.rung.height, decoder="cpu") for o in outputs], 0.1

    monkeypatch.setattr(worker, "run_encode", encode)


def legacy_encode(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _encoder(monkeypatch, "mpeg2video")
    w.old_handoff(w.packages / "_inbox" / ITEM)
    w.item_event()


def v2_encode(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _encoder(monkeypatch, "mpeg2video")
    w.v2()
    w.old_handoff(w.inbox)
    w.item_event()


def v2_extra(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _encoder(monkeypatch, "mpeg2video")
    w.v2()
    w.extra_event()


def missing_source(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _encoder(monkeypatch, "mpeg2video")
    w.v2()
    w.source.unlink()
    w.said.clear()
    w.item_event()
    w.extra_event()


def inbox_refused(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    w.v2()
    w.item["library"] = {**w.item["library"], "inboxDir": str(w.share / "elsewhere")}
    w.item_event()


def probe_fails(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(path: Path) -> dict:
        raise worker.TranscodeError(f"ffprobe failed on {path}")

    monkeypatch.setattr(worker, "ffprobe", fail)
    w.v2()
    w.item_event()


SCENARIOS = (legacy_encode, v2_encode, v2_extra, missing_source, inbox_refused, probe_fails)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    w = World(tmp_path, monkeypatch)
    main._configure_logging()
    before = structlog.get_config()
    # The service's own processors, but for the clock and the rendering.
    kept = [p for p in before["processors"][:-1]
            if not isinstance(p, structlog.processors.TimeStamper)]

    def keep(_logger: Any, _method: str, event: dict) -> dict:
        w.said.append(["log", json.loads(json.dumps(event, default=str))])
        raise structlog.DropEvent

    structlog.configure(processors=[*kept, keep], wrapper_class=before["wrapper_class"])
    yield w
    structlog.reset_defaults()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.__name__ for s in SCENARIOS])
def test_one_storage_and_no_names_is_as_before(
    scenario: Any, world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario(world, monkeypatch)
    said = json.loads(world.text())
    every = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if os.environ.get("GOLDEN_WRITE"):
        every[scenario.__name__] = said
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(every, indent=1, sort_keys=True) + "\n")
    assert said == every[scenario.__name__]


def test_the_golden_holds_something_of_every_scenario() -> None:
    every = json.loads(GOLDEN.read_text())
    assert sorted(every) == sorted(s.__name__ for s in SCENARIOS)

    def statuses(name: str) -> list[str]:
        return [e[3]["status"] for e in every[name]
                if e[0] == "request" and e[1] == "PUT"]

    for name in ("legacy_encode", "v2_encode", "v2_extra"):
        assert statuses(name)[-1] == "done", name
    for name in ("missing_source", "inbox_refused", "probe_fails"):
        assert statuses(name)[-1] == "failed", name
    assert any(e[0] == "unlink" for e in every["v2_encode"])
    assert any(e[0] == "replace" for e in every["v2_encode"])
