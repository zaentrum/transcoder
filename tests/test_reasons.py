"""Every place that reports an end names why in `reasonCode`: each is made to
happen here, with its status and its code. ffprobe and the encode are
stand-ins."""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from transcoder import apart, extras, ffmpeg, lengths, reasons, sourcefile, storage, worker
from transcoder.decision import CPU_ENCODERS, SourceError
from transcoder.ffmpeg import EncodeSettings, TranscodeError
from transcoder.katalog import ClaimedExtra, ClaimedItem, KatalogClient

ITEM = "f001aeff-9c18-4183-b51b-51403af2515e"

MPEG2 = {"video": {"codec_name": "mpeg2video", "width": 720, "height": 576,
                   "pix_fmt": "yuv420p", "avg_frame_rate": "25/1"},
         "audio": [], "subtitles": [], "duration_ms": 10_000}
HEVC = {"video": {"codec_name": "hevc", "width": 1920, "height": 1080,
                  "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "profile": "Main",
                  "field_order": "progressive"},
        "audio": [], "subtitles": [], "duration_ms": 10_000}


class Steps:
    def __init__(self) -> None:
        self.written: list[tuple[str, str | None]] = []

    def upsert_step(self, _id: str, status: str, **said: str | None) -> None:
        reasons.check(status, said.get("reason_code"))
        if status != "in_progress":
            self.written.append((status, said.get("reason_code")))


def _source(tmp_path: Path, name: str = "clip.mpg") -> Path:
    path = tmp_path / name
    path.write_bytes(b"\x01" * 1000)
    return path


def _item(path: Path | str, **more: object) -> ClaimedItem:
    return ClaimedItem(id=ITEM, type="movie", title="clip", year=None, duration_ms=None,
                       path=str(path), **more)


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: Path, *,
         probe: dict = MPEG2, encode: Callable | None = None) -> list[tuple[str, str | None]]:
    inbox = tmp_path / "inbox"

    def made(*_a: object, **_kw: object) -> tuple[list, float]:
        inbox.mkdir(parents=True, exist_ok=True)
        if encode is not None:
            encode()
        return [], 0.0

    monkeypatch.setattr(worker, "ffprobe", lambda _path: probe)
    monkeypatch.setattr(worker, "run_encode", made)
    steps = Steps()
    worker._process_one(_item(source), steps, inbox, EncodeSettings(encoders=CPU_ENCODERS))
    return steps.written


def _raising(error: BaseException, first: Callable[[], None] = lambda: None) -> Callable:
    def fail(*_a: object, **_kw: object) -> None:
        first()
        raise error

    return fail


# ------------------------------------------------------------- the run's ends

def test_encoded_is_done_complete(tmp_path, monkeypatch) -> None:
    assert _run(tmp_path, monkeypatch, _source(tmp_path)) == [("done", "complete")]


def test_a_copy_is_not_applicable_copied(tmp_path, monkeypatch) -> None:
    assert _run(tmp_path, monkeypatch, _source(tmp_path), probe=HEVC) == [
        ("not_applicable", "copied")]


def test_no_file_at_the_start_is_file_missing(tmp_path, monkeypatch) -> None:
    assert _run(tmp_path, monkeypatch, tmp_path / "gone.mpg") == [("failed", "file-missing")]


def test_a_file_that_cannot_be_read_is_file_unreadable(tmp_path, monkeypatch) -> None:
    (tmp_path / "clip.mpg").mkdir()
    assert _run(tmp_path, monkeypatch, tmp_path / "clip.mpg") == [("failed", "file-unreadable")]


def _ffprobe_ends(monkeypatch, *, timeout: bool = False,
                  first: Callable[[], None] = lambda: None) -> None:
    """The real ffprobe() over a stand-in that refuses, or never answers."""
    def run(args, **_kw):
        first()
        if timeout:
            raise subprocess.TimeoutExpired(args, 1)
        return subprocess.CompletedProcess(args, 1, "", "Invalid data found")

    monkeypatch.setattr(ffmpeg.subprocess, "run", run)


@pytest.mark.parametrize(("name", "how", "code"), [
    ("clip.mpg", {}, "file-unreadable"),
    ("disc.iso", {}, "disc-image"),
    ("DISC.IMG", {}, "disc-image"),
    ("clip.mpg", {"timeout": True}, "timed-out"),
    ("clip.mpg", {"gone": True}, "file-missing"),
])
def test_a_probe_that_fails(tmp_path, monkeypatch, name: str, how: dict, code: str) -> None:
    source = _source(tmp_path, name)
    _ffprobe_ends(monkeypatch, timeout=how.get("timeout", False),
                  first=source.unlink if how.get("gone") else lambda: None)
    steps = Steps()
    worker._process_one(_item(source), steps, tmp_path / "inbox",
                        EncodeSettings(encoders=CPU_ENCODERS))
    assert steps.written == [("failed", code)]


@pytest.mark.parametrize(("error", "code"), [
    (SourceError("Dolby Vision profile 5; kept the original"), "refused"),
    (TranscodeError("ffprobe (Dolby Vision metadata) exited 1", reasons.FILE_UNREADABLE),
     "file-unreadable"),
])
def test_a_plan_that_fails(tmp_path, monkeypatch, error: Exception, code: str) -> None:
    monkeypatch.setattr(worker, "_plan", _raising(error))
    assert _run(tmp_path, monkeypatch, _source(tmp_path)) == [("failed", code)]


@pytest.mark.parametrize(("error", "code"), [
    (TranscodeError("x made no progress", reasons.ENCODE_FAILED), "encode-failed"),
    (TranscodeError("not whole", reasons.NOT_WHOLE), "not-whole"),
    (OSError("odd"), "other"),
], ids=["encoder", "short", "oserror"])
def test_an_encode_that_fails(tmp_path, monkeypatch, error: Exception, code: str) -> None:
    assert _run(tmp_path, monkeypatch, _source(tmp_path),
                encode=_raising(error)) == [("failed", code)]


def test_a_file_that_goes_during_the_encode_is_file_missing(tmp_path, monkeypatch) -> None:
    source = _source(tmp_path)
    fail = _raising(TranscodeError("x exited 1", reasons.ENCODE_FAILED), source.unlink)
    assert _run(tmp_path, monkeypatch, source, encode=fail) == [("failed", "file-missing")]


def test_a_file_gone_when_the_handoff_names_it_is_file_missing(tmp_path, monkeypatch) -> None:
    source = _source(tmp_path)
    assert _run(tmp_path, monkeypatch, source, encode=source.unlink) == [
        ("failed", "file-missing")]


def test_a_read_through_that_fails(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(worker.Plan, "needs_verification", property(lambda _plan: True))
    monkeypatch.setattr(worker, "_copy_read_through",
                        _raising(TranscodeError("cut", reasons.FILE_UNREADABLE)))
    assert _run(tmp_path, monkeypatch, _source(tmp_path), probe=HEVC) == [
        ("failed", "file-unreadable")]


def test_a_handoff_that_fails_is_other(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(worker, "_remove_old_top", _raising(OSError("busy")))
    assert _run(tmp_path, monkeypatch, _source(tmp_path), probe=HEVC) == [("failed", "other")]


def test_a_name_that_is_none_is_other(tmp_path) -> None:
    steps = Steps()
    worker._unplaced(steps, ITEM, "malformed", "")
    assert steps.written == [("failed", "other")]


# ---------------------------------------------------------- what run_encode says

def _encode_ends(tmp_path, monkeypatch, *, code: int = 0, stalled: bool = False,
                 check: Callable | None = None) -> str:
    monkeypatch.setattr(ffmpeg, "_watched", lambda args, _outputs: (
        subprocess.CompletedProcess(args, code, "", "said"), stalled))
    with pytest.raises(TranscodeError) as raised:
        ffmpeg.run_encode(["ffmpeg"], [], log_label="x", check=check)
    return raised.value.reason_code


def test_an_encoder_that_fails_or_stands_still_is_encode_failed(tmp_path, monkeypatch) -> None:
    assert _encode_ends(tmp_path, monkeypatch, code=1) == "encode-failed"
    assert _encode_ends(tmp_path, monkeypatch, stalled=True) == "encode-failed"


def test_a_refused_output_has_the_checks_code(tmp_path, monkeypatch) -> None:
    why = reasons.Why("v0 holds less", reasons.NOT_WHOLE)
    assert _encode_ends(tmp_path, monkeypatch, check=lambda *_a: why) == "not-whole"
    assert _encode_ends(tmp_path, monkeypatch, check=lambda *_a: "odd") == "other"


# A hundred seconds of picture, and the first three pictures of them.
PICTURES = [n / 25 for n in range(2500)]
FIRST = PICTURES[:3]


@pytest.mark.parametrize(("got", "ran", "code"), [
    ([], "", "not-whole"),
    (FIRST, "Invalid NAL unit size", "file-unreadable"),
], ids=["not-listed", "damaged"])
def test_a_short_output_says_which(tmp_path, monkeypatch, got, ran, code) -> None:
    title = lengths._Source(_source(tmp_path), {"container": "matroska"})
    title._packets, title._whole = (PICTURES, len(PICTURES), ""), True
    monkeypatch.setattr(lengths, "decode_error", lambda _text: ran)
    assert title.short(got, "v0", ran).reason_code == code


@pytest.mark.parametrize(("then", "code"), [
    (lambda path: path.unlink(), "file-missing"),
    (lambda path: path.write_bytes(b"another file"), "other"),
], ids=["gone", "written-over"])
def test_a_source_that_is_not_the_same_after_the_encode(tmp_path, then, code) -> None:
    path = _source(tmp_path)
    before = sourcefile.read_source_file(path)
    then(path)
    with pytest.raises(TranscodeError) as raised:
        before.named_if_unchanged()
    assert raised.value.reason_code == code


def test_a_short_output_of_a_file_that_reads_whole_is_not_whole(tmp_path) -> None:
    title = lengths._Source(_source(tmp_path), {"container": "matroska"})
    title._packets, title._whole = (PICTURES, len(PICTURES), ""), True
    with pytest.raises(storage.StorageFailed) as raised:
        title.short(FIRST, "v0", "")
    assert raised.value.reason_code == "not-whole"


# ------------------------------------------------------------ the loops' give-ups

PLACE = (0, 1, b"x")


def test_what_a_loop_gives_up_on() -> None:
    waits = worker.StorageWaits()
    failed = storage.StorageFailed("short", moment=True, reason_code=reasons.NOT_WHOLE)
    said = [waits.for_good(PLACE, failed) for _ in range(worker.STORAGE_MOMENT_RUNS)]
    assert said[-1].reason_code == "not-whole"
    died = apart.Died("ended")
    assert [waits.died(PLACE, died) for _ in range(worker.DIED_RUNS)][-1].reason_code == "other"
    waits._stuck[PLACE] = (0, -1e9, worker.STUCK_LOOKS)
    assert waits.unreadable(PLACE, "why").reason_code == "file-unreadable"


# -------------------------------------------------------------------- not video

class NotVideo(Steps):
    def __init__(self, status: str = "pending") -> None:
        super().__init__()
        self.status = status

    def get_item(self, _id: str) -> ClaimedItem:
        item = _item("/media/clip.flac")
        item.type = "track"
        return item

    def get_steps(self, _id: str) -> dict[str, str]:
        return {"transcode": self.status}


@pytest.mark.parametrize(("status", "written"), [
    ("pending", [("skipped", "not-video")]),
    ("skipped", []),
])
def test_what_is_no_video_is_reported_once_and_sends_nothing(tmp_path, status, written) -> None:
    client = NotVideo(status)
    # A producer that is no producer: anything sent would fail the test.
    worker._handle_item(ITEM, None, client, object(), "topic", tmp_path,
                        EncodeSettings(encoders=CPU_ENCODERS), stop=threading.Event())
    assert client.written == written


# ------------------------------------------------------------------- the reports

def _client() -> KatalogClient:
    client = KatalogClient("http://catalog.test", "http://catalog.test/token", "w", "s")
    client._request = lambda *a, **k: pytest.fail("sent")  # type: ignore[method-assign]
    return client


class _NoPipe:
    def send(self, _said: object) -> None:
        pytest.fail("sent")


REPORTS = {
    "item": lambda **kw: _client().upsert_step(ITEM, **kw),
    "extra": lambda **kw: _client().upsert_extra_step(ITEM, **kw),
    "extra-steps": lambda **kw: extras.ExtraSteps(_client()).upsert_step(ITEM, **kw),
    "run": lambda **kw: worker._NoFailureWithoutStore(Steps(), Path("/x")).upsert_step(ITEM, **kw),
    "process": lambda **kw: apart._Writes(_NoPipe(), Path("/x")).upsert_step(ITEM, **kw),
}


@pytest.mark.parametrize("report", REPORTS.values(), ids=REPORTS)
@pytest.mark.parametrize("status", sorted(reasons.BY_STATUS))
def test_an_end_cannot_be_reported_without_its_code(report: Callable, status: str) -> None:
    with pytest.raises(TypeError):
        report(status=status)


@pytest.mark.parametrize("report", REPORTS.values(), ids=REPORTS)
@pytest.mark.parametrize("status", ["in_progress", "pending"])
def test_what_waits_names_no_code(report: Callable, status: str) -> None:
    with pytest.raises(TypeError):
        report(status=status, reason_code="other")


def test_the_fail_report_cannot_go_without_a_code() -> None:
    with pytest.raises(TypeError):
        _client().fail(ITEM, "broke")  # type: ignore[call-arg]


@pytest.mark.parametrize("item", [
    _item("/x"), ClaimedExtra(id=ITEM, parent_id="p", kind="trailer", title="t", path="/x",
                              state="queued"),
], ids=["item", "extra"])
def test_a_report_carries_its_code(item) -> None:
    client = KatalogClient("http://catalog.test", "http://catalog.test/token", "w", "s")
    sent: list[dict] = []
    client._request = lambda _m, _p, json: (  # type: ignore[method-assign]
        sent.append(json) or subprocess.CompletedProcess([], 0))
    client._record = lambda send, *_a, **_k: send()  # type: ignore[method-assign]
    write = client.upsert_extra_step if item.type == "extra" else client.upsert_step
    write(item.id, "failed", error="e", reason_code="refused")
    write(item.id, "in_progress")
    client.fail(item.id, "bug", reason_code="other")
    assert sent == [{"status": "failed", "reasonCode": "refused", "error": "e"},
                    {"status": "in_progress"}, {"reason": "bug", "reasonCode": "other"}]


def test_the_codes_are_those_of_the_schema() -> None:
    schema = json.loads((Path(__file__).parent / "fixtures" / "reason-codes.json").read_text())
    constants = {v for k, v in vars(reasons).items() if k.isupper() and isinstance(v, str)}
    assert constants <= set(schema["reason"])
    # not_applicable is the outcome done.
    outcome = {"done": "done", "not_applicable": "done", "skipped": "skipped", "failed": "failed"}
    assert outcome.keys() == reasons.BY_STATUS.keys()
    for status, codes in reasons.BY_STATUS.items():
        assert codes <= set(schema[outcome[status]]), status
    assert set().union(*reasons.BY_STATUS.values()) == constants
