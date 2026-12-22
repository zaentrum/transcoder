"""renditions.json names the file the run read, by its size and quick hash
(source.sizeBytes, source.qh1), so that the packager can refuse a handoff of
a file the title no longer has; and a run over a file that changes under it
fails. ffprobe and the encode are stand-ins."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from transcoder import worker
from transcoder.decision import CPU_ENCODERS
from transcoder.ffmpeg import EncodeSettings
from transcoder.katalog import ClaimedExtra, ClaimedItem
from transcoder.sourcefile import qh1

ITEM = "f001aeff-9c18-4183-b51b-51403af2515e"

# The quick hash of the files bytes(i % 251 for i in range(size)). The
# packager's tests hold the same table: both sides must tell a file alike.
QH1_VECTORS = [
    (0, "sha256:af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc"),
    (10, "sha256:fa60074d03cd7559a68754df5d06995e3a10521648e913ed52c4bfb6d161af80"),
    (65536, "sha256:a88e01798571299d6a95cdfaf044f7a306e673064e8139561dcea7001841a92e"),
    (65537, "sha256:c0865b1319ec19967c808e02a03eb198dd1014338e09b450ca65817ae7651c51"),
    (100000, "sha256:90f0922ba6a6508c0fb2d27752a177eccc5b844173b7a0465782d6b54ef6bdf8"),
    (131072, "sha256:879cf991fe0d9f179bb9545da8fcb555f6d52e4c639cc6560069dfac1cb5bfc1"),
    (131073, "sha256:551c6d21d1c64099b8a021565bae2cb48815b6faa768f03160e3a269ac8ba85b"),
    (300000, "sha256:59660be23dd6871a1bca5315432f67ebead67c4be719c5d37bc8a954440e2bb6"),
]

PROBE = {"video": {"codec_name": "mpeg2video", "width": 720, "height": 576,
                   "pix_fmt": "yuv420p", "avg_frame_rate": "25/1"},
         "audio": [], "subtitles": [], "duration_ms": 10_000}


def _bytes(size: int) -> bytes:
    return bytes(i % 251 for i in range(size))


@pytest.mark.parametrize(("size", "want"), QH1_VECTORS)
def test_the_quick_hash_both_workers_take(tmp_path: Path, size: int, want: str) -> None:
    (tmp_path / "f.bin").write_bytes(_bytes(size))
    assert qh1(tmp_path / "f.bin") == want


class Steps:
    def __init__(self) -> None:
        self.written: list[tuple[str, dict]] = []

    def upsert_step(self, _id: str, status: str, **kw: object) -> None:
        self.written.append((status, kw))


def _item(source: Path) -> ClaimedItem:
    return ClaimedItem(id=ITEM, type="movie", title="clip", year=None, duration_ms=None,
                       path=str(source))


def _extra(source: Path) -> ClaimedExtra:
    return ClaimedExtra(id=ITEM, parent_id="p", kind="trailer", title="Trailer",
                        path=str(source), state="queued")


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: Path,
         during: Callable[[], None] = lambda: None,
         item: Callable = _item) -> tuple[bool, Steps, Path]:
    """One run over `source`; `during` happens while it is encoded."""
    inbox = tmp_path / "inbox"

    def encode(_args, _outputs, **_kw):
        inbox.mkdir(parents=True, exist_ok=True)
        (inbox / "prepared.mkv").write_bytes(b"encoded")
        during()
        return [], 0.0

    monkeypatch.setattr(worker, "ffprobe", lambda _path: PROBE)
    monkeypatch.setattr(worker, "run_encode", encode)
    steps = Steps()
    ok = worker._process_one(item(source), steps, inbox, EncodeSettings(encoders=CPU_ENCODERS))
    return ok, steps, inbox


def _source(tmp_path: Path) -> Path:
    (tmp_path / "clip.mpg").write_bytes(_bytes(200_000))
    return tmp_path / "clip.mpg"


@pytest.mark.parametrize("item", [_item, _extra], ids=["item", "extra"])
def test_the_handoff_names_the_file_it_was_made_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, item: Callable,
) -> None:
    source = _source(tmp_path)
    ok, steps, inbox = _run(tmp_path, monkeypatch, source, item=item)
    assert ok and steps.written[-1][0] == "done"
    block = json.loads((inbox / "renditions.json").read_text())["source"]
    assert (block["sizeBytes"], block["qh1"]) == (200_000, qh1(source))


def _appended(source: Path) -> None:
    with open(source, "ab") as f:
        f.write(b"more")


def _rewritten_in_place(source: Path) -> None:
    mtime = source.stat().st_mtime_ns
    with open(source, "r+b") as f:
        f.write(b"other")
    os.utime(source, ns=(mtime, mtime + 1_000_000_000))


def _replaced_alike(source: Path) -> None:
    """Another file at the path, of the same size and modification time."""
    mtime = source.stat().st_mtime_ns
    new = source.with_name("new.mpg")
    new.write_bytes(bytes(200_000))
    os.utime(new, ns=(mtime, mtime))
    os.replace(new, source)


def _rewritten_and_restamped(source: Path) -> None:
    """Written over in place: the same size and modification time."""
    mtime = source.stat().st_mtime_ns
    with open(source, "r+b") as f:
        f.write(b"other")
    os.utime(source, ns=(mtime, mtime))


def test_an_unchanged_file_that_gets_another_inode_is_no_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Some network file systems do that to a file nobody touched.
    source = _source(tmp_path)

    def renumbered() -> None:
        mtime = source.stat().st_mtime_ns
        same = source.with_name("same.mpg")
        same.write_bytes(source.read_bytes())
        os.utime(same, ns=(mtime, mtime))
        was = source.stat().st_ino
        os.replace(same, source)
        assert source.stat().st_ino != was

    ok, steps, inbox = _run(tmp_path, monkeypatch, source, during=renumbered)
    assert ok and steps.written[-1][0] == "done"
    block = json.loads((inbox / "renditions.json").read_text())["source"]
    assert (block["sizeBytes"], block["qh1"]) == (200_000, qh1(source))


@pytest.mark.parametrize(("change", "said"), [
    (_appended, "source file changed during the encode: "),
    (_rewritten_in_place, "source file changed during the encode: "),
    (_rewritten_and_restamped, "source file changed during the encode: "),
    (_replaced_alike, "source file changed during the encode: "),
    (os.unlink, "source file gone during the encode: "),
], ids=["appended", "rewritten", "restamped", "replaced", "removed"])
def test_a_file_that_changes_during_the_encode_fails_the_run_and_leaves_no_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable, said: str,
) -> None:
    source = _source(tmp_path)
    ok, steps, inbox = _run(tmp_path, monkeypatch, source, during=lambda: change(source))
    assert not ok
    status, kw = steps.written[-1]
    assert status == "failed" and str(kw["error"]).startswith(said)
    assert [s for s, _ in steps.written] == ["in_progress", "failed"]
    assert not inbox.exists()


def test_a_file_that_cannot_be_read_fails_the_step_before_anything_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "clip.mpg").mkdir()
    monkeypatch.setattr(worker, "ffprobe", lambda _path: pytest.fail("probed"))
    steps = Steps()
    ok = worker._process_one(_item(tmp_path / "clip.mpg"), steps, tmp_path / "inbox",
                             EncodeSettings(encoders=CPU_ENCODERS))
    assert not ok
    status, kw = steps.written[-1]
    assert status == "failed" and str(kw["error"]).startswith("source file: ")
