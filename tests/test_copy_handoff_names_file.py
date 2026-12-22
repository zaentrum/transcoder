"""The handoff of a plan that copies everything names the file it was made
from, and fails where that file changed, as an encode's does."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from test_source_file import Steps, _appended, _item, _replaced_alike, _rewritten_and_restamped

from transcoder import worker
from transcoder.decision import CPU_ENCODERS, Fields, FieldsVerification
from transcoder.ffmpeg import EncodeSettings
from transcoder.sourcefile import qh1

PROBE = {"container": "matroska,webm", "duration_ms": 8000, "video_index": 0, "audio": [],
         "subtitles": [], "size_bytes": 200_000,
         "video": {"codec_name": "hevc", "width": 720, "height": 576, "pix_fmt": "yuv420p",
                   "profile": "Main", "field_order": "tt", "avg_frame_rate": "25/1",
                   "r_frame_rate": "25/1"}}


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
         during: Callable[[Path], None]) -> tuple[bool, Steps, Path, Path]:
    """One run over whole frames marked as fields, copied with a record;
    `during` happens while the copy is read through."""
    source = tmp_path / "clip.mkv"
    source.write_bytes(os.urandom(200_000))
    fields = Fields(found="progressive", by="pictures", mark="tt", order="tff", order_by="mark",
                    frames=1000, progressive=1000, whole_windows=5)
    monkeypatch.setattr(worker, "ffprobe", lambda _p: PROBE)
    monkeypatch.setattr(worker, "examine_fields", lambda *_a, **_k: fields)

    def verify(*_a: object) -> FieldsVerification:
        during(source)
        return FieldsVerification(ok=True, frames=200, sample_done="progressive",
                                  sample_found="progressive")

    monkeypatch.setattr(worker, "verify_copy", verify)
    steps, inbox = Steps(), tmp_path / "inbox"
    ok = worker._process_one(_item(source), steps, inbox, EncodeSettings(encoders=CPU_ENCODERS))
    return ok, steps, inbox, source


def test_a_copys_handoff_names_the_file_it_was_made_from(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ok, steps, inbox, source = _run(tmp_path, monkeypatch, lambda _s: None)
    assert ok and steps.written[-1][0] == "not_applicable"
    block = json.loads((inbox / "renditions.json").read_text())["source"]
    assert (block.get("sizeBytes"), block.get("qh1")) == (200_000, qh1(source))


@pytest.mark.parametrize("change", [_appended, _rewritten_and_restamped, _replaced_alike,
                                    os.unlink])
def test_a_file_that_changes_while_it_is_read_through_fails_the_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable) -> None:
    ok, steps, inbox, _ = _run(tmp_path, monkeypatch, change)
    assert not ok and steps.written[-1][0] == "failed"
    assert not inbox.exists()
