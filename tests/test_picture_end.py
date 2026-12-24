"""An output whose picture lost time the source's has is not handed over: the
sound is copied as it is, so the two would be apart (lengths.check_of)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_fields_real import _run
from test_film_times import SECONDS, _film, _step, needs_ffmpeg

from transcoder import ffmpeg as ff
from transcoder import lengths


@needs_ffmpeg
def test_a_picture_that_lost_time_is_not_handed_over(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    # The frames as decimate took them before the grid: the gap is closed in
    # the picture, and the sound keeps it.
    monkeypatch.setattr(ff, "ON_THE_GRID", "null")
    src = _film(tmp_path / "clip.ts", picture_at=_step(180, 2), sound=SECONDS + 2)
    ok, client, inbox = _run(tmp_path, src, ladder="source:h264,144p:h264")
    status, said = client.steps[-1]
    assert not ok and status == "failed" and not inbox.exists()
    assert "picture and sound would be 2.0 s apart: the picture of v0 ends at 12.0 s, " \
           "the original's at 14.0 s" in str(said), said


def _listed(monkeypatch: pytest.MonkeyPatch, times: list[float]) -> None:
    monkeypatch.setattr(lengths, "_listed", lambda *a, **k: (times, len(times), ""))


@pytest.mark.parametrize(("container", "made", "apart"), [
    ("matroska,webm", 60.0, False), ("matroska,webm", 58.0, True), ("matroska,webm", 59.1, False),
    ("mpegts", 58.0, True)])
def test_a_picture_that_ends_before_the_originals_is_apart_from_the_sound(
        monkeypatch: pytest.MonkeyPatch, container: str, made: float, apart: bool) -> None:
    _listed(monkeypatch, [1.4 + n / 25 for n in range(1501)])
    title = lengths._Source(Path("x"), {"container": container, "start_time": "1.400000",
                                        "duration_ms": 60_000, "video": {}})
    why = title.apart([0.0, made], "v0")
    assert (why is not None) is apart, why


@pytest.mark.parametrize(("container", "sound_jumps", "apart"), [
    ("mpegts", True, False), ("matroska,webm", True, True),
    # The picture's clock alone: ffmpeg closes it, and the sound stays.
    ("mpegts", False, True)])
def test_a_jump_ffmpeg_closes_for_both_is_no_time_lost(monkeypatch: pytest.MonkeyPatch,
                                                      container: str, sound_jumps: bool,
                                                      apart: bool) -> None:
    jumped = [n / 25 for n in range(750)] + [45 + n / 25 for n in range(750)]
    whole = [n / 25 for n in range(1875)]

    def listed(_path: Path, stream: str, *_a: object, **_k: object) -> tuple[list, int, str]:
        times = jumped if sound_jumps or stream != "a:0" else whole
        return times, len(times), ""

    monkeypatch.setattr(lengths, "_listed", listed)
    title = lengths._Source(Path("x"), {"container": container, "duration_ms": 75_000,
                                        "video": {}, "audio": [{}]})
    assert (title.apart([0.0, 60.0], "v0") is not None) is apart
