"""An output whose picture lost time the source's has, or ends long after its
sound where the source's does not, is not handed over: the sound is copied as
it is, so the two would be apart (lengths.check_of)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_fields_real import _run
from test_film_times import (
    FILM,
    LADDER,
    PICTURE,
    SECONDS,
    _apart,
    _film,
    _step,
    _stepped,
    needs_ffmpeg,
)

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


@needs_ffmpeg
@pytest.mark.parametrize("after", [10, 19.8], ids=["halfway", "at the end"])
def test_a_jump_of_the_pictures_clock_alone_is_no_time_lost(tmp_path: Path,
                                                            after: float) -> None:
    # The sound's next packet takes ffmpeg's correction back: what comes out is
    # in step, though the source's picture times end 15 s after its sound's.
    whole = _film(tmp_path / "whole.ts", seconds=20)
    ok, client, inbox = _run(tmp_path, _stepped(whole, PICTURE, after, 15), ladder=LADDER)
    assert ok, client.steps
    # A jump at the very end leaves the film unexamined, at its own rate.
    apart = _apart(whole, inbox / "prepared.mkv")
    assert max(map(abs, apart)) <= FILM + 0.002, (min(apart), max(apart))


@needs_ffmpeg
def test_a_picture_that_ends_long_after_its_sound_is_not_handed_over(tmp_path: Path) -> None:
    # 12 s of the sound lost: ffmpeg closes the gap in it, and the picture
    # would end 12 s after it.
    src = _film(tmp_path / "clip.ts", sound_at="aselect='not(between(t\\,4\\,16))'", seconds=20)
    ok, client, inbox = _run(tmp_path, src, ladder=LADDER)
    status, said = client.steps[-1]
    assert not ok and status == "failed" and not inbox.exists()
    assert "its sound at 8.0 s, which the original's do not" in str(said), said


def _listed(monkeypatch: pytest.MonkeyPatch, times: list[float]) -> None:
    monkeypatch.setattr(lengths, "_listed", lambda *a, **k: (times, len(times), ""))


def _title(monkeypatch: pytest.MonkeyPatch, picture: list[float],
           sound: list[tuple[float, float]], container: str = "mpegts") -> lengths._Source:
    """A title with these pictures' times and, of each of its sound streams,
    where its clock ends and the seconds it jumps (_Source.sound_ends)."""
    _listed(monkeypatch, picture)
    title = lengths._Source(Path("x"), {"container": container, "duration_ms": 75_000,
                                        "video": {}, "audio": [{}]})
    title.sound_ends = sound
    return title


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


# 60 s of pictures, their clock 15 s on from 30 s; and one wrong time at the end.
JUMPED = [n / 25 for n in range(750)] + [45 + n / 25 for n in range(751)]
ONE_WRONG = [*(n / 25 for n in range(1500)), 75.0]


@pytest.mark.parametrize(("picture", "sound", "container", "apart"), [
    # ffmpeg closes a jump both clocks make, once.
    (JUMPED, [(75.0, 15.0)], "mpegts", False),
    # Not in Matroska: a gap of both stays one.
    (JUMPED, [(75.0, 0.0)], "matroska,webm", True),
    # The picture's clock alone: ffmpeg takes its correction back.
    (JUMPED, [(60.0, 0.0)], "mpegts", False),
    # The picture's times go on 15 s past a hole, and the sound through it.
    (JUMPED, [(75.0, 0.0)], "mpegts", True),
    # A first sound stream that ends before the jump both make.
    (JUMPED, [(20.0, 0.0), (75.0, 15.0)], "mpegts", False),
    # Sound that runs on past the picture, both clocks jumping.
    (JUMPED, [(85.0, 15.0)], "mpegts", False),
    (ONE_WRONG, [(60.0, 0.0)], "mpegts", False),
    (ONE_WRONG, [(60.0, 0.0)], "matroska,webm", False)],
    ids=["both clocks", "both, in Matroska", "picture's clock", "a hole", "a short first sound",
         "a long sound", "one wrong time", "one wrong time, in Matroska"])
def test_the_originals_picture_counts_as_far_as_its_sound_is_there(
        monkeypatch: pytest.MonkeyPatch, picture: list, sound: list, container: str,
        apart: bool) -> None:
    why = _title(monkeypatch, picture, sound, container).apart([0.0, 60.0], "v0")
    assert (why is not None) is apart, why


@pytest.mark.parametrize(("picture", "sound"), [
    # The sound ends a little early itself.
    ([n / 25 for n in range(1501)], [(58.0, 0.0)]),
    # The first stream ends long before: the last one says how far.
    (JUMPED, [(20.0, 0.0), (75.0, 15.0)])], ids=["a little early", "a short first sound"])
def test_a_picture_lost_is_refused_where_a_sound_ends_early(
        monkeypatch: pytest.MonkeyPatch, picture: list, sound: list) -> None:
    title = _title(monkeypatch, picture, sound)
    assert title.apart([0.0, 48.0], "v0") is not None


@pytest.mark.parametrize(("picture", "sound", "made", "apart"), [
    # The sound's end against the picture's: 60 s of picture, `made` of sound.
    ([n / 25 for n in range(1501)], [(60.0, 0.0)], 48.0, True),
    ([n / 25 for n in range(1501)], [(60.0, 0.0)], 59.2, False),
    # The original's sound ends that early itself.
    ([n / 25 for n in range(1501)], [(48.0, 0.0)], 48.0, False),
    # Of two streams, the one that ends last.
    ([n / 25 for n in range(1501)], [(8.0, 0.0), (60.0, 0.0)], 48.0, True),
    # A jump both make is in both ends.
    (JUMPED, [(75.0, 15.0)], 48.0, True),
    # The picture's clock alone jumped: its end says nothing.
    (JUMPED, [(60.0, 0.0)], 48.0, False),
    # 0.5 s more than the original's, which is within what an end may differ by.
    ([n / 25 for n in range(1501)], [(48.5, 0.0)], 48.0, False)],
    ids=["ends early", "about in step", "the original's too", "two streams", "both clocks",
         "picture's clock", "a little more than the original's"])
def test_a_picture_that_ends_after_its_sound_where_the_originals_does_not_is_apart(
        monkeypatch: pytest.MonkeyPatch, picture: list, sound: list, made: float,
        apart: bool) -> None:
    why = _title(monkeypatch, picture, sound).after(60.0, made, "v0")
    assert (why is not None) is apart, why


@pytest.mark.parametrize(("container", "ends"), [
    ("mpegts", [(59.96, 0.0), (59.96, 15.04)]),
    ("matroska,webm", [(51.96, 0.0), (59.96, 0.0)])])
def test_where_the_sounds_clocks_end(monkeypatch: pytest.MonkeyPatch, container: str,
                                     ends: list) -> None:
    # 60 s of sound whose clock is set back 8 s at 10 s; 45 s of another whose
    # clock is 15 s on from 30 s.
    back = [n / 25 - (8 if n >= 250 else 0) for n in range(1500)]
    on = [n / 25 + (15 if n >= 750 else 0) for n in range(1125)]
    streams = {1: back, 2: on}
    rows = [f"packet|stream_index={i}|pts_time={1.4 + t}|dts_time={1.4 + t}"
            for i, times in streams.items() for t in times]
    monkeypatch.setattr(lengths, "_ffprobe",
                        lambda *a, **k: SimpleNamespace(stdout="\n".join(rows)))
    title = lengths._Source(Path("x"), {"container": container, "start_time": "1.400000",
                                        "video": {}})
    got = title.sound_ends
    assert [(round(a, 2), round(j, 2)) for a, j in got] == [
        (round(a, 2), round(j, 2)) for a, j in ends]


def _recorded(monkeypatch: pytest.MonkeyPatch, picture: list[float], sound: list[float],
              container: str = "mpegts", shown: list[float] | None = None) -> lengths._Source:
    """A title of whose picture and one sound stream ffprobe says these
    decoding times, as they come in the file (`shown`: the picture's
    presentation times, where they are others)."""
    def rows(_path: Path, args: list[str], *_a: object) -> SimpleNamespace:
        heard = args[args.index("-select_streams") + 1] == "a"
        decoded = sound if heard else picture
        return SimpleNamespace(stderr="", stdout="\n".join(
            f"packet|stream_index={int(heard)}|pts_time={1.4 + p}|"
            f"dts_time={'N/A' if d is None else 1.4 + d}|flags=K__"
            for p, d in zip(decoded if heard or shown is None else shown, decoded, strict=True)))

    monkeypatch.setattr(lengths, "_ffprobe", rows)
    return lengths._Source(Path("x"), {"container": container, "start_time": "1.400000",
                                       "duration_ms": 75_000, "video": {}, "audio": [{}]})


# 10 s of packets, one every 0.04 s; a clock that starts over after them.
PART = [n / 25 for n in range(250)]


@pytest.mark.parametrize(("container", "sound", "heard", "apart"), [
    # Joined, the second's sound 3 s shorter than its picture: the original's too.
    ("mpegts", PART + PART[:175], 17.2, False),
    ("mpeg", PART + PART[:175], 17.2, False),
    # More than the original's is missing.
    ("mpegts", PART + PART[:175], 12.0, True),
    # ffmpeg corrects no clock of Matroska's: its times are taken as they are.
    ("matroska,webm", PART, 10.0, True)],
    ids=["recordings joined", "files joined", "more lost", "Matroska"])
def test_a_clock_that_starts_over_is_read_in_the_files_order(
        monkeypatch: pytest.MonkeyPatch, container: str, sound: list, heard: float,
        apart: bool) -> None:
    title = _recorded(monkeypatch, PART + PART, sound, container)
    why = title.after(20.0, heard, "v0")
    assert (why is not None) is apart, why


def test_a_picture_lost_after_a_clock_started_over_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    # The latest of the times is the first part's end, 10 s of the title's 20.
    why = _recorded(monkeypatch, PART + PART, PART + PART).apart([0.0, 18.0], "v0")
    assert why is not None and "the original's at 20.0 s" in why, why


def test_a_clock_that_is_not_set_back_ends_at_its_latest_picture(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # The last packet of the file is decoded 0.08 s before the last picture shows.
    shown = [n / 25 for n in range(1500)]
    title = _recorded(monkeypatch, [t - 0.08 for t in shown], shown, shown=shown)
    assert title.apart([0.0, 58.9], "v0") is not None


def test_pictures_out_of_order_are_no_clock_set_back(monkeypatch: pytest.MonkeyPatch) -> None:
    # Groups of four as they are decoded: the last shown first, then the three
    # before it, 0.12 s back.
    decoded = [n / 25 for n in range(1500)]
    shown = [(n - n % 4 + (3, 0, 1, 2)[n % 4]) / 25 for n in range(1500)]
    title = _recorded(monkeypatch, decoded, decoded, shown=shown)
    assert title.after(60.0, 48.0, "v0") is not None


def test_a_picture_without_a_decoding_time_is_not_of_the_clock(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Every 50th has only the time it is shown at, 0.5 s on.
    shown = [n / 25 + (0.5 if n % 50 == 25 else 0) for n in range(1500)]
    decoded = [None if n % 50 == 25 else n / 25 for n in range(1500)]
    title = _recorded(monkeypatch, decoded, [n / 25 for n in range(1500)], shown=shown)
    assert title.after(60.0, 48.0, "v0") is not None


@pytest.mark.parametrize(("by", "sound", "lost"), [
    # Taken for a clock set back 25 s, it would excuse a sound 12 s short.
    (-25, 60, False),
    # Taken for one set back 5 s, it would have the picture end at 65.
    (5, 75, True)], ids=["a time far behind", "a time ahead"])
def test_one_wrong_time_is_not_the_clocks(monkeypatch: pytest.MonkeyPatch, by: int, sound: int,
                                          lost: bool) -> None:
    picture = [n / 25 for n in range(1500)]
    picture[750] += by
    title = _recorded(monkeypatch, picture, [n / 25 for n in range(sound * 25)])
    if lost:
        assert title.apart([0.0, 60.0], "v0") is None
    else:
        assert title.after(60.0, 48.0, "v0") is not None


def test_times_far_apart_from_each_other_are_all_the_clocks() -> None:
    # A packet every 2 s, started over: none of them is a wrong one.
    end, back, _jumped = lengths._clock([0.0, 2.0, 4.0, 6.0] * 2)
    assert (end, back) == (14.0, 8.0)


def test_an_outputs_sound_ends_where_its_last_stream_does(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said = json.dumps({"streams": [{"tags": {"DURATION": f"00:00:{s}.000000000"}}
                                   for s in ("08", "20", "12")]})
    monkeypatch.setattr(lengths, "_ffprobe",
                        lambda *_a, **_k: SimpleNamespace(stdout=said, returncode=0))
    assert lengths._made_sound_end(tmp_path / "v0.mkv", tmp_path) == 20.0


@pytest.mark.parametrize(("sound", "asked"), [([{}], ["v0"]), ([], [])], ids=["sound", "none"])
def test_the_top_rung_is_asked_where_its_sound_ends(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sound: list, asked: list) -> None:
    monkeypatch.setattr(lengths, "_made_end", lambda *_a: 60.0)
    heard: list[str] = []
    monkeypatch.setattr(lengths, "_made_sound_end",
                        lambda path, _w: heard.append(path.stem) or 48.0)
    monkeypatch.setattr(lengths._Source, "after", lambda _self, picture, sound, what:
                        f"{what}: {picture} against {sound}")
    outputs = [SimpleNamespace(partial=tmp_path / f"{n}.partial", rung=SimpleNamespace(id=n))
               for n in ("v1", "v0")]
    check = lengths.check_of(tmp_path / "x", {"duration_ms": 60_000, "video": {},
                                              "audio": sound})
    assert check(outputs, "") == ("v0: 60.0 against 48.0" if sound else None)
    assert heard == asked
