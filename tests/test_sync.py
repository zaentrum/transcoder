"""The proof of a title and its sound (sync.apart): `verified.ok` only where every
sound track lies to the picture as in the source, over the whole length, and
where the source's own clocks don't contradict each other."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import fieldcode as fc
import pytest
from test_fields_real import _contract, _run
from test_film_times import (
    LADDER,
    PICTURE,
    SOUND,
    _film,
    _matroska,
    _packets_dropped,
    _stepped,
    needs_ffmpeg,
)

from transcoder import ffmpeg as ff
from transcoder import sync

# ------------------------------------------------- made titles, through the worker


def _said(tmp_path: Path, src: Path, ladder: str = LADDER) -> dict:
    ok, client, inbox = _run(tmp_path, src, ladder=ladder)
    assert ok, client.steps
    return _contract(inbox)["scan"]


# A second sound track, `seconds` long, from `at` on.
def _second(seconds: float, at: float = 0) -> tuple[str, ...]:
    return ("-map", "0:a", "-filter:a:1", f"atrim=end={seconds},asetpts=PTS+{at}/TB")


@needs_ffmpeg
@pytest.mark.parametrize(("pid", "seconds"), [(SOUND, 8), (SOUND, -3), (PICTURE, -3)],
                         ids=["sound on", "sound back", "picture back"])
def test_one_clock_that_steps_alone_is_no_proof(tmp_path: Path, pid: int, seconds: float) -> None:
    src = _stepped(_film(tmp_path / "clip.ts", seconds=20), pid, 10, seconds)
    scan = _said(tmp_path, src)
    v = scan["verified"]
    assert (v["ok"], v["complete"], scan["done"]) == (False, True, "inverse-telecine"), v
    said = re.fullmatch(r"the source's clocks contradict each other at [\d.]+ s: "
                        r"sound track 1 moves ([\d.]+) s against the picture", v["why"])
    assert said and float(said[1]) == pytest.approx(abs(seconds), abs=0.05), v


@needs_ffmpeg
def test_sound_lost_in_one_of_two_tracks_is_no_proof(tmp_path: Path) -> None:
    # 12 s of the second: ffmpeg closes the gap, and both of its ends, and the
    # first track's, say nothing of it.
    src = _film(tmp_path / "clip.ts", seconds=20, extra=("-map", "0:a"))
    v = _said(tmp_path, _packets_dropped(src, SOUND + 1, 4, 16))["verified"]
    assert (v["ok"], v["complete"]) == (False, True)
    assert v["why"].startswith("sound track 2 is 12.") and "apart from the picture" in v["why"], v


@needs_ffmpeg
def test_a_copy_whose_sound_a_reader_closes_is_no_proof(tmp_path: Path) -> None:
    # The top rung is the source, whose sound the packager reads.
    whole = tmp_path / "clip.ts"
    graph = (f"{fc._background(720, 576, '25', 20.5, 0)}[b];{fc._code('25', 20.5, 0)}[c];"
             "[b][c]overlay=8:8,trim=end_frame=500,setfield=prog[v]")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex", graph, "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=20", "-map", "[v]", "-map", "0:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-bf", "2", "-g", "50",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(whole)],
        check=True, stdin=subprocess.DEVNULL)
    assert _said(tmp_path / "whole", whole)["verified"]["ok"] is True
    lost = _packets_dropped(whole, SOUND, 4, 16)
    v = _said(tmp_path / "lost", lost)["verified"]
    assert v["ok"] is False and "which a reader of the file closes" in v["why"], v


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mkv"])
@pytest.mark.parametrize(("sound_at", "extra"), [
    ("aselect='not(between(t\\,6\\,11))'", ()), ("aselect='gt(t\\,3)'", ()),
    ("aselect='lt(t\\,15)'", ()), ("", _second(8)), ("", _second(8, 5))],
    ids=["silent for 5 s", "starts late", "ends early", "commentary", "commentary later on"])
def test_sound_that_is_not_there_all_the_time_keeps_the_proof(
        tmp_path: Path, ext: str, sound_at: str, extra: tuple) -> None:
    src = _film(tmp_path / "clip.ts", seconds=20, sound_at=sound_at, extra=extra)
    v = _said(tmp_path, _matroska(src) if ext == "mkv" else src)["verified"]
    assert (v["ok"], v["why"]) == (True, None)


# ------------------------------------------------------------------- in figures

STEP = 0.04


def _clock(seconds: float = 60, *steps: tuple[float, float], lost: tuple = (0, 0)) -> list:
    """(place in the file, time) of a packet every 0.04 s: each of `steps`
    (from, by) moves the times behind it; those between `lost` are not there."""
    return [(t, t + sum(by for at, by in steps if t >= at - 1e-9))
            for t in (n * STEP for n in range(round(seconds / STEP)))
            if not lost[0] <= t < lost[1]]


def _sound(clock: list, picture: list | None = None, ahead: float = 0.0) -> sync.Sound:
    """The sound stream of these packets, beside a picture whose lie `ahead` of
    it in the file."""
    sound, pictures, last = sync.Sound(), list(picture or _clock()), None
    for place, at in clock:
        while pictures and pictures[0][0] <= place + ahead:
            now = pictures.pop(0)[1]
            if last is not None and now < last - 0.1:
                sound.picture_stepped(now - last)
            last = now
        sound.add(at, STEP, last)
    return sound


def _why(sound: sync.Sound, **kw) -> str | None:
    return sync.apart([sound], 0.0, closes=False, **kw)


@pytest.mark.parametrize(("sound", "picture", "moves"), [
    (_clock(), None, None),
    (_clock(60, (30, 8)), None, 8), (_clock(60, (30, -3)), None, 3),
    (_clock(60, (30, 0.2)), None, 0.2), (_clock(60, (58, 8)), None, 8),
    # Sound that is missing: both clocks went on.
    (_clock(lost=(20, 32)), None, None), (_clock(lost=(20, 20.5)), None, None),
    # Both set back, alike and not.
    (_clock(60, (30, -30)), _clock(60, (30, -30)), None),
    (_clock(60, (30, -8)), _clock(60, (30, -3)), 5),
    (_clock(60, (30, -8)), _clock(60, (30, -7.6)), 0.4),
    (_clock(), _clock(60, (30, -3)), 3),
    # On and back again: contradicted between the two.
    (_clock(60, (20, 4), (40, -4)), None, 4),
    # Each alone too little to say so.
    (_clock(60, (20, 0.12), (40, 0.12)), None, 0.24),
], ids=["steady", "on", "back", "a little on", "at the end", "12 s lost", "0.5 s lost",
        "joined", "back unlike", "a long step, a little unlike", "the picture's back",
        "there and back", "little by little"])
def test_whether_the_sources_clocks_agree(sound: list, picture: list | None,
                                          moves: float | None) -> None:
    # The same with the picture a while ahead of its sound in the file.
    for ahead in (0.0, 0.6):
        why = _why(_sound(sound, picture, ahead))
        assert (why is None) is (moves is None), why
        assert moves is None or f"moves {moves:.2f} s against the picture" in why, why


def _made(sound: sync.Sound, clock: list, *moved: tuple[float, float]) -> list[float]:
    """The packets of an output, from each place on moved by so much."""
    return [at + sum(by for since, by in moved if place >= since) for place, at in clock]


PICTURES = [n * STEP for n in range(1500)]


@pytest.mark.parametrize(("moved", "why"), [
    ((), None), (((0, 1.5),), "1.50 s apart from the picture"), (((30, -12),), "12.00 s apart"),
    # Out in the middle alone, both ends as they were.
    (((20, -0.5), (40, 0.5)), "0.50 s apart from the picture at 20.00 s"),
    (((0, 0.08),), None), (((0, 0.12),), "0.12 s apart")],
    ids=["in step", "all of it", "from halfway", "in the middle", "a little", "more"])
def test_every_packet_is_moved_as_the_picture_beside_it(moved: tuple, why: str | None) -> None:
    clock = _clock()
    sound = _sound(clock)
    said = _why(sound, made=[_made(sound, clock, *moved)], pictures=PICTURES, shown=PICTURES)
    assert (said is None) if why is None else (said is not None and why in said), said


@pytest.mark.parametrize(("rate", "shown"), [
    (1.0, PICTURES), (1.25, [n * STEP * 1.25 for n in range(1200)]),
    (0.5, [n * STEP / 2 for n in range(3000)])], ids=["as many", "decimated", "field rate"])
def test_the_picture_is_followed_through_a_change_of_its_rate(rate: float, shown: list) -> None:
    clock = _clock()
    sound = _sound(clock)

    def why(by: float) -> str | None:
        # From 40 s on the picture comes `by` seconds later, and the sound not.
        return _why(sound, made=[_made(sound, clock)], pictures=PICTURES, rate=rate,
                    shown=[t + (by if t >= 40 else 0) for t in shown])

    assert why(0.0) is None
    said = why(2.0)
    assert said is not None and "2.00 s apart from the picture at 4" in said, said


def test_times_that_vary_and_a_file_that_starts_late() -> None:
    # Every tenth picture late by a quarter of a frame; the file's start at 5 s.
    pictures = [5 + t + (0.01 if n % 10 == 0 else 0) for n, t in enumerate(PICTURES)]
    clock = [(place + 5, at + 5) for place, at in _clock()]
    sound = _sound(clock, [(t, t) for t in pictures])
    made = [at - 5 for _place, at in clock]
    assert sync.apart([sound], 5.0, closes=False, made=[made], pictures=pictures,
                      shown=[t - 5 for t in pictures]) is None
    late = sync.apart([sound], 5.0, closes=False, made=[[t + 1 for t in made]], pictures=pictures,
                      shown=[t - 5 for t in pictures])
    assert late == "sound track 1 is 1.00 s apart from the picture at 0.00 s"


def test_recordings_joined_are_followed_part_by_part() -> None:
    # Both clocks start over at 30 s, and ffmpeg moved the second part's on.
    clock = _clock(60, (30, -30))
    sound = _sound(clock, clock)
    pictures = [(sync.PART_SECONDS if place >= 30 else 0) + at for place, at in clock]
    assert _why(sound, made=[PICTURES], pictures=pictures, shown=PICTURES) is None
    said = _why(sound, made=[_made(sound, _clock(), (30, 3))], pictures=pictures, shown=PICTURES)
    assert said is not None and "3.00 s apart" in said, said


def test_a_track_that_is_not_there_whole_is_no_proof() -> None:
    clock = _clock()
    sound = _sound(clock)
    kw = {"pictures": PICTURES, "shown": PICTURES}
    assert _why(sound, made=[PICTURES[:-1]], **kw) == (
        "sound track 1 has 1499 packets, the source's 1500")
    assert _why(sound, made=[], **kw) == "0 of the source's 1 sound tracks"
    untimed = sync.Sound()
    untimed.add(None, 0.0, 0.0)
    assert _why(untimed, made=[[0.0]], **kw) == "sound track 1 has no times"
    # The second of two is asked too.
    late = [t + 1 for t in PICTURES]
    said = sync.apart([sound, sound], 0.0, closes=True, made=[PICTURES, late], **kw)
    assert said is not None and said.startswith("sound track 2 is 1.00 s apart")
    # Nothing to hold the sound against.
    for missing in ("pictures", "shown"):
        assert _why(sound, made=[PICTURES], **{**kw, missing: ()}) == "the pictures have no times"
    # One time that is not said is left out.
    assert _why(sound, made=[[math.nan, *PICTURES[1:]]], **kw) is None


@pytest.mark.parametrize(("by", "proof"), [(0.2, True), (0.3, False)])
def test_a_slow_picture_leaves_the_sound_more_room(by: float, proof: bool) -> None:
    # 10 pictures a second: a frame and a half says little of a step.
    slow = PICTURES[::2]
    sound = _sound(_clock())
    said = _why(sound, made=[[t + by for t in PICTURES]], pictures=slow, shown=slow, frame=0.1)
    assert (said is None) is proof, said


@pytest.mark.parametrize(("codec", "laid", "read", "shown"), [
    # Each picture two packets, a field each, as H.264 has them; and ahead of
    # the first keyframe five pictures no decoder reads.
    ("h264", [t + half for t in PICTURES for half in (0, STEP / 2)], 1500, PICTURES),
    ("mpeg2video", PICTURES, 1495, PICTURES[5:])], ids=["fields", "leading pictures"])
def test_a_frame_made_is_held_against_the_picture_it_was_made_of(
        codec: str, laid: list, read: int, shown: list) -> None:
    src = SimpleNamespace(codec=codec, fps=25.0, clock_jumps=True)
    packets = ff.SourcePackets(len(laid), sounds=(_sound(_clock()),), laid=tuple(laid))

    def why(sound: list) -> str | None:
        return ff._sound_apart(src, packets, read, ff.MadePackets(read, tuple(shown), (sound,)), 1)

    assert why(PICTURES) is None
    assert "0.15 s apart" in (why([t + 0.15 for t in PICTURES]) or "")


@pytest.mark.parametrize(("lost", "closes", "proof"), [
    ((20, 32), True, False), ((20, 32), False, True), ((20, 29), True, True)],
    ids=["an MPEG stream", "Matroska", "less than is closed"])
def test_a_gap_in_the_sound_of_a_copy(lost: tuple, closes: bool, proof: bool) -> None:
    said = sync.apart([_sound(_clock(lost=lost))], 0.0, closes=closes)
    assert (said is None) is proof, said


def test_many_packets_a_second_are_thinned_and_a_step_among_them_is_not() -> None:
    sound = sync.Sound()
    for n in range(12_000):
        at = n / 1200 + (0.2 if n >= 6005 else 0)
        sound.add(at, 1 / 1200, n / 1200)
    assert sound.count == 12_000 and len(sound.at) < 600
    assert 6005 in sound.index and [round(s, 2) for _i, s in sound.steps] == [0.2]
    assert "moves 0.20 s" in (_why(sound) or "")
