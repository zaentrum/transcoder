"""The proof of a title and its sound (sync.apart): `verified.ok` only where every
sound track lies to the picture as in the source, over the whole length, and
where the source's own clocks don't contradict each other."""

from __future__ import annotations

import math
import re
import subprocess
from collections.abc import Callable, Sequence
from itertools import accumulate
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
@pytest.mark.parametrize(("pid", "seconds"), [(SOUND, 5), (SOUND, -3), (PICTURE, -3)],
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
            if last is not None and now < last:
                sound.picture_stepped(now - last - STEP, now < last - 0.1)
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
], ids=["steady", "on", "back", "a little on", "at the end", "12 s lost", "0.5 s lost",
        "joined", "back unlike", "a long step, a little unlike", "the picture's back",
        "there and back"])
def test_whether_the_sources_clocks_agree(sound: list, picture: list | None,
                                          moves: float | None) -> None:
    # The same with the picture a while ahead of its sound in the file.
    for ahead in (0.0, 0.6):
        why = _why(_sound(sound, picture, ahead))
        assert (why is None) is (moves is None), why
        assert moves is None or f"moves {moves:.2f} s against the picture" in why, why


# ------------------------------------------ streams that lead each other in the file

PACKET = 0.032                     # of AC-3


def _swing(much: float, turn: float = 3.1) -> Callable[[float], float]:
    """A picture sent 0.6 s ahead of its time, and `much` more or less in turns."""
    return lambda t: 0.6 + much * math.sin(t / turn)


def _file(monkeypatch: pytest.MonkeyPatch, seconds: float, lead: Callable[[float], float], *,
          lost: Sequence[tuple[float, float]] = (), steps: Sequence[tuple[float, float]] = (),
          picture: Sequence[tuple[float, float]] = (), sound_lead: float = 0.1,
          group: int = 4) -> ff.SourcePackets:
    """What ffprobe lists of a file whose picture is written `lead` seconds ahead of
    its time and whose sound `sound_lead`, `group` packets at once. Sound is missing
    (from, how long); each of `steps` (from, by) moves the sound's clock from there on,
    and each of `picture` the picture's: written after the streams were laid out."""
    def said(t: float, moved: Sequence[tuple[float, float]]) -> float:
        return round(t + sum(by for at, by in moved if t >= at - 1e-6), 6)

    times = [n * STEP for n in range(round(seconds / STEP))]
    # No picture is written ahead of the one before it.
    rows = [(place, "video", said(t, picture), STEP)
            for t, place in zip(times, accumulate((t - lead(t) for t in times), max), strict=True)]
    rows += [(n // group * group * PACKET - sound_lead, "audio", said(n * PACKET, steps), PACKET)
             for n in range(round(seconds / PACKET))
             if not any(a <= n * PACKET < a + b for a, b in lost)]
    rows.sort(key=lambda row: row[0])
    monkeypatch.setattr(ff, "_listed_lines", lambda *_a: iter(
        ("packet", {"stream_index": str(int(kind == "audio")), "codec_type": kind, "flags": "K__",
                    "pts_time": str(at), "dts_time": str(at), "duration_time": str(lasts)})
        for _place, kind, at, lasts in rows))
    packets = ff.source_packets(Path("x.ts"), 0)
    assert packets is not None
    return packets


def _copied(packets: ff.SourcePackets, clock_jumps: bool = True) -> str | None:
    """Why a copy of it is no proof."""
    return ff._sound_apart(SimpleNamespace(codec="mpeg2video", fps=25.0, clock_jumps=clock_jumps),
                           packets, packets.count, None, 1)


UNTOLD = "can't be told whether sound is missing there or lies apart"


@pytest.mark.parametrize(("seconds", "lead", "lost"), [
    (60, _swing(0.2), [(30, 0.3)]), (60, _swing(0.2, 2), [(41, 0.4)]),
    (600, _swing(0.2), [(31 + 57 * n, 0.3) for n in range(10)]),
    (60, _swing(0.05), [*((31 + 0.5 * n, 0.3) for n in range(3)), (45, 0.06)]),
    (60, _swing(0), [(1.5, 0.3)]), (60, _swing(0), [(58, 0.3)]),
    # Each too short to be told, and all of them not.
    (60, _swing(0), [(20 + 4 * n, 0.06) for n in range(3)]),
    # Behind the last picture in the file, and near it, where the rest is written out.
    (60, _swing(0), [(59.6, 0.3)]), (60, lambda t: 0.7 - max(0, t - 58) * 0.4, [(58.2, 0.25)]),
    # In a clip too short to say how the lead varies over 5 s.
    (15, _swing(0), [(6, 5)]), (60, _swing(0.2), [(30, 6)])],
    ids=["one", "one of another place", "ten in ten minutes", "close together", "at the start",
         "near the end", "a little, three times", "at the end", "close to the end",
         "in a short clip", "6 s"])
def test_sound_that_is_missing_keeps_the_proof(
        monkeypatch: pytest.MonkeyPatch, seconds: float, lead: Callable, lost: list) -> None:
    assert _copied(_file(monkeypatch, seconds, lead, lost=lost)) is None


# Packets of 32 ms missing at one place each.
SHORT = (3, 1, 6, 6, 5, 6, 2, 1, 4, 4)


@pytest.mark.parametrize("seconds", [120, 600])
@pytest.mark.parametrize(("much", "turn"), [(0, 3), (0.2, 3), (0.2, 2), (0.4, 3)])
def test_a_few_packets_missing_here_and_there_keep_the_proof(
        monkeypatch: pytest.MonkeyPatch, seconds: int, much: float, turn: float) -> None:
    # Hardly one of them can be told by itself, and in all they are 1.2 s.
    places = [seconds * (n + 0.4) / 10 for n in range(10)]
    lost = [(at, n * PACKET) for at, n in zip(places, SHORT, strict=True)]
    lead = _swing(much, turn)
    assert _copied(_file(monkeypatch, seconds, lead, lost=lost, group=1)) is None
    # As much where it is the clock that goes on, or some of it is, or it goes
    # back meanwhile and the two come to little.
    small = [(at, 0.064) for at in places]
    assert _copied(_file(monkeypatch, seconds, lead, steps=small, group=1)) is not None
    assert _copied(_file(monkeypatch, seconds, lead, steps=small[::2], lost=lost[1::2],
                         group=1)) is not None
    back = [(at + seconds / 20, -0.1) for at in places[::3]]
    assert _copied(_file(monkeypatch, seconds, lead, steps=back, lost=lost, group=1)) is not None


@pytest.mark.parametrize(("steps", "lost"), [
    # On by 0.17 s in all, with a loss between that has the first one asked.
    ([(10, 0.09), (30, 0.08)], [(20, 0.064)]),
    # Back by 0.18 s, and as much sound missing: the sound's clock ends where it was.
    ([(20, -0.09), (40, -0.09)], [(10, 0.064), (30, 0.064), (50, 0.064)])],
    ids=["what was let go counts on", "on and back"])
def test_short_losses_hide_no_steps(monkeypatch: pytest.MonkeyPatch, steps: list,
                                    lost: list) -> None:
    why = _copied(_file(monkeypatch, 60, _swing(0), steps=steps, lost=lost, group=1))
    assert why is not None and UNTOLD in why, why


def test_sound_missing_ahead_of_the_first_picture_in_the_file(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # The sound is written 0.8 s ahead: no picture lies beside it yet. That both
    # streams end together says it; a clock that stepped would end later.
    late = {"sound_lead": 0.8, "lead": lambda _t: 0.0}
    assert _copied(_file(monkeypatch, 40, lost=[(0.6, 0.3)], **late)) is None
    assert UNTOLD in (_copied(_file(monkeypatch, 40, steps=[(0.6, 0.3)], **late)) or "")
    # Nor does it where another step might have made them end together.
    assert _copied(_file(monkeypatch, 40, steps=[(0.6, 0.3), (20, -0.3)], **late)) is not None
    why = _copied(_file(monkeypatch, 40, steps=[(0.6, 0.2), (20, -0.14)], **late))
    assert why is not None and UNTOLD in why, why


def test_a_step_shortly_after_a_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    # As one of 0.7 s the two could be sound missing; that would hide the step.
    why = _copied(_file(monkeypatch, 60, _swing(0.3, 1), lost=[(30, 0.5)], steps=[(31.3, 0.2)]))
    assert why is not None and UNTOLD in why, why
    # What lies between them is too short to say how far the lead moved.
    why = _copied(_file(monkeypatch, 60, _swing(0), lost=[(30, 0.3)], steps=[(30.5, -0.2)],
                        group=1))
    assert why is not None and UNTOLD in why, why


def test_a_step_the_lead_could_hide_is_no_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    def jumps(t: float) -> float:
        return (0.2, 1.0, 0.5, 0.9, 0.3)[int(t / 1.3) * 7 % 5]

    # The same is said of both, for nobody can know.
    for kind in ({"lost": [(30, 0.3)]}, {"steps": [(30, 0.3)]}):
        why = _copied(_file(monkeypatch, 60, jumps, **kind))
        assert why is not None and UNTOLD in why, why
    # Without a step there is nothing to tell.
    assert _copied(_file(monkeypatch, 60, jumps)) is None

    # One of over 0.15 s where the lead happens to go the other way by as much.
    def other_way(t: float) -> float:
        return 0.8 + 0.2 * math.sin(t) + (0.2 if t >= 30 else 0)

    why = _copied(_file(monkeypatch, 60, other_way, steps=[(30, 0.2)]))
    assert why is not None and UNTOLD in why, why


@pytest.mark.parametrize("steps", [
    # On by 0.6 s from 8 to 32 s, and small ones there and back between.
    [(8, 0.6), (32, -0.6), *((9.5 + 1.5 * n, 0.06) for n in range(15)),
     *((10.2 + 1.5 * n, -0.06) for n in range(15))],
    [(10, 5), (11.9, -5)], [(10, 5), (10.3, -5)], [(20, 0.35)], [(20, -0.35)], [(0.3, 0.5)],
    [(39, 0.5)],
    # Each too small to be called a step: 0.68 s in all.
    [(5 + 2 * n, 0.045) for n in range(15)], [(5 + 2 * n, -0.045) for n in range(15)],
    [(5 + 1.5 * n, 0.02) for n in range(20)]],
    ids=["a chain", "there and back", "there and back at once", "on", "back", "at the start",
         "at the end", "creeping on", "creeping back", "creeping slowly"])
@pytest.mark.parametrize("much", [0, 0.2])
def test_a_sound_clock_that_stepped_is_no_proof(monkeypatch: pytest.MonkeyPatch, steps: list,
                                                much: float) -> None:
    assert _copied(_file(monkeypatch, 40, _swing(much), steps=steps)) is not None


@pytest.mark.parametrize("every", [1, 3, 6])
def test_small_steps_are_judged_where_they_began(monkeypatch: pytest.MonkeyPatch,
                                                 every: int) -> None:
    # Two come to a step of 0.09 s, of which less than half is seen where the second is.
    steps = [(3 + every * n, 0.043 if n % 2 else 0.049) for n in range(8)]
    assert _copied(_file(monkeypatch, 60, _swing(0), steps=steps, group=1)) is not None


@pytest.mark.parametrize(("by", "moved", "varies", "least", "told"), [
    (0.5, 0.05, 0.1, 0.5, "lost"), (0.5, 0.45, 0.1, 0.5, "moved"), (-0.5, -0.5, 0.1, -0.5, "moved"),
    # It could be hidden, and so could the shortest of several taken as one.
    (0.25, 0.05, 0.1, 0.25, None), (0.9, 0.05, 0.1, 0.2, None), (0.9, 0.05, 0.1, -0.2, None),
    (0.5, 0.19, 0.1, 0.5, "lost"), (0.31, 0.15, 0.1, 0.31, "lost"), (0.31, 0.17, 0.1, 0.31, None),
    (0.5, 0.21, 0.1, 0.5, None), (0.5, 1.5, 0.1, 0.5, "unlike"),
    (0.14, 0.14, 0.03, 0.14, None)])
def test_what_a_step_is_as_the_lead_moves_with_it(by: float, moved: float, varies: float,
                                                  least: float, told: str | None) -> None:
    assert sync._told(by, (moved, varies), least) == told


def test_a_picture_clock_that_creeps_back_is_no_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    back = [(5 + 3 * n, -0.09) for n in range(10)]
    assert _copied(_file(monkeypatch, 40, _swing(0), picture=back)) is not None


def test_a_step_that_a_loss_hides_in_part_is_no_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    # 0.4 s missing where the clock is set back by 0.5 s: it steps by 0.1 s only.
    why = _copied(_file(monkeypatch, 60, _swing(0), lost=[(30, 0.4)], steps=[(30.4, -0.5)]))
    assert why is not None and UNTOLD in why, why


@pytest.mark.parametrize("ahead", [0.0, 0.4, -0.4])
def test_where_both_clocks_start_over_each_part_has_its_own_pictures(
        monkeypatch: pytest.MonkeyPatch, ahead: float) -> None:
    # The new part's sound starts `ahead` of its first picture.
    packets = _file(monkeypatch, 60, _swing(0.2), steps=[(40 - ahead, -20)], picture=[(40, -20)])
    assert _copied(packets) is None
    source, joined = packets.sounds[0], [n * STEP for n in range(1500)]
    src = SimpleNamespace(codec="mpeg2video", fps=25.0, clock_jumps=True)
    heard = [n * PACKET for n in range(source.count)]

    def why(sound: list[float]) -> str | None:
        return ff._sound_apart(src, packets, 1500, ff.MadePackets(1500, tuple(joined), (sound,)), 1)

    assert why(heard) is None
    # And a place behind the join is said as it is met in the title.
    assert why([t + (1 if t > 50 else 0) for t in heard]) == (
        "sound track 1 is 1.00 s apart from the picture at 50.02 s")
    said = _copied(_file(monkeypatch, 60, _swing(0), steps=[(40, -20), (50, 0.5)],
                         picture=[(40, -20)]))
    assert said is not None and "contradict each other at 49.98 s" in said, said


def test_many_recordings_joined_add_up_to_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each 2 s long, its sound 0.016 s longer: whole packets of it.
    cells = {"steps": [(2.016 * n, -2.016) for n in range(1, 30)],
             "picture": [(2.0 * n, -2.0) for n in range(1, 30)]}
    assert _copied(_file(monkeypatch, 58, _swing(0), **cells)) is None


def test_the_way_times_are_written_is_no_step() -> None:
    # Eight packets of 21.33 ms at once, in whole milliseconds: the ninth seems late.
    sound = sync.Sound()
    for n in range(4000):
        first = n // 8 * 8
        sound.add(math.floor(first * 21.3333) / 1000 + (n - first) * 0.021 + (first % 3) * 0.002,
                  0.021, n * 0.0213333)
    assert (sound.steps, _why(sound)) == ([], None)
    # Each packet says 32 ms and the next follows after 44.
    sound = sync.Sound()
    for n in range(1000):
        sound.add(0.044 * n, 0.032, 0.044 * n)
    assert ([s.small for s in sound.steps], _why(sound)) == ([], None)


@pytest.mark.parametrize("by", [0.0, 0.1])
def test_a_recording_joined_has_a_lead_of_its_own(monkeypatch: pytest.MonkeyPatch,
                                                  by: float) -> None:
    # Its sound may end 0.1 s after its picture.
    over = {"steps": [(40, -20 + by)], "picture": [(40, -20)]}
    assert _copied(_file(monkeypatch, 60, lambda t: 0.6 if t < 40 else 1.2, **over)) is None
    # Nor does a lead that is longer by as much say that nothing moved there.
    over = {"steps": [(20, -19.92), (40, -19.92)], "picture": [(20, -20), (40, -20)]}
    why = _copied(_file(monkeypatch, 60, lambda t: 0.6 + 0.08 * (t // 20), **over))
    assert why is not None and UNTOLD in why, why


@pytest.mark.parametrize(("back", "lost"), [(0.5, 0.4), (0.5, 0.7), (8, 8.5), (8, 1), (8, 8)])
@pytest.mark.parametrize("much", [0, 0.2])
def test_sound_missing_where_both_clocks_start_over(monkeypatch: pytest.MonkeyPatch, back: float,
                                                    lost: float, much: float) -> None:
    # Where as much is missing as the clocks go back by, or more, the sound's
    # goes on: the picture's alone starts over.
    packets = _file(monkeypatch, 60, _swing(much), lost=[(30, lost)], steps=[(30 + lost, -back)],
                    picture=[(30, -back)])
    heard = [n * PACKET for n in range(1875) if not 30 <= n * PACKET < 30 + lost]
    src = SimpleNamespace(codec="mpeg2video", fps=25.0, clock_jumps=True)

    def why(by: float) -> str | None:
        made = ff.MadePackets(1500, tuple(PICTURES), ([t + (by if t > 30 else 0) for t in heard],))
        return ff._sound_apart(src, packets, 1500, made, 1)

    if back == lost or (much and lost > back):
        # The sound has no step at all to say where; or the lead may have moved
        # as much while nothing was there.
        assert UNTOLD in (why(0) or "")
        return
    assert why(0) is None
    assert "1.00 s apart from the picture" in (why(1) or "")


def test_the_last_sound_ahead_of_a_join_moved_with_what_comes_after_it(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # It lies in the file behind the new recording's first pictures, and a
    # reader that corrects the clocks there moves it with them.
    packets = _file(monkeypatch, 60, lambda _t: -0.3, lost=[(30, 0.9)], steps=[(30.9, -0.5)],
                    picture=[(30, -0.5)])
    heard = [n * PACKET for n in range(1875) if not 30 <= n * PACKET < 30.9]
    src = SimpleNamespace(codec="mpeg2video", fps=25.0, clock_jumps=True)

    def why(by: float) -> str | None:
        sound = [t + (by if 29.7 <= t < 30 else 0) for t in heard]
        return ff._sound_apart(src, packets, 1500, ff.MadePackets(1500, tuple(PICTURES), (sound,)),
                               1)

    assert why(0) is None
    assert why(0.5) == "sound track 1 is 0.50 s apart from the picture at 29.73 s"


def test_a_sound_that_begins_after_the_pictures_clock_started_over(
        monkeypatch: pytest.MonkeyPatch) -> None:
    packets = _file(monkeypatch, 60, _swing(0), lost=[(0, 35)], steps=[(30, -20)],
                    picture=[(30, -20)])
    heard = [n * PACKET for n in range(1875) if n * PACKET >= 35]
    made = ff.MadePackets(1500, tuple(PICTURES), (heard,))
    src = SimpleNamespace(codec="mpeg2video", fps=25.0, clock_jumps=True)
    assert ff._sound_apart(src, packets, 1500, made, 1) is None


def test_a_part_without_pictures_of_its_own_can_not_be_told(
        monkeypatch: pytest.MonkeyPatch) -> None:
    sound = _file(monkeypatch, 60, _swing(0), steps=[(40, -20)]).sounds[0]
    said = sync._moved(sound, [0.0] * sound.count, PICTURES, [0.0] * 1500, STEP, "it", 0.0)
    assert said is not None and "can't be told which pictures belong to it" in said, said


def test_a_gap_is_closed_in_an_mpeg_stream_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    packets = _file(monkeypatch, 60, _swing(0), lost=[(20, 12)])
    assert "which a reader of the file closes" in (_copied(packets) or "")
    assert _copied(packets, clock_jumps=False) is None


def test_long_packets_and_ones_that_do_not_say_how_long_they_are(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # PCM in blocks of 3 s, the third and all after it 0.2 s late.
    sound = sync.Sound()
    for n in range(10):
        sound.add(3.0 * n + (0.2 if n >= 2 else 0), 3.0, 3.0 * n)
    assert UNTOLD in (_why(sound) or "")
    # FLAC of 96 ms a packet, its length not said: no packet is a step.
    sound = sync.Sound()
    for n in range(300):
        sound.add(0.096 * n, 0.0, 0.096 * n)
    assert (sound.steps, _why(sound)) == ([], None)


def test_what_can_not_be_judged_is_no_proof_and_no_failure(
        monkeypatch: pytest.MonkeyPatch) -> None:
    packets = _file(monkeypatch, 10, _swing(0))
    monkeypatch.setattr(sync, "apart", lambda *_a, **_k: 1 / 0)
    assert "could not be judged" in (_copied(packets) or "")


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
    assert 6005 in sound.index and [round(s.by, 2) for s in sound.steps] == [0.2]
    assert "moves 0.20 s" in (_why(sound) or "")
