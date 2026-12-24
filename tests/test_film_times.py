"""A 3:2 film whose picture has gaps in its times (a recording with drop-outs,
a clock that jumps): its frames keep those times through the inverse telecine
(ffmpeg.ON_THE_GRID), so that the picture stays with the sound, and no such
package is a proof of the original (ffmpeg.off_the_grid).

The clips are made here, each picture numbered in a code strip
(tests/fieldcode.py), and read back frame by frame. The cases that run them
are skipped without ffmpeg 7."""

from __future__ import annotations

import bisect
import subprocess
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import fieldcode as fc
import pytest
from test_fields import TELECINE, _probe
from test_fields_guarantee import _print
from test_fields_real import _contract, _ffmpeg_major, _has, _run

from transcoder import ffmpeg as ff
from transcoder import worker
from transcoder.decision import CPU_ENCODERS, parse_ladder, plan_renditions

needs_ffmpeg = pytest.mark.skipif(
    _ffmpeg_major() < 7 or not all(_has("encoders", e) for e in ("libx265", "libx264", "aac"))
    or not all(_has("filters", f) for f in ("fieldmatch", "decimate", "telecine", "idet")),
    reason="needs ffmpeg >= 7 with libx265, libx264 and the fields filters")

FILM = 1001 / 24000         # a film frame, seconds
SOURCE = 1001 / 30000       # a frame of the source
SECONDS = 12
# Both rungs H.264: the code strip is read off the top one.
LADDER = "source:h264,144p:h264"


def _film(path: Path, *, picture_at: str = "", sound_at: str = "", sound: float = 0,
          seconds: int = SECONDS, extra: tuple[str, ...] = ()) -> Path:
    """`seconds` of a film telecined 3:2 in fields (MPEG-2, AAC), every film
    frame numbered; `picture_at`: a filter over the telecined frames, their
    times' changes; `sound_at`: the sound's; `sound`: its length where that
    is not the picture's."""
    frames = round(seconds * 24000 / 1001)
    graph = (f"{fc._background(720, 480, '24000/1001', seconds + 0.5, 0)}[b];"
             f"{fc._code('24000/1001', seconds + 0.5, 0)}[c];"
             f"[b][c]overlay=8:8,trim=end_frame={frames + 3},telecine=pattern=23,"
             f"trim=end_frame={round(seconds * 30000 / 1001)},settb=AVTB,"
             "setpts=N*1001/30000/TB,setfield=tff"
             + (f",{picture_at}" if picture_at else "") + "[v]")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex",
         graph, "-f", "lavfi", "-i",
         f"sine=frequency=440:sample_rate=48000:duration={sound or seconds}",
         "-map", "[v]", "-map", "0:a", *(["-af", sound_at] if sound_at else []),
         "-fps_mode", "passthrough", "-enc_time_base:v", "1001/30000", "-c:v", "mpeg2video",
         "-flags", "+ildct+ilme", "-q:v", "2", "-c:a", "aac", *extra, str(path)],
        check=True, stdin=subprocess.DEVNULL)
    return path


def _step(at: int, seconds: float) -> str:
    """The picture's times move `seconds` on from frame `at`."""
    return f"setpts=PTS+gte(N\\,{at})*{seconds}/TB"


def _probe_times(path: Path, stream: str, entries: str) -> list[float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
                          entries, "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return [float(x.split(",")[0]) for x in out.split() if x.split(",")[0] not in ("", "N/A")]


def _frame_times(path: Path) -> list[float]:
    return _probe_times(path, "v:0", "frame=best_effort_timestamp_time")


def _sound_times(path: Path) -> list[float]:
    return _probe_times(path, "a:0", "packet=pts_time")


def _apart(src: Path, out: Path) -> list[float]:
    """For every film frame's first showing in `out`: its time, less the time
    of its first showing in `src` moved as the sound there was moved."""
    src_times, src_seen = _frame_times(src), fc.read(src)
    first: dict[int, float] = {}
    for t, (top, bottom) in zip(src_times, src_seen, strict=True):
        first.setdefault(top, t)
        first.setdefault(bottom, t if top == bottom else t + SOURCE / 2)
    sound, made = _sound_times(src), _sound_times(out)
    assert len(made) == len(sound)
    moved = [o - s for o, s in zip(made, sound, strict=True)]
    shown: set[int] = set()
    apart = []
    for t, (top, _bottom) in zip(_frame_times(out), fc.read(out), strict=True):
        if top not in shown and top in first:
            shown.add(top)
            at = min(bisect.bisect_left(sound, first[top]), len(moved) - 1)
            apart.append(t - first[top] - moved[at])
    assert len(shown) >= SECONDS * 23, len(shown)
    return apart


def _in_step(src: Path, inbox: Path, *, had: float = 0.0) -> list[float]:
    """The top rung's picture within a film frame of the sound everywhere (and
    what the source's times are off by, `had`), at a steady rate with no hole,
    and every rung the same frames."""
    top = inbox / "prepared.mkv"
    apart = _apart(src, top)
    assert max(map(abs, apart)) <= FILM + had + 0.002, (min(apart), max(apart))
    times = _frame_times(top)
    steps = [b - a for a, b in pairwise(times)]
    assert all(abs(s - FILM) < 0.0015 for s in steps), (min(steps), max(steps))
    for other in inbox.glob("v*.mkv"):
        assert _frame_times(other) == times
    return times


def _scan(inbox: Path) -> tuple[str, bool, str]:
    scan = _contract(inbox)["scan"]
    return scan["done"], scan["verified"]["ok"], scan["verified"]["why"]


# The gaps of a title: how its picture's times are changed, the sound's
# length, and what the record says of it.
GAPS = {
    "one-of-2s": (_step(180, 2), "", SECONDS + 2, "no picture for 2.0"),
    "five-of-0.3s": ("setpts=PTS+(gte(N\\,60)+gte(N\\,120)+gte(N\\,180)+gte(N\\,240)"
                     "+gte(N\\,300))*0.3/TB", "", SECONDS + 1.5, "no picture for 0.3"),
    # Two steps of less than a hole (VERIFY_MAX_STEP), more than a slot
    # together: seen by the grid alone.
    "short-of-a-hole": ("", "", SECONDS, "a gap or a jump in the picture's times at"),
}
# 0.7 of a source frame, in the 90000ths of a second a TS counts.
SHORT_STEP = "(gte(N\\,100)+gte(N\\,200))*2102"


def _retimed(ts: Path, ticks: str) -> Path:
    """`ts` with `ticks` added to each video packet's times, the sound as it is."""
    path = ts.with_name("retimed.ts")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-copyts", "-i", str(ts), "-map",
                    "0", "-c", "copy", "-bsf:v", f"setts=pts=PTS+{ticks}:dts=DTS+{ticks}",
                    "-muxdelay", "0", str(path)], check=True, stdin=subprocess.DEVNULL)
    return path


@needs_ffmpeg
@pytest.mark.parametrize(("gap", "ext"), [
    ("one-of-2s", "ts"), ("one-of-2s", "mkv"), ("five-of-0.3s", "ts"), ("short-of-a-hole", "ts")])
def test_a_gap_is_held_and_the_picture_stays_with_the_sound(tmp_path: Path, gap: str,
                                                            ext: str) -> None:
    picture_at, sound_at, sound, why = GAPS[gap]
    src = _film(tmp_path / "clip.ts", picture_at=picture_at, sound_at=sound_at, sound=sound)
    if gap == "short-of-a-hole":
        src = _retimed(src, SHORT_STEP)
    if ext == "mkv":
        src = _matroska(src)
    ok, client, inbox = _run(tmp_path, src, ladder=LADDER)
    assert ok, client.steps
    # A step under three quarters of a slot moves nothing: it is the source's.
    _in_step(src, inbox, had=0.7 * SOURCE if gap == "short-of-a-hole" else 0.0)
    done, proof, said = _scan(inbox)
    # Still decimated, not made again for it, and no proof of the original.
    assert (done, proof) == ("inverse-telecine", False)
    assert why in said, said


def _matroska(ts: Path) -> Path:
    """The packets of `ts` in Matroska, which then names the rate it has."""
    path = ts.with_suffix(".mkv")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(ts), "-map", "0", "-c",
                    "copy", str(path)], check=True, stdin=subprocess.DEVNULL)
    return path


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mkv"])
def test_a_film_without_a_gap_comes_out_as_before(tmp_path: Path, ext: str,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    src = _film(tmp_path / "clip.ts")
    if ext == "mkv":
        src = _matroska(src)
    plan = plan_renditions(ff.ffprobe(src), parse_ladder(LADDER), CPU_ENCODERS, fields=TELECINE)

    def made(name: str) -> tuple:
        """What goes to the encoders, frame for frame (what an encoder makes
        of it differs from run to run); and what the whole run says of it."""
        jump = ff.lone_jump_chain(plan)
        graph = [*([f"[0:v:0]{jump}[c]"] if jump else []),
                 *ff.fields_graph(plan, "c" if jump else "0:v:0", "o")]
        fed = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-filter_complex",
             ";".join(graph), "-map", "[o]", "-fps_mode", "passthrough", "-f", "framemd5", "-"],
            capture_output=True, text=True, check=True).stdout
        ok, client, inbox = _run(tmp_path / name, src, ladder=LADDER)
        assert ok, client.steps
        top = inbox / "prepared.mkv"
        return fed, fc.read(top), _frame_times(top), _frame_times(inbox / "v1.mkv"), _scan(inbox)

    now = made("now")
    # As the chains were before: every frame read, and what decimate takes,
    # as it came.
    monkeypatch.setattr(ff, "ON_THE_GRID", "null")
    monkeypatch.setattr(ff, "LONE_CLOCK_JUMP", "null")
    before = made("before")
    assert now == before
    assert now[-1][:2] == ("inverse-telecine", True)


@needs_ffmpeg
def test_a_recording_begun_inside_a_group_of_pictures_keeps_its_times(tmp_path: Path) -> None:
    # The first third of a group of 90 pictures cut off: the decoder makes no
    # picture of the rest of it, and the sound is there from the start.
    whole = _film(tmp_path / "whole.ts", seconds=20,
                  extra=("-g", "90", "-sc_threshold", "1000000000"))
    data = whole.read_bytes()
    src = tmp_path / "clip.ts"
    src.write_bytes(data[int(len(data) * 30 / round(20 * 30000 / 1001)) // 188 * 188:])
    assert _frame_times(src)[0] - _sound_times(src)[0] > 1.0
    ok, client, inbox = _run(tmp_path, src, ladder=LADDER)
    assert ok, client.steps
    assert _scan(inbox)[:2] == ("inverse-telecine", False)
    # A film frame well past the first picture decoded is shown where the sound
    # has it: the picture is held from the video's first time.
    read, made = fc.read(src), fc.read(inbox / "prepared.mkv")
    moment = read[0][0] + 24
    was = next(t for t, (top, _b) in zip(_frame_times(src), read, strict=True) if top == moment)
    shown = next(t for t, (top, _b) in zip(_frame_times(inbox / "prepared.mkv"), made,
                                           strict=True) if top == moment)
    moved = _sound_times(inbox / "prepared.mkv")[0] - _sound_times(src)[0]
    assert abs(shown - was - moved) <= FILM + 0.002, (shown, was, moved)


@needs_ffmpeg
def test_a_clock_jump_ffmpeg_closes_keeps_picture_and_sound_together(tmp_path: Path) -> None:
    # Picture's and sound's clock, 15 s on at 10 s of 20 (a shorter clip is
    # not examined: its windows lie in the jump).
    src = _film(tmp_path / "clip.ts", picture_at=_step(300, 15),
                sound_at="asetpts=PTS+gte(T\\,10)*15/TB", seconds=20)
    ok, client, inbox = _run(tmp_path, src, ladder=LADDER)
    assert ok, client.steps
    apart = _apart(src, inbox / "prepared.mkv")
    assert max(map(abs, apart)) <= FILM + 0.002, (min(apart), max(apart))
    times = _frame_times(inbox / "prepared.mkv")
    assert len(times) == 480 and times[-1] < 20.5, (len(times), times[-1])
    assert _scan(inbox)[:2] == ("inverse-telecine", False)


@needs_ffmpeg
def test_a_clock_jump_loses_no_picture_of_a_deinterlace(tmp_path: Path) -> None:
    # 25 i video whose clock, picture's and sound's, jumps 15 s on at 10 s:
    # every frame but the one ffmpeg leaves at its own time.
    src = tmp_path / "clip.ts"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=720x576:rate=50:duration=20,tinterlace=mode=interleave_top,"
         "setpts=PTS+gte(N\\,250)*15/TB", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=20", "-af",
         "asetpts=PTS+gte(T\\,10)*15/TB", "-fps_mode", "passthrough", "-c:v", "mpeg2video",
         "-flags", "+ildct+ilme", "-field_order", "tt", "-c:a", "aac", str(src)],
        check=True, stdin=subprocess.DEVNULL)
    ok, client, inbox = _run(tmp_path, src, ladder=LADDER)
    assert ok, client.steps
    times = _frame_times(inbox / "prepared.mkv")
    assert _contract(inbox)["scan"]["done"] == "deinterlaced-frame"
    assert len(times) == 499 and times[-1] < 20.5, (len(times), times[-1])


@needs_ffmpeg
def test_every_caption_pair_comes_through_a_gap(tmp_path: Path) -> None:
    whole = fc.make(tmp_path / "whole.mkv", "film32:12", captions=True)
    src = tmp_path / "clip.mkv"
    later = "PTS+gte(N\\,180)*2/TB"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(whole), "-map", "0",
                    "-c", "copy", "-bsf:v", f"setts=pts={later}:dts={later.replace('PTS', 'DTS')}",
                    str(src)], check=True, stdin=subprocess.DEVNULL)
    ok, client, inbox = _run(tmp_path, src, ladder=LADDER)
    assert ok, client.steps
    times = _frame_times(inbox / "prepared.mkv")
    assert _contract(inbox)["scan"]["done"] == "inverse-telecine"
    assert times[-1] - times[0] > 13.5
    assert fc.caption_pairs(inbox / "prepared.mkv") == fc.caption_pairs(src)


# ------------------------------------------------- one stream's clock alone

# The PIDs ffmpeg's TS muxer gives the picture and the sound.
PICTURE, SOUND = 0x100, 0x101


def _pes_times(data: bytearray, i: int) -> tuple[list[int], list[int]]:
    """Where the TS packet at `i` holds the times (PTS, DTS) of a PES that
    starts in it, and those; none where none does."""
    # Its payload lies after any adaptation field.
    at = i + 4 + (1 + data[i + 4] if data[i + 3] & 0x20 else 0)
    if not data[i + 1] & 0x40 or data[at:at + 3] != b"\x00\x00\x01":
        return [], []
    fields = [at + 9] if data[at + 7] & 0x80 else []
    fields += [at + 14] if data[at + 7] & 0x40 else []
    return fields, [(data[f] >> 1 & 7) << 30 | data[f + 1] << 22 | data[f + 2] >> 1 << 15
                    | data[f + 3] << 7 | data[f + 4] >> 1 for f in fields]


def _packets_dropped(ts: Path, pid: int, start: float, end: float) -> Path:
    """`ts` without what the stream on `pid` holds between `start` and `end`
    seconds past its first time."""
    data, kept = bytearray(ts.read_bytes()), bytearray()
    first, dropping = None, False
    for i in range(0, len(data) - 187, 188):
        mine = (data[i + 1] & 0x1F) << 8 | data[i + 2] == pid
        if mine and (values := _pes_times(data, i)[1]):
            first = values[-1] if first is None else first
            dropping = start * 90000 <= values[-1] - first < end * 90000
        if not (mine and dropping):
            kept += data[i:i + 188]
    path = ts.with_name(f"dropped-{ts.name}")
    path.write_bytes(bytes(kept))
    return path


def _stepped(ts: Path, pid: int, after: float, seconds: float) -> Path:
    """`ts` with `seconds` added to the PES times (PTS, DTS) of the stream on
    `pid` from `after` seconds past its first on: that stream's clock alone."""
    data = bytearray(ts.read_bytes())
    add, first = round(seconds * 90000), None
    for i in range(0, len(data) - 187, 188):
        if (data[i + 1] & 0x1F) << 8 | data[i + 2] != pid:
            continue
        fields, values = _pes_times(data, i)
        if not values:
            continue
        first = values[-1] if first is None else first
        if values[-1] - first < after * 90000:
            continue
        for f, v in zip(fields, values, strict=True):
            v += add
            data[f:f + 5] = bytes([data[f] & 0xF0 | (v >> 30 & 7) << 1 | 1, v >> 22 & 0xFF,
                                   (v >> 15 & 0x7F) << 1 | 1, v >> 7 & 0xFF, (v & 0x7F) << 1 | 1])
    path = ts.with_name(f"stepped-{ts.name}")
    path.write_bytes(bytes(data))
    return path


@needs_ffmpeg
def test_a_sound_clock_set_back_leaves_the_picture_with_the_sound(tmp_path: Path) -> None:
    # ffmpeg corrects the step for the whole file, the picture's times move 3 s
    # on: the frames are counted instead. The clocks contradict each other all
    # the same, and no proof rests on them (sync.apart).
    whole = _film(tmp_path / "whole.ts", seconds=20)
    ok, client, inbox = _run(tmp_path, _stepped(whole, SOUND, 10, -3), ladder=LADDER)
    assert ok, client.steps
    times = _in_step(whole, inbox)
    assert len(times) == 480, len(times)
    assert _scan(inbox)[:2] == ("inverse-telecine", False)
    # The record names what was done: no grid.
    assert "fps=" not in _contract(inbox)["scan"]["filter"]


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mkv"])
def test_the_packets_of_source_and_output_are_listed_once(tmp_path: Path, ext: str,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    src = _film(tmp_path / "clip.ts")
    if ext == "mkv":
        src = _matroska(src)
    real, listed = ff._listed_lines, []

    def lines(path: Path, *args: str):
        listed.append(path.name)
        return real(path, *args)

    monkeypatch.setattr(ff, "_listed_lines", lines)
    ok, client, _inbox = _run(tmp_path, src, ladder=LADDER)
    assert ok, client.steps
    assert listed == [src.name, "prepared.mkv"]


def _lines(monkeypatch: pytest.MonkeyPatch, video: list[float], *sounds: list[float]) -> None:
    """ffprobe says these decoding times, of the video and of sound streams."""
    rows = [("packet", {"codec_type": kind, "stream_index": str(n), "pts_time": str(t),
                        "dts_time": str(t), "flags": "K__"})
            for n, (kind, times) in enumerate(
                [("video", video), *(("audio", sound) for sound in sounds)])
            for t in times]
    monkeypatch.setattr(ff, "_listed_lines", lambda *_a: iter(rows))


def _clock(*steps: tuple[float, float]) -> list[float]:
    """20 s of a packet every 0.04 s, each (from, seconds) moving what follows."""
    return [round(n * 0.04 + sum(by for at, by in steps if n * 0.04 >= at), 2)
            for n in range(500)]


@pytest.mark.parametrize(("video", "sound", "back"), [
    ((), ((10, -3),), 3.0), ((), ((10, -0.5),), 0.5), ((), ((4, -3), (10, -3)), 6.0),
    # Both clocks, or the picture's alone: the sound moves nothing along.
    (((10, -3),), ((10, -3),), 0.0), (((10, -3),), (), 0.0),
    # A small one ffmpeg keeps; one of more than 10 s it takes back itself.
    ((), ((10, -0.08),), 0.0), ((), ((10, -15),), 0.0), ((), ((10, 8),), 0.0)])
def test_how_far_the_sounds_clock_is_set_back(monkeypatch: pytest.MonkeyPatch,
                                              video: tuple, sound: tuple, back: float) -> None:
    _lines(monkeypatch, _clock(*video), _clock(*sound))
    listed = ff.source_packets(Path("x"), 0)
    assert listed is not None and listed.count == 500
    assert listed.sound_back == pytest.approx(back, abs=0.001)


@pytest.mark.parametrize("first", [0, 1], ids=["the first", "the second"])
def test_of_the_sound_streams_the_one_set_back_furthest_counts(
        monkeypatch: pytest.MonkeyPatch, first: int) -> None:
    sounds = [_clock((10, -3)), _clock()]
    _lines(monkeypatch, _clock(), sounds[first], sounds[1 - first])
    listed = ff.source_packets(Path("x"), 0)
    assert listed is not None and listed.sound_back == pytest.approx(3.0, abs=0.001)


def test_a_sound_of_many_packets_a_second_is_set_back(monkeypatch: pytest.MonkeyPatch) -> None:
    # By 0.105 s, of which only 0.09 s lies between the packets sync keeps.
    sound = [round(n / 1200 - (0.105 if n >= 12_013 else 0), 6) for n in range(24_000)]
    _lines(monkeypatch, _clock(), sound)
    listed = ff.source_packets(Path("x"), 0)
    assert listed is not None and listed.sound_back == pytest.approx(0.105, abs=0.001)


@pytest.mark.parametrize("gap", [0.0, 0.5, 10.0])
def test_a_picture_set_back_behind_a_gap_is_set_back_no_further(
        monkeypatch: pytest.MonkeyPatch, gap: float) -> None:
    times = [n * 0.04 + (gap if n >= 100 else 0) for n in range(500)]
    times[101:] = [t - 0.081 for t in times[101:]]
    sound = [n * 0.04 for n in range(100)]
    rows = [("video", 0, t) for t in times[:100]] + [("audio", 1, t) for t in sound]
    rows += [("video", 0, t) for t in times[100:]] + [("audio", 1, 4.0)]
    monkeypatch.setattr(ff, "_listed_lines", lambda *_a: iter([
        ("packet", {"codec_type": kind, "stream_index": str(n), "pts_time": str(round(t, 6)),
                    "dts_time": str(round(t, 6)), "duration_time": "0.04", "flags": "K__"})
        for kind, n, t in rows]))
    listed = ff.source_packets(Path("x"), 0)
    assert listed is not None
    assert [round(s.by, 3) for s in listed.sounds[0].steps] == [0.081]


def test_first_pictures_without_a_decoding_time_are_no_step(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # B pictures in Matroska: shown at 0.04, 0.2 and 0.12 s, and only the third
    # says when it is decoded, 0.04 s.
    said = [("0.04", "N/A"), ("0.2", "N/A"), ("0.12", "0.04"), ("0.08", "0.08")]
    monkeypatch.setattr(ff, "_listed_lines", lambda *_a: iter([
        ("packet", {"codec_type": kind, "stream_index": str(n), "pts_time": pts, "dts_time": dts,
                    "duration_time": "0.04", "flags": "K__"})
        for i, (shown, decoded) in enumerate(said)
        for n, kind, pts, dts in [(0, "video", shown, decoded),
                                  (1, "audio", str(i * 0.04), str(i * 0.04))]]))
    listed = ff.source_packets(Path("x"), 0)
    assert listed is not None and listed.laid == (0.04, 0.2, 0.12, 0.08)
    assert listed.sounds[0].steps == []


def _again(monkeypatch: pytest.MonkeyPatch, second: str,
           inbox: Path) -> list[list[str]]:
    """A telecined title whose sound's clock steps back, its ffmpeg runs made
    up: the first ends well, the next as `second` says, with half an output
    written. For each run, the files the inbox held when it started."""
    probe = {**_probe("mpeg2video", 720, 480, "30000/1001", field_order="tb"),
             "container": "mpegts"}
    monkeypatch.setattr(worker, "ffprobe", lambda _path: probe)
    monkeypatch.setattr(worker, "examine_fields", lambda *_a, **_k: TELECINE)
    monkeypatch.setattr(worker, "read_source_file",
                        lambda _path: SimpleNamespace(named_if_unchanged=lambda: {}))
    monkeypatch.setattr(worker, "source_packets",
                        lambda *_a, **_k: ff.SourcePackets(1, sound_back=3.0))
    monkeypatch.setattr(worker, "check_of", lambda *_a: lambda _outputs, _stderr: None)
    monkeypatch.setattr(worker, "read_verification",
                        lambda *_a: ff.FieldsVerification(ok=True, frames=1439))
    held: list[list[str]] = []

    def watched(args: list[str], outputs: list) -> tuple:
        held.append(sorted(p.name for p in inbox.rglob("*") if p.is_file()))
        assert len(held) <= 2, "a third run"
        for out in outputs:
            out.partial.write_bytes(b"half")
        code, said = 0, ""
        if len(held) == 2 and second == "stopped":
            raise KeyboardInterrupt  # nothing of the run's own code goes on
        if len(held) == 2 and second == "disk full":
            code, said = 228, f"{outputs[0].partial}: No space left on device"
        return subprocess.CompletedProcess(args, code, "", said), False

    monkeypatch.setattr(ff, "_watched", watched)
    return held


@pytest.mark.parametrize("second", ["ends well", "disk full"])
def test_a_title_is_encoded_again_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       second: str) -> None:
    (src := tmp_path / "clip.ts").write_bytes(b"\0" * 4096)
    held = _again(monkeypatch, second, tmp_path / "packages" / "_inbox")
    ok, client, inbox = _run(tmp_path, src)
    status, said = client.steps[-1]
    assert held == [[], []], "the first run's files are gone before the second"
    if second == "ends well":
        assert ok and status == "done", client.steps
        assert (inbox / "prepared.mkv").exists() and not list(inbox.rglob("*.partial"))
    else:
        assert not ok and status == "failed" and "228" in str(said), client.steps
        assert not inbox.exists()


def test_a_stop_in_the_second_encode_leaves_nothing_the_next_run_keeps(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A stop raises nothing in the encode's thread: the pod ends with the run
    # under way. What it wrote is no handoff, and the title's next delivery
    # removes it before it runs anything.
    (src := tmp_path / "clip.ts").write_bytes(b"\0" * 4096)
    packages = tmp_path / "packages" / "_inbox"
    held = _again(monkeypatch, "stopped", packages)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, src)
    left = [p.name for p in packages.rglob("*") if p.is_file()]
    assert len(held) == 2 and left and all(n.endswith(".partial") for n in left), left
    # A rung the next delivery's ladder no longer has: no run of its own writes over it.
    next(packages.rglob("*.partial")).with_name("v9.mkv.partial").write_bytes(b"half")
    held = _again(monkeypatch, "disk full", packages)
    ok, client, inbox = _run(tmp_path, src)
    assert held == [[], []] and not ok and not inbox.exists(), (held, client.steps)


@pytest.mark.parametrize(("listed", "why"), [
    (None, "could not be listed"), (ff.SourcePackets(1, sound_back=0.5), "set back 0.50 s"),
    (ff.SourcePackets(1, sound_back=0.04), "")])
def test_frames_are_counted_where_the_times_are_not_the_pictures(listed, why: str) -> None:
    check = ff.sound_first(lambda: listed, lambda _outputs, _stderr: "asked")
    if not why:
        assert check([], "") == "asked"
        return
    with pytest.raises(ff.PictureTimesMoved, match=why):
        check([], "")


@needs_ffmpeg
@pytest.mark.parametrize(("gap", "kept"), [(9.7, 10), (9.99, 10), (10.2, 9)])
def test_only_a_jump_ffmpeg_closes_takes_a_frame(gap: float, kept: int) -> None:
    # A real gap of up to 10 s is left as it is, every picture of it too.
    plan = _decimated()
    plan = replace(plan, source=replace(plan.source, clock_jumps=True))
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=320x240:rate=30000/1001", "-vf",
         f"trim=end_frame=10,settb=AVTB,setpts=PTS+gte(N\\,5)*{gap}/TB,"
         f"{ff.lone_jump_chain(plan)}", "-fps_mode", "passthrough", "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True).stdout
    assert len([x for x in out.splitlines() if not x.startswith("#")]) == kept


# ----------------------------------------------------------- the grid, in figures


def _decimated(offset: float = 0.0):
    probe = _probe("mpeg2video", 720, 480, "30000/1001", field_order="tb",
                   start_time=f"{offset:.6f}")
    plan = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS, fields=TELECINE)
    assert plan.made_progressive == "inverse_telecine"
    return plan


def test_a_frame_takes_the_slot_of_its_time_only_away_from_the_one_after() -> None:
    plan = _decimated()
    times = [n * SOURCE for n in range(10)]
    assert ff.grid_slots(times, plan) == list(range(10))
    # Written to the millisecond, and half a slot out: nothing moves.
    near = [round(t, 3) for t in times]
    near[4] += 0.7 * SOURCE
    assert ff.grid_slots(near, plan) == list(range(10))
    # A frame lost, a gap, and a time that falls back.
    assert ff.grid_slots(times[:4] + times[5:], plan) == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    gap = times[:5] + [t + 2 for t in times[5:]]
    assert ff.grid_slots(gap, plan) == [0, 1, 2, 3, 4, 65, 66, 67, 68, 69]
    back = times[:5] + [t - 3 * SOURCE for t in times[5:]]
    assert ff.grid_slots(back, plan) == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]
    # The video's first time is slot 0; a first frame later than it is not.
    assert ff.grid_slots([t + 1 for t in times], _decimated(1.0)) == list(range(10))
    assert ff.grid_slots([t + 1 for t in times], plan) == list(range(30, 40))
    assert ff.grid_slots(times, _decimated(1.0)) == list(range(10))


@needs_ffmpeg
def test_ffmpeg_gives_each_frame_the_slot_grid_slots_does() -> None:
    # Half a slot and more out, early and late, stays; a gap of three slots.
    plan = _decimated()
    changed = "settb=AVTB,setpts='PTS+(eq(N,2)*-0.3+eq(N,4)*0.7+gte(N,6)*3" \
              "+eq(N,8)*-0.7)*1001/30000/TB'"

    def frames(chain: str) -> list[tuple[int, str]]:
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
             "testsrc2=size=320x240:rate=30000/1001", "-vf", "trim=end_frame=10," + chain,
             "-f", "framemd5", "-"], capture_output=True, text=True, check=True).stdout
        rows = [line.split(",") for line in out.splitlines() if not line.startswith("#")]
        return [(int(r[2]), r[5].strip()) for r in rows]

    number = {md5: n for n, (_pts, md5) in enumerate(frames("null"))}
    assert len(number) == 10
    made = frames(f"{changed},{ff.ON_THE_GRID.format(**ff._grid(plan))}")
    assert [slot for slot, _md5 in made] == list(range(13))
    assert [number[md5] for _slot, md5 in made] == [0, 1, 2, 3, 4, 5, 5, 5, 5, 6, 7, 8, 9]
    times = [(n + (-0.3 if n == 2 else 0) + (0.7 if n == 4 else 0) + (3 if n >= 6 else 0)
              + (-0.7 if n == 8 else 0)) * SOURCE for n in range(10)]
    assert ff.grid_slots(times, plan) == [0, 1, 2, 3, 4, 5, 9, 10, 11, 12]


def test_a_frame_off_the_grid_is_no_proof() -> None:
    plan = _decimated()
    times = [n * SOURCE for n in range(100)]
    assert ff.off_the_grid(times, plan) == ""
    assert ff.off_the_grid([round(t, 3) for t in times], plan) == ""
    # Frames held ahead of the first one read: _not_read's to judge.
    assert ff.off_the_grid([t + 1 for t in times], plan) == ""
    off = times[:50] + [t + 0.72 * SOURCE for t in times[50:]]
    assert ff.off_the_grid(off, plan) == "a gap or a jump in the picture's times at 1.69 s"
    assert ff.off_the_grid(times[:50] + times[51:], plan) != ""
    assert ff.off_the_grid([], plan) == "the frames read have no times"


def test_a_gaps_frames_are_counted_as_the_grid_leaves_them(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    # 100 frames read, 50 slots of a gap among them: 150 into decimate, 120
    # out of it. A source's average rate with a gap in it is a lower one.
    plan = _decimated()
    plan = replace(plan, source=replace(plan.source, fps=25.0))
    _print(tmp_path, "p" * 100, kinds=("raw",))
    _print(tmp_path, "p" * 120, kinds=("out",))
    times = [(n + (50 if n >= 50 else 0)) * SOURCE for n in range(100)]
    monkeypatch.setattr(ff, "frame_times", lambda _path: times)
    monkeypatch.setattr(ff, "_not_read", lambda *a: ("", False))
    monkeypatch.setattr(ff, "source_packets", lambda *a: None)
    monkeypatch.setattr(ff, "made_packets", lambda _path: ff.MadePackets(120))
    monkeypatch.setattr(ff, "verify_title",
                        lambda *a: ff.FieldsVerification(ok=True, frames=100))
    v = ff.read_verification(plan, tmp_path, Path("top.mkv"), Path("x.mkv"), 0)
    assert v.why == "not read whole: a gap or a jump in the picture's times at 3.34 s"


def test_a_gap_below_a_hole_refuses_the_proof(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _decimated()
    _print(tmp_path, "p" * 100)
    monkeypatch.setattr(ff, "_not_read", lambda *a: ("", False))
    monkeypatch.setattr(ff, "source_packets", lambda *a: None)
    seen: list[list[float]] = []
    monkeypatch.setattr(ff, "off_the_grid", lambda t, p: seen.append(t) or "it was off")
    v = ff.read_verification(plan, tmp_path, None, Path("x.mkv"), 0)
    assert (v.ok, v.undecoded) == (False, True) and len(seen[0]) == 100
