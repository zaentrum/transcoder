"""The read-through of a title: a part of the picture in fields under a moving
one, whether every picture was read, the counts the record leaves out, sources
of more than 8 bits, a full temporary folder and a second encode that fails
(no ffmpeg run; tests/test_fields_real.py runs made clips)."""
from __future__ import annotations

import errno
import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_fields import SRC, _fake_ffmpeg, _printed
from test_fields_guarantee import (
    WORDS,
    _packets,
    _plan,
    _print,
    _print_rolls,
    _probe,
    _telecine,
    _verified,
    _w,
)

from transcoder import ffmpeg as ff
from transcoder import worker
from transcoder.decision import (
    CPU_ENCODERS,
    NVENC_ENCODERS,
    FieldsVerification,
    FieldsWindow,
    Plan,
    judge_fields,
    parse_ladder,
    plan_renditions,
    verify_title,
)
from transcoder.ffmpeg import EncodeSettings, TranscodeError
from transcoder.katalog import ClaimedItem
from transcoder.renditions import scan_record

WHOLE = _w("p" * 200)
STILL = _w("u" * 200)
VIDEO = _w("t" * 200)
FILM = _w("t" * 200, None, "p" * 200)


def _strips(window: FieldsWindow, *strips: str) -> FieldsWindow:
    return replace(window, strips=tuple(tuple(WORDS[c] for c in s) for s in strips))


# ------------------------------------------- a ticker in fields over a film
@pytest.mark.parametrize("mark", ["tb", "progressive", ""])
def test_a_strip_in_fields_beside_whole_windows_is_found_and_left(mark: str) -> None:
    # A ticker in fields along the bottom of a moving film: the middle reads
    # whole, in every window; one strip of one of them says fields.
    ticker = _strips(WHOLE, "p" * 200, "t" * 180 + "p" * 20)
    f = judge_fields(mark, [_strips(WHOLE, "p" * 200, "p" * 200)] * 4 + [ticker], "25/1")
    plan = _plan(f, mark=mark)
    rec = scan_record(plan)
    assert (rec["found"], rec["done"]) == ("mixed", "fields-left")
    # Its film is not taken for fields, so nothing is deinterlaced.
    assert "bwdif" not in (ff.fields_chain(plan) or "")
    # Video that idet calls whole every now and then is in fields too.
    broken = _strips(WHOLE, "p" * 200, ("t" * 11 + "p") * 16 + "p" * 8)
    assert judge_fields(mark, [broken] * 5, "25/1").left_combed is True
    # A strip in which little moves combs a few frames in a row: no ticker.
    detail = _strips(WHOLE, ("p" * 39 + "t") * 5, "t" * 14 + "u" * 172 + "t" * 14)
    assert judge_fields(mark, [detail] * 5, "25/1").left_combed is False


@pytest.mark.parametrize("windows", [STILL, _w("tb" * 40 + "p" * 120)])
def test_a_strip_in_fields_where_the_rest_tells_nothing_is_mixed(windows: FieldsWindow) -> None:
    # Over a still nothing else can be judged, and beside the finest detail
    # nothing is sure: what the strip says is found all the same.
    f = judge_fields("tb", [_strips(windows, "t" * 200)] * 5, "25/1")
    assert f.found == "mixed"
    assert judge_fields("tb", [_strips(windows, "p" * 200)] * 5, "25/1").found == "unknown"


def test_a_strip_in_fields_beside_the_finest_detail_is_mixed() -> None:
    # Whole windows but one, which combs in both orders: nothing is sure of
    # that one, and the strip's fields are found all the same.
    detail = _w("tb" * 40 + "p" * 120)
    f = judge_fields("tb", [WHOLE] * 4 + [_strips(detail, "t" * 200)], "25/1")
    assert (f.found, f.detail_windows) == ("mixed", 1)
    assert judge_fields("tb", [WHOLE] * 4 + [detail], "25/1").found == "unknown"


# ------------------------------------------------ whole frames that comb by chance
ROLL = replace(VIDEO, own=WHOLE.single)     # titles that roll: whole by their own lines
PULLDOWN = ("neither", "neither", "top", "neither", "bottom") * 40


def _sided(side: str) -> FieldsWindow:
    """A window that combs, by its frames' own lines too, its sides read as
    `side` by theirs."""
    return replace(VIDEO, own=VIDEO.single, side_own=tuple(WORDS[c] for c in side))


@pytest.mark.parametrize("mark", ["progressive", ""])
def test_titles_that_roll_are_no_video(mark: str) -> None:
    # idet calls one order in frame after frame, and each frame's own lines
    # show it whole. Said, and left as it is.
    for windows in ([ROLL] * 5, [WHOLE] * 3 + [ROLL] * 2):
        f = judge_fields(mark, windows, "25/1")
        rec = scan_record(_plan(f, mark=mark))
        assert (rec["found"], rec["done"], f.video_windows) == ("mixed", "fields-left", 0)
        assert rec["filter"] in (None, "setfield=prog")
    # Thin letters: idet determines few of the frames, and those comb. (The
    # sides comb too in all that follows: they are not what tells.)
    thin = _w(("u" * 15 + "t" * 10) * 8)
    thin = replace(thin, own=thin.single, side_own=thin.single)
    f = judge_fields(mark, [thin] * 5, "25/1")
    assert (f.found, _plan(f, mark=mark).scan_done) == ("progressive", "fields-left")
    # Titles by half lines: every second frame combs, or a few in a row.
    half = replace(VIDEO, own=_w("tttp" * 50).single, side_own=VIDEO.single)
    assert judge_fields(mark, [half] * 5, "25/1").doubtful_windows == 5
    # As few in a film that stands still: its fields repeat as a 3:2 film's.
    pulldown = replace(thin, repeated=PULLDOWN)
    assert judge_fields(mark, [pulldown] * 5, "25/1").found == "mixed"
    # Its lines comb too, and its sides': video, made over.
    video = _sided("t" * 200)
    assert judge_fields(mark, [video] * 5, "25/1").found == "fields"


@pytest.mark.parametrize("mark", ["progressive", ""])
@pytest.mark.parametrize("sides", [
    "u" * 200,                          # nothing to be seen there
    "u" * 100 + "p" * 100,              # a picture that stands still
    "u" * 100 + "p" * 82 + "t" * 18,    # the longest of the titles' lines
    "b" * 200])                         # and combing the other way
def test_titles_whose_own_lines_comb_are_no_video_by_their_sides(mark: str, sides: str) -> None:
    f = judge_fields(mark, [_sided(sides)] * 5, "25/1")
    plan = _plan(f, mark=mark)
    rec = scan_record(plan)
    assert (rec["found"], rec["done"], f.doubtful_windows) == ("mixed", "fields-left", 5)
    # So are windows of a film beside them.
    f = judge_fields(mark, [WHOLE] * 3 + [_sided(sides)] * 2, "25/1")
    assert (f.left_combed, _plan(f, mark=mark).scan_done) == (True, "fields-left")
    # Sides that comb in half as many frames as the middle bear it out.
    assert judge_fields(mark, [_sided("t" * 100 + "u" * 100)] * 5, "25/1").doubtful_windows == 0


@pytest.mark.parametrize("mark", ["progressive", ""])
def test_titles_that_fill_the_width_are_no_video_where_their_frames_roll(mark: str) -> None:
    # They comb in the middle and at the sides; each frame is the one before it
    # moved.
    combed = _sided("t" * 200)
    rolls = replace(combed, rolled=(False,) + (True,) * 199)
    for windows in ([rolls] * 5, [WHOLE] * 3 + [rolls] * 2):
        f = judge_fields(mark, windows, "25/1")
        plan = _plan(f, mark=mark)
        assert (scan_record(plan)["found"], plan.scan_done, f.doubtful_windows) == (
            "mixed", "fields-left", windows.count(rolls))
    # Half of the frames that comb are enough, one less is not.
    half = replace(_w("p" * 100 + "t" * 100), rolled=(False,) * 150 + (True,) * 50)
    half = replace(half, own=half.single, side_own=half.single)
    assert judge_fields(mark, [half] * 5, "25/1").doubtful_windows == 5
    less = replace(half, rolled=(True,) * 100 + (False,) * 51 + (True,) * 49)
    assert judge_fields(mark, [less] * 5, "25/1").doubtful_windows == 0
    # A film's repeated fields do not outweigh it.
    f = judge_fields(mark, [replace(rolls, repeated=PULLDOWN)] * 5, "25/1")
    assert f.doubtful_windows == 5


@pytest.mark.parametrize("mark", ["tb", "progressive", ""])
def test_video_that_tilts_in_one_window_is_video(mark: str) -> None:
    # By a line a field: each frame is the one before it moved by two. The mark
    # or another window says what it is; alone it cannot be told from titles.
    tilts = replace(_sided("t" * 200), rolled=(True,) * 200)
    f = judge_fields(mark, [_sided("t" * 200)] * 4 + [tilts], "25/1")
    assert (f.found, f.video_windows) == ("fields", 5)
    f = judge_fields(mark, [tilts] * 5, "25/1")
    assert f.video_windows == (5 if mark == "tb" else 0)


@pytest.mark.parametrize("mark", ["progressive", ""])
def test_a_film_window_says_what_one_whose_sides_stand_still_is(mark: str) -> None:
    # A 3:2 film, in one window of which nothing moves at the sides: put back
    # whole, that window too.
    pulldown = replace(FILM, own=FILM.single, repeated=PULLDOWN, side_own=FILM.single)
    still = replace(FILM, own=FILM.single, side_own=WHOLE.single)
    f = judge_fields(mark, [pulldown] * 4 + [still], "30000/1001")
    assert (f.found, f.film_windows, f.doubtful_windows) == ("film", 5, 0)
    # By itself such a window proves nothing.
    assert judge_fields(mark, [still] * 5, "30000/1001").doubtful_windows == 5


@pytest.mark.parametrize("mark", ["tb", "progressive", ""])
def test_video_whose_sides_stand_still_in_one_window_is_video(mark: str) -> None:
    # The other windows, or the mark, say what it is: someone sits and talks.
    f = judge_fields(mark, [_sided("t" * 200)] * 4 + [_sided("u" * 200)], "25/1")
    assert (f.found, f.video_windows, _plan(f, mark=mark).scan_done) == (
        "fields", 5, "deinterlaced-frame")
    # The mark alone says it too.
    f = judge_fields(mark, [_sided("u" * 200)] * 5, "25/1")
    assert f.video_windows == (5 if mark == "tb" else 0)


def test_titles_that_roll_in_a_source_marked_as_fields_are_not_deinterlaced_whole() -> None:
    f = judge_fields("tb", [ROLL] * 5, "25/1")
    assert (f.found, _plan(f).scan_done) == ("mixed", "field-matched")
    # Beside video they are whole frames in it: never deinterlaced as video.
    f = judge_fields("tb", [replace(VIDEO, own=VIDEO.single)] * 4 + [ROLL], "25/1")
    assert (f.found, _plan(f).scan_done) == ("mixed", "field-matched")


def test_the_examination_reads_the_strips(monkeypatch: pytest.MonkeyPatch) -> None:
    # ffmpeg's prints: the strip that starts at 80 % of the height combs in
    # the third window, nothing else in any.
    runs: list[list[str]] = []
    whole = _fake_ffmpeg("progressive", "progressive", runs)

    def run(args, **kw):
        done = whole(args, **kw)
        if len(runs) == 3:
            for target in _printed(args):
                if "strip80" in target:
                    text = Path(target).read_text()
                    own = target.endswith((ff.IDET_OWN_SUFFIX, ff.IDET_FLIPPED_SUFFIX))
                    Path(target).write_text(
                        text.replace("=progressive", "=undetermined" if own else "=tff"))
        return done

    monkeypatch.setattr(ff.subprocess, "run", run)
    f = ff.examine_fields(SRC, _probe("mpeg2video", 720, 576, field_order="tb"))
    assert (f.found, f.left_combed, f.whole_windows, f.frames) == ("progressive", True, 5, 1000)


def test_a_ticker_between_the_windows_is_found_in_its_strip(tmp_path: Path) -> None:
    # The read-through: the middle and the whole frame read whole, one strip
    # combs for a second.
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    _print(tmp_path, "p" * 1500)
    _print(tmp_path, "p" * 700 + "t" * 25 + "p" * 775, ["strip70"])
    v = ff.read_verification(plan, tmp_path, None)
    made = replace(plan, verification=v)
    assert (v.ok, v.why, v.complete, v.chunks_in_fields, v.seen) == (
        False, "woven frames in the title", True, 0, 25)
    # The package stands, woven as the source was; its record says so.
    assert (made.remade_done, scan_record(made)["found"]) == (None, "mixed")
    # A few frames in a row, where little but an edge moves in it.
    _print(tmp_path, ("u" * 63 + "t" * 12) * 20, ["strip70"])
    assert ff.read_verification(plan, tmp_path, None).ok
    # A strip not read to the end is no proof of anything.
    _print(tmp_path, "p" * 1400, ["strip70"])
    v = ff.read_verification(plan, tmp_path, None)
    assert (v.ok, v.complete, v.why) == (False, False, "1400 frames read of 1500 (strip70)")


# ----------------------------------------------- whether every picture was read
SECOND = 25


def _read_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: list[float], read: int,
                codec: str = "mpeg2video", duration: str = "") -> FieldsVerification:
    """The verdict of a copy of which `read` whole frames were read, its
    video's packets shown at `times`."""
    probe = _probe(codec, 720, 576, field_order="tb")
    probe["duration_ms"] = 60_000
    if duration:
        probe["video"]["tags"] = {"DURATION": duration}
    plan = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS,
                           fields=judge_fields("tb", [WHOLE] * 5))
    _packets(monkeypatch, times)
    _print(tmp_path, "p" * read)
    return ff.read_verification(plan, tmp_path, None, Path("x.mkv"), 0)


def test_a_hole_or_a_cut_end_is_no_whole_read(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [n / SECOND for n in range(60 * SECOND)]
    assert _read_whole(tmp_path, monkeypatch, frames, 1500).ok
    # Ten seconds of packets gone from the middle: every packet that is there
    # was read.
    hole = frames[:700] + frames[950:]
    v = _read_whole(tmp_path, monkeypatch, hole, 1250)
    assert (v.ok, v.undecoded, v.why) == (
        False, True, "not read whole: no picture for 10.04 s at 27.96 s")
    # One picture is a hole too.
    v = _read_whole(tmp_path, monkeypatch, frames[:700] + frames[701:], 1499)
    assert not v.ok and "no picture for 0.08 s at 27.96 s" in v.why
    # Cut at 95 % of a minute: the picture ends before its length says.
    v = _read_whole(tmp_path, monkeypatch, frames[:1425], 1425)
    assert (v.ok, v.why) == (False, "not read whole: the picture ends at 57.00 of 60.00 s")
    # Its own length counts where the video says one: audio may run on.
    assert _read_whole(tmp_path, monkeypatch, frames[:1425], 1425,
                       duration="00:00:57.000000000").ok


def test_a_field_of_h264_may_be_a_packet_of_its_own(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    # Two packets a frame, half a frame apart, as ffmpeg's muxers write them.
    fields = [n / 50 for n in range(120 * SECOND)]
    assert _read_whole(tmp_path, monkeypatch, fields, 1500, "h264").ok
    # 1499 frames of them are not all.
    assert not _read_whole(tmp_path, monkeypatch, fields, 1499, "h264").ok
    # In another codec half of the packets are half of the pictures.
    v = _read_whole(tmp_path, monkeypatch, fields, 1500)
    assert (v.ok, v.complete, v.why) == (False, False, "1500 of 3000 packets read through")


def test_a_recording_begun_inside_a_group_of_pictures_is_judged(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 35 packets ahead of the first keyframe, of which no picture is made.
    times = [n / SECOND for n in range(60 * SECOND)]
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    _packets(monkeypatch, times, key=35)

    def read(single: str) -> FieldsVerification:
        _print(tmp_path, single)
        return ff.read_verification(plan, tmp_path, None, Path("x.mkv"), 0)

    v = read("p" * 1465)
    assert (v.ok, v.undecoded, v.why) == (
        False, True, "not read whole: 35 packets before its first keyframe")
    v = read("p" * 700 + "t" * 200 + "p" * 565)
    assert (v.why, v.remake, v.undecoded, v.chunks_in_fields) == (
        "fields in the title", True, True, 2)
    assert scan_record(replace(plan, verification=v))["verified"]["complete"] is False
    # A decoder that makes pictures of some of them.
    assert read("p" * 1480).why == "not read whole: 35 packets before its first keyframe"
    # Too few all the same, or too many: not judged.
    assert read("p" * 1440).complete is False
    assert read("p" * 1501).complete is False


def test_an_outputs_packets_are_listed_stream_by_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [("video", 0, "0.08"), ("audio", 2, "0.01"), ("video", 0, "0.04"), ("audio", 1, "0.02"),
            ("subtitle", 3, "0.0"), ("audio", 1, "0.04"), ("video", 0, "N/A")]
    monkeypatch.setattr(ff, "_listed_lines", lambda *_a: iter(
        [("packet", {"codec_type": what, "stream_index": str(n), "pts_time": at})
         for what, n, at in rows]))
    made = ff.made_packets(Path("x.mkv"))
    assert made is not None and (made.count, made.shown) == (3, (0.04, 0.08))
    assert [list(s) for s in made.sounds] == [pytest.approx([0.02, 0.04]), pytest.approx([0.01])]


def test_a_listing_that_is_killed_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ffprobe").write_text("#!/bin/sh\necho 'packet|codec_type=video'\nexec sleep 60\n")
    (tmp_path / "ffprobe").chmod(0o755)
    (tmp_path / "x.mkv").write_bytes(b"\0")
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setattr(ff, "PACKETS_TIMEOUT", 0.5)
    assert ff.made_packets(tmp_path / "x.mkv") is None


@pytest.mark.parametrize("then", ["exec sleep 60", "exit 0"], ids=["killed", "ended"])
@pytest.mark.parametrize("cut", ["packet|codec_ty", "packet|codec_type=audio", "pack", "packet|"
                                 "codec_type=video|stream_index=0|pts_time=0.0"])
def test_a_listing_cut_off_in_a_line_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             cut: str, then: str) -> None:
    line = "packet|codec_type=video|stream_index=0|pts_time=0.00|dts_time=0.00|flags=K__"
    (tmp_path / "ffprobe").write_text(f"#!/bin/sh\necho '{line}'\nprintf '{cut}'\n{then}\n")
    (tmp_path / "ffprobe").chmod(0o755)
    (tmp_path / "x.ts").write_bytes(b"\0")
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setattr(ff, "PACKETS_TIMEOUT", 0.5)
    assert ff.source_packets(tmp_path / "x.ts", 0) is None
    assert ff.made_packets(tmp_path / "x.ts") is None


@pytest.mark.parametrize("damaged", [
    "packet|codec_type=audio|pts_time=0.04", "packet|codec_type=audio|stream_index=N/A",
    "packet|codec_type=audio|stream_index=", "packet|stream_index=1|pts_time=0.04", "packet",
    "packet|codec_type=audio|stream_in"])
def test_a_listing_with_a_damaged_line_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               damaged: str) -> None:
    line = "packet|codec_type=video|stream_index=0|pts_time=0.00|dts_time=0.00|flags=K__"
    (tmp_path / "ffprobe").write_text(
        f"#!/bin/sh\necho '{line}'\necho '{damaged}'\necho '{line}'\n")
    (tmp_path / "ffprobe").chmod(0o755)
    (tmp_path / "x.ts").write_bytes(b"\0")
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    assert ff.source_packets(tmp_path / "x.ts", 0) is None
    assert ff.made_packets(tmp_path / "x.ts") is None


@pytest.mark.parametrize("said", [
    "[matroska,webm @ 0x1] File ended prematurely at pos. 100 (0x64)",
    "[mov,mp4 @ 0x1] stream 0, offset 0x30: partial file",
    "[matroska,webm @ 0x1] 0x00 at pos. 5 (0x5) invalid as first byte of an EBML number",
    "[in#0/mpegts @ 0x1] Error during demuxing: Input/output error",
    "[mpegts @ 0x1] Packet corrupt (stream = 0, dts = 1).",
])
def test_a_file_that_ends_early_or_holds_other_bytes_is_an_error(said: str) -> None:
    assert ff.decode_error(f"{said}\n") != ""


# -------------------------------------------------- counts that were not made
COUNTS = {"frames", "chunksInFields", "otherOrder", "offCadence", "repeats", "matchedUnsure",
          "combedOut", "combedOutRun", "droppedDistinct", "uncertainCycles", "seen", "blindRun"}


def test_a_count_that_was_not_made_is_left_out(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(judge_fields("tb", [WHOLE] * 5))

    def said(v: FieldsVerification) -> dict:
        return scan_record(replace(plan, verification=v))["verified"]

    # Nothing read at all.
    v = said(ff.read_verification(plan, tmp_path, None))
    assert COUNTS & v.keys() == set() and v["complete"] is False
    # Read short: how many frames, and nothing of them.
    frames = [n / SECOND for n in range(60 * SECOND)]
    v = said(_read_whole(tmp_path, monkeypatch, frames, 900))
    assert (COUNTS & v.keys(), v["frames"], v["complete"]) == ({"frames"}, 900, False)
    # Read whole: every count of it, a 0 a count.
    v = said(_read_whole(tmp_path, monkeypatch, frames, 1500))
    assert COUNTS & v.keys() == COUNTS
    assert v["offCadence"] == 300     # every block of whole moving frames
    assert {v[k] for k in COUNTS - {"frames", "offCadence"}} == {0}
    # A title to be made again: what is seen of it is counted all the same.
    title = ["progressive"] * 1000 + ["tff"] * 60 + ["progressive"] * 440
    v = said(verify_title(plan, title, [], None, title, full=title))
    assert (v["why"], v["seen"]) == ("fields in the title", 320)


def _mixed(plan: Plan, *readings: str, side: str | None = None,
           repeated: tuple[str, ...] = ()) -> Plan:
    """The plan with the verdict of a title read as `readings`: its frames,
    those by their own lines alone, and a strip; its sides as its frames, or
    as `side`."""
    raw, own, strip = ([WORDS[c] for c in r] for r in readings)
    return replace(plan, verification=verify_title(
        plan, raw, list(repeated) or ["neither"] * len(raw), None, raw, full=raw, strips=[strip],
        own=own, side_own=raw if side is None else [WORDS[c] for c in side]))


def test_a_part_in_fields_is_made_again_whatever_the_sample_saw_in_a_strip() -> None:
    # A ticker in the sample, its film left as it is; a part of the title in
    # fields between the windows.
    ticker = _strips(WHOLE, "p" * 200, "t" * 200)
    plan = _plan(judge_fields("tb", [WHOLE] * 4 + [ticker]))
    assert (plan.sample_done, plan.needs_verification) == ("fields-left", True)
    title = "p" * 700 + "t" * 200 + "p" * 600
    v = _mixed(plan, title, title, "t" * 1500)
    assert (v.remade_done, v.verification.why) == ("deinterlaced-frame", "fields in the title")
    remade = worker._remade(v, _probe("mpeg2video", 720, 576, field_order="tb"), _item(SRC),
                            EncodeSettings(encoders=CPU_ENCODERS))
    rec = scan_record(remade)
    # Only the frames idet marks: fieldmatch marks every frame under a ticker.
    assert (rec["found"], rec["done"], rec["filter"], rec["verified"]["sampleDone"],
            rec["verified"]["sampleFound"]) == (
        "mixed", "deinterlaced-frame", MARKED, "fields-left", "mixed")
    # The ticker alone: left, said, and never borne out.
    for strip in ("t" * 1500, "p" * 1500):
        v = _mixed(plan, "p" * 1500, "p" * 1500, strip)
        assert (v.remade_done, v.scan_done, v.found_word, v.verification.ok) == (
            None, "fields-left", "mixed", False)


def test_what_is_doubtful_in_the_title_is_said_and_not_made_again() -> None:
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    whole = "p" * 1500
    for title, own in (
            ("p" * 1200 + "t" * 300, whole),                    # titles that roll at the end
            ("p" * 1200 + "u" * 80 + "t" * 19 + "u" * 201, None),   # and idet hardly sees them
            ("p" * 700 + "tb" * 40 + "p" * 720, None),          # the finest detail
            ("p" * 700 + "t" * 8 + "p" * 792, None)):           # a few frames in a row
        v = _mixed(plan, title, own or title, whole)
        assert (v.remade_done, v.scan_done, v.found_word, v.verification.ok) == (
            None, "progressive", "mixed", False), title
    # The order a remake takes is that of the part in fields, not of the titles.
    v = _mixed(plan, "p" * 500 + "b" * 200 + "p" * 500 + "t" * 300,
               "p" * 500 + "b" * 200 + "p" * 800, whole)
    remade = worker._remade(v, _probe("mpeg2video", 720, 576, field_order="tb"), _item(SRC),
                            EncodeSettings(encoders=CPU_ENCODERS))
    assert (remade.scan_done, remade.fields.order) == ("deinterlaced-frame", "bff")


def test_a_chunk_is_made_again_only_where_its_sides_comb() -> None:
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    whole, rolls = "p" * 1500, "p" * 1200 + "t" * 300
    # Titles at the end whose frames' own lines comb: their sides do not.
    for side in ("p" * 1200 + "u" * 300, "p" * 1200 + ("t" * 18 + "p" * 182) + "p" * 100, whole):
        v = _mixed(plan, rolls, rolls, whole, side=side)
        assert (v.remade_done, v.found_word, v.verification.why, v.verification.chunks_in_fields
                ) == (None, "mixed", "woven frames in the title", 2), side
    # One chunk of the two is enough.
    v = _mixed(plan, rolls, rolls, whole, side="p" * 1200 + "t" * 200 + "u" * 100)
    assert (v.remade_done, v.verification.why) == ("deinterlaced-frame", "fields in the title")


def test_the_sides_are_read_by_their_own_lines(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    # idet calls one order at the sides in frame after frame, by chance: the
    # frames' own lines there show them whole.
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    title = "p" * 1200 + "t" * 300
    _print(tmp_path, title)
    assert ff.read_verification(plan, tmp_path, None).remake is True
    for suffix in (ff.IDET_OWN_SUFFIX, ff.IDET_FLIPPED_SUFFIX):
        (tmp_path / (ff.VERIFY_FILES["side"] + suffix)).write_text(
            (tmp_path / (ff.VERIFY_FILES["side"] + suffix)).read_text().replace(
                "=tff", "=progressive"))
    v = ff.read_verification(plan, tmp_path, None)
    assert (v.remake, v.why, v.chunks_in_fields) == (False, "woven frames in the title", 2)
    # Sides not read to the end are no proof of anything.
    _print(tmp_path, title[:1400], ["side"])
    v = ff.read_verification(plan, tmp_path, None)
    assert (v.ok, v.complete, v.why) == (False, False, "1400 frames read of 1500 (side)")

    # The sample reads them the same way.
    combed = _fake_ffmpeg("tff", "tff", [])

    def run(args, **kw):
        done = combed(args, **kw)
        for target in _printed(args):
            if "/side.txt." in target:
                Path(target).write_text(
                    Path(target).read_text().replace("=undetermined", "=progressive"))
        return done

    probe = _probe("mpeg2video", 720, 576, field_order="")
    monkeypatch.setattr(ff.subprocess, "run", combed)
    assert ff.examine_fields(SRC, probe).video_windows == 5
    monkeypatch.setattr(ff.subprocess, "run", run)
    f = ff.examine_fields(SRC, probe)
    assert (f.video_windows, f.doubtful_windows) == (0, 5)


@pytest.mark.parametrize("way", ["u", "d"])
def test_a_chunk_whose_frames_roll_is_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           way: str) -> None:
    # Titles at the end that fill the width: idet says video of them, in the
    # middle and at the sides. Each is the one before it moved, up or down.
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    title = "p" * 1200 + "t" * 300
    _print(tmp_path, title)
    v = ff.read_verification(plan, tmp_path, None)
    assert (v.remake, v.why) == (True, "fields in the title")
    _print_rolls(tmp_path, "-" * 1200 + way * 300)
    v = ff.read_verification(plan, tmp_path, None)
    assert (v.ok, v.remake, v.why, v.found, v.chunks_in_fields) == (
        False, False, "woven frames in the title", "mixed", 2)
    # Only of the first of the two chunks they fill: the other is in fields.
    _print_rolls(tmp_path, "-" * 1200 + way * 200 + "-" * 100)
    assert ff.read_verification(plan, tmp_path, None).remake is True
    # Not read to the end it is no proof of anything.
    _print_rolls(tmp_path, "-" * 1200 + way * 200)
    v = ff.read_verification(plan, tmp_path, None)
    assert (v.ok, v.complete, v.why) == (False, False, "1400 frames read of 1500 (roll)")
    (tmp_path / ff.VERIFY_FILES["down"]).unlink()
    assert ff.read_verification(plan, tmp_path, None).why == "1 frames read of 1500 (roll)"

    # The sample reads them the same way, and no more frames than it asked for.
    combed = _fake_ffmpeg("tff", "tff", [])

    def run(args, **kw):
        done = combed(args, **kw)
        if "-filter_complex" in args:
            folder = Path(next(t for t in _printed(args) if t.endswith("/still.txt"))).parent
            _print_rolls(folder, way * 202)
        return done

    monkeypatch.setattr(ff.subprocess, "run", run)
    f = ff.examine_fields(SRC, _probe("mpeg2video", 720, 576, field_order=""))
    assert (f.video_windows, f.doubtful_windows, f.frames) == (0, 5, 1000)


def test_what_is_left_of_a_moved_frame_is_a_sixteenth_of_what_moves(tmp_path: Path) -> None:
    def said(still: str, up: str, down: str) -> list[bool]:
        for kind, value in zip(ff.ROLL_CUTS, (still, up, down), strict=True):
            (tmp_path / ff.VERIFY_FILES[kind]).write_text(
                f"frame:1 pts:1 pts_time:0.04\n{ff.ROLL_KEY}={value}\n")
        return ff._rolled(tmp_path)

    assert said("160.000000", "9.990000", "400.000000") == [False, True]
    assert said("160.000000", "10.000000", "400.000000") == [False, False]
    # A picture that stands still did not move.
    assert said("0.000000", "0.000000", "0.000000") == [False, False]
    # A print cut short inside a number, or a word: that frame was not read.
    assert said("160.000000", "", "1.0") == said("160.0", "inf", "1.0") == [False]


def test_a_frame_shown_again_says_nothing_of_a_roll(tmp_path: Path) -> None:
    # 25p in 50p: each moved frame comes twice. The second is next to nothing
    # apart from the first, coded or not, beside what its neighbours are.
    moved, again, exact = ("160.0", "4.0", "400.0"), ("0.9", "0.9", "1.0"), ("0.0", "0.0", "0.0")
    frames = [moved, again, moved, exact, moved, again]
    for kind, values in zip(ff.ROLL_CUTS, zip(*frames, strict=True), strict=True):
        (tmp_path / ff.VERIFY_FILES[kind]).write_text("".join(
            f"frame:{n} pts:{n} pts_time:{n}\n{ff.ROLL_KEY}={value}\n"
            for n, value in enumerate(values, 1)))
    assert ff._rolled(tmp_path) == [False, True, None, True, None, True, None]


@pytest.mark.parametrize("mark", ["progressive", ""])
def test_repeated_frames_are_left_out_of_the_frames_that_rolled(mark: str) -> None:
    # Every second frame is the one before shown again: of the rest, each is
    # the one before it moved. With them counted it was half less one.
    shown_twice = replace(_sided("t" * 200), rolled=(False,) + (None, True) * 99 + (None,))
    f = judge_fields(mark, [shown_twice] * 5, "50/1")
    assert f.doubtful_windows == 5
    assert (_plan(f, mark=mark).scan_done) == "fields-left"
    # Of the frames that are not repeats, less than half moved: no roll.
    still = replace(_sided("t" * 200), rolled=(True, None) * 49 + (False, None) * 51)
    assert judge_fields(mark, [still] * 5, "50/1").doubtful_windows == 0


def test_the_order_of_a_part_in_fields_is_not_that_of_the_titles_that_roll() -> None:
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    title = "p" * 500 + "b" * 200 + "p" * 100 + "t" * 700
    raw = [WORDS[c] for c in title]
    for rolled, order in (([False] * 800 + [True] * 700, "bff"), ([], "")):
        v = verify_title(plan, raw, ["neither"] * 1500, None, raw, full=raw, own=raw,
                         side_own=raw, rolled=rolled)
        assert (v.why, v.order) == ("fields in the title", order)


def test_a_chunk_that_repeats_fields_as_a_film_does_is_made_again() -> None:
    # A film in 3:2 pulldown between the windows: few of its frames comb by
    # their own lines, never five in a row, and its sides stand still.
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    title, still = "p" * 600 + "ptttt" * 40 + "p" * 700, "p" * 1500
    own = "p" * 600 + "ptptt" * 40 + "p" * 700
    neither = ("neither",)
    repeated = neither * 600 + PULLDOWN + neither * 700
    v = _mixed(plan, title, own, still, side=still, repeated=repeated)
    assert (v.remade_done, v.verification.why) == ("deinterlaced-frame", "fields in the title")
    assert _mixed(plan, title, own, still, side=still).remade_done is None


def test_single_woven_frames_all_over_a_title_are_said() -> None:
    # A film cut between two fields: one woven frame at each cut, no two of
    # them in a row. More of them than the output of any other chain may hold.
    plan = _plan(judge_fields("tb", [WHOLE] * 5))
    whole = "p" * 1500
    for every, order, found, ok in ((25, "t", "mixed", False), (100, "t", "mixed", False),
                                    (300, "t", "mixed", False), (500, "t", "progressive", True)):
        title = ("p" * (every - 1) + order) * (1500 // every) + "p" * (1500 % every)
        v = _mixed(plan, title, title, whole)
        assert (v.found_word, v.verification.ok, v.remade_done, v.verification.seen) == (
            found, ok, None, 0), every
        assert v.verification.combed_out == 1500 // every
    # In both orders in turn.
    title = ("p" * 24 + "t" + "p" * 24 + "b") * 30
    assert _mixed(plan, title, title, whole).found_word == "mixed"
    # Of a long title a share: 16 of 10,000 are what idet misreads.
    for count, ok in ((16, True), (24, False)):
        title = ("p" * 399 + "t") * count + "p" * (10_000 - 400 * count)
        assert _mixed(plan, title, title, "p" * 10_000).verification.ok is ok


def test_the_read_through_can_be_switched_off() -> None:
    probe = _probe("mpeg2video", 720, 576, field_order="tb")
    for windows, rate, done, found in (
            ([WHOLE] * 5, "25/1", "progressive", "unexamined"),
            ([VIDEO] * 5, "25/1", "deinterlaced-frame", "fields"),
            # No word that rests on it: nothing decimated, no film's word.
            ([_telecine()] * 5, "30000/1001", "field-matched", "telecine"),
            ([FILM] * 5, "25/1", "field-matched", "film")):
        plan = plan_renditions({**probe, "video": {**probe["video"], "avg_frame_rate": rate}},
                               parse_ladder(""), CPU_ENCODERS, read_through=False,
                               fields=judge_fields("tb", windows, rate))
        rec = scan_record(plan)
        assert (plan.needs_verification, rec["done"], rec["found"], rec["verified"]) == (
            False, done, found, None)
        assert "decimate" not in (rec["filter"] or "")


def test_seen_and_blind_are_counted_for_whole_frames_alone() -> None:
    video = _plan(judge_fields("tb", [VIDEO] * 5), deinterlace="field")
    v = scan_record(_verified(video, "t" * 1500, out="p" * 3000))["verified"]
    assert v["ok"] and COUNTS - v.keys() == {"seen", "blindRun"}
    film = _plan(judge_fields("tb", [_telecine()] * 5, "30000/1001"), "30000/1001")
    v = scan_record(_verified(film, "ptttt" * 300, "nntnb" * 300, "p" * 1500,
                              "p" * 1200))["verified"]
    # decimate's drops were not read: no count of them.
    assert (v["ok"], v["why"]) == (False, "decimate's drops were not read")
    assert COUNTS - v.keys() == {"seen", "blindRun", "droppedDistinct", "uncertainCycles"}


# ------------------------------------------------- more than 8 bits a sample
TEN = {"pix_fmt": "yuv420p10le", "profile": "Main 10"}
EVERY = "bwdif=mode=send_frame:parity=tff:deint=all"
MARKED = "copy,idet=intl_thres=1.25,bwdif=mode=send_frame:parity=tff:deint=interlaced"


@pytest.mark.parametrize(("windows", "rate", "found", "chain"), [
    ([FILM] * 5, "25/1", "film", EVERY),
    ([_telecine()] * 5, "30000/1001", "telecine", EVERY),
    # Whole frames among them, or perhaps: only what idet marks is touched.
    ([VIDEO] * 3 + [WHOLE] * 2, "25/1", "mixed", MARKED),
    ([STILL] * 5, "25/1", "unknown", MARKED),
    ([ROLL] * 5, "25/1", "mixed", MARKED),
    ([VIDEO] * 4 + [_w("tb" * 100)], "25/1", "mixed", MARKED),
])
@pytest.mark.parametrize("deinterlace", ["frame", "field"])
def test_more_than_8_bits_never_go_through_fieldmatch(
        windows: list[FieldsWindow], rate: str, found: str, chain: str,
        deinterlace: str) -> None:
    # fieldmatch reads 8 bits: ffmpeg cuts deeper pictures down ahead of it,
    # without a word. They are deinterlaced at the frame rate, and the record
    # says which way was taken.
    f = judge_fields("tb", windows, rate)
    plan = plan_renditions(_probe("hevc", 1920, 1080, rate, field_order="tb", **TEN),
                           parse_ladder(""), NVENC_ENCODERS, fields=f, deinterlace=deinterlace)
    rec = scan_record(plan)
    assert (rec["found"], rec["done"], rec["frameRate"], rec["filter"]) == (
        found, "deinterlaced-frame", rate, chain)
    assert not plan.needs_verification
    eight = plan_renditions(_probe("hevc", 1920, 1080, rate, field_order="tb"),
                            parse_ladder(""), NVENC_ENCODERS, fields=f, deinterlace=deinterlace)
    assert ff.fields_chain(eight).startswith("fieldmatch=")


def test_whole_10_bit_frames_with_fields_between_the_windows_are_never_softened() -> None:
    # What the read-through finds is made again without fieldmatch too, and
    # only the frames idet marks as combed are deinterlaced.
    probe = _probe("hevc", 1920, 1080, field_order="tb", **TEN)
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS,
                           fields=judge_fields("tb", [WHOLE] * 5))
    title = "p" * 1400 + "t" * 76 + "p" * 600
    refused = _verified(plan, title, out=title.replace("t", "p"))
    assert refused.remade_done == "deinterlaced-frame"
    remade = worker._remade(refused, probe, _item(SRC), EncodeSettings(encoders=NVENC_ENCODERS))
    rec = scan_record(remade)
    assert (rec["found"], rec["done"], rec["filter"]) == (
        "mixed", "deinterlaced-frame", MARKED)
    assert (rec["verified"]["ok"], rec["verified"]["sampleDone"]) == (False, "progressive")
    # Video throughout with a film in it is deinterlaced already: no better
    # chain is left, and the record says what was found.
    video = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS,
                            fields=judge_fields("tb", [VIDEO] * 5))
    v = _verified(video, "t" * 1000 + "p" * 100 + "t" * 400, out="p" * 1500)
    assert (v.remade_done, scan_record(v)["found"], v.verification.ok) == (None, "mixed", False)


# ------------------------------------- pictures no format in fields exists for
UHD = {"width": 3840, "height": 2160}
DOVI = {"side_data_list": [{"side_data_type": "DOVI configuration record", "dv_profile": 8,
                            "dv_bl_signal_compatibility_id": 1}]}


@pytest.mark.parametrize("video", [UHD, DOVI], ids=["uhd", "dolby vision"])
@pytest.mark.parametrize(("window", "found", "done", "mode"), [
    # Its pictures are whole: copied, the copy read through, as at 1080 lines.
    (WHOLE, "progressive", "progressive", "copy"),
    # They tell nothing: the mark proves nothing here, nothing is done.
    (STILL, "unknown", "unexamined", "copy"),
    (FieldsWindow(failed=True), "unknown", "unexamined", "copy"),
    # They do show fields: made over as any other.
    (VIDEO, "fields", "deinterlaced-frame", "encode"),
])
def test_a_mark_of_fields_no_format_has_is_judged_by_the_pictures(
        monkeypatch: pytest.MonkeyPatch, video: dict, window: FieldsWindow, found: str,
        done: str, mode: str) -> None:
    probe = _probe("hevc", 1920, 1080, field_order="tt")
    probe["video"].update(TEN, **video)
    monkeypatch.setattr(ff, "hevc_field_pictures", lambda *_a: False)
    monkeypatch.setattr(ff, "_idet_window", lambda *_a: (window, None))
    f = ff.examine_fields(SRC, probe)
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=f)
    assert (f.found, plan.scan_done, plan.rungs[0].mode) == (found, done, mode)
    assert plan.needs_verification is (done in ("progressive", "deinterlaced-frame"))


# --------------------------------------- no room, and an encode that fails
def _item(source: Path) -> ClaimedItem:
    return ClaimedItem(id="0f1e2d3c-0000-4000-8000-0000000000f4", type="movie", title="t",
                       year=None, duration_ms=None, path=str(source))


class Steps:
    def __init__(self) -> None:
        self.written: list[str] = []

    def upsert_step(self, _id: str, status: str, **_kw: object) -> None:
        self.written.append(status)


class Run:
    """One run of the worker over a source of whole frames marked as fields,
    its encodes made up; `verdicts`: what each read-through says."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str,
                 verdicts: list[FieldsVerification], fails: tuple[int, ...] = (),
                 ladder: str = "", read_through: bool = True, older: tuple[str, ...] = ()) -> None:
        self.source = tmp_path / "clip.mkv"
        self.source.write_bytes(b"source")
        self.inbox, self.steps = tmp_path / "inbox", Steps()
        for name in older:
            self.inbox.mkdir(exist_ok=True)
            (self.inbox / name).write_text("an older run's")
        self.encodes: list[Path] = []
        self.besides: list[list[str]] = []
        verdicts = list(verdicts)

        def encode(args, outputs, **_kw):
            self.encodes.append(outputs[0].final)
            # What the inbox holds while each is made.
            self.beside = sorted(str(p.relative_to(self.inbox)) for p in self.inbox.rglob("*")
                                 if p.is_file())
            self.besides.append(self.beside)
            for out in outputs:
                out.final.parent.mkdir(parents=True, exist_ok=True)
                out.final.write_text(f"encode {len(self.encodes)}")
            if len(self.encodes) in fails:
                raise TranscodeError("ffmpeg stood still")
            return [ff.RungResult(rung=out.rung, path=out.final, size_bytes=8, width=720,
                                  height=576, decoder="cpu") for out in outputs], 0.1

        def verdict(*_a, **_k):
            return verdicts.pop(0)

        monkeypatch.setattr(worker, "ffprobe",
                            lambda _p: _probe(codec, 720, 576, field_order="tb"))
        monkeypatch.setattr(worker, "examine_fields",
                            lambda *_a, **_k: judge_fields("tb", [WHOLE] * 5))
        monkeypatch.setattr(worker, "run_encode", encode)
        monkeypatch.setattr(worker, "read_verification", verdict)
        monkeypatch.setattr(worker, "verify_copy", verdict)
        self.ok = worker._process_one(_item(self.source), self.steps, self.inbox,
                                      EncodeSettings(encoders=CPU_ENCODERS,
                                                     ladder=tuple(parse_ladder(ladder)),
                                                     read_through=read_through))

    @property
    def contract(self) -> dict:
        return json.loads((self.inbox / "renditions.json").read_text())

    @property
    def files(self) -> dict[str, str]:
        return {str(p.relative_to(self.inbox)): p.read_text()
                for p in self.inbox.rglob("*") if p.suffix == ".mkv"}


REFUSED = FieldsVerification(ok=False, why="fields in the title", frames=1500, seen=60,
                             found="mixed", sample_done="progressive",
                             sample_found="progressive")


def test_a_title_made_again_takes_the_first_ones_place(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run(tmp_path, monkeypatch, "mpeg2video", [REFUSED])
    assert run.ok and run.steps.written[-1] == "done"
    # While the second is made the first one is kept in a folder: the inbox
    # holds nothing a packager would take for a handoff.
    assert run.beside == ["first/prepared.mkv"] and len(run.encodes) == 2
    assert run.files == {"prepared.mkv": "encode 2"}
    # Nothing of the first one is left, its folder neither.
    assert sorted(p.name for p in run.inbox.iterdir()) == ["prepared.mkv", "renditions.json"]
    assert [v["file"] for v in run.contract["video"]] == ["prepared.mkv"]
    scan = run.contract["scan"]
    assert (scan["found"], scan["done"], scan["verified"]["sampleDone"]) == (
        "mixed", "deinterlaced-frame", "progressive")


@pytest.mark.parametrize("codec", ["mpeg2video", "hevc"])
def test_the_contract_of_a_title_made_again_is_the_second_plans(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str) -> None:
    # What it says was done to the frames, and to every rung: an encode with the
    # frames idet marks deinterlaced, whatever the first plan was.
    contract = Run(tmp_path, monkeypatch, codec, [REFUSED]).contract
    assert contract["scan"]["filter"] == MARKED
    [v0] = contract["video"]
    assert (v0["file"], v0["mode"], v0["encoder"]) == ("prepared.mkv", "encode", "libx265")


class Killed(BaseException):
    pass


@pytest.mark.parametrize("step", range(6))
def test_a_kill_while_an_older_handoff_is_cleared_leaves_no_video_without_its_contract(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int) -> None:
    # The packager takes a prepared.mkv for a handoff, with or without one.
    (tmp_path / worker.FIRST_DIR).mkdir()
    older = ("a.mkv", "prepared.mkv", "renditions.json", "v1.mkv", "first/prepared.mkv")
    for name in older:
        (tmp_path / name).write_text("an older run's")
    unlink, listed, left = Path.unlink, Path.iterdir, [step]

    def unlink_(self: Path, **kw: bool) -> None:
        if not left[0]:
            raise Killed
        left[0] -= 1
        unlink(self, **kw)

    # Whatever order the folder lists them in.
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(
        sorted(listed(self), reverse=True, key=lambda p: (p.name != "prepared.mkv", p.name))))
    monkeypatch.setattr(Path, "unlink", unlink_)
    if step < len(older):
        with pytest.raises(Killed):
            worker._clear_inbox_files(tmp_path, "i")
    else:
        worker._clear_inbox_files(tmp_path, "i")
    there = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()}
    assert len(there) == len(older) - step
    assert "prepared.mkv" not in there if step else there == set(older)


def test_an_older_first_rung_that_cannot_be_removed_keeps_its_contract(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    older = {"prepared.mkv", "renditions.json", "v1.mkv"}
    for name in older:
        (tmp_path / name).write_text("an older run's")
    unlink, stays = Path.unlink, "prepared.mkv"
    monkeypatch.setattr(Path, "unlink",
                        lambda self: _full() if self.name == stays else unlink(self))
    worker._clear_inbox_files(tmp_path, "i")
    assert {p.name for p in tmp_path.iterdir()} == older
    # Another file that cannot be removed holds nothing else up.
    stays = "renditions.json"
    worker._clear_inbox_files(tmp_path, "i")
    assert [p.name for p in tmp_path.iterdir()] == ["renditions.json"]


@pytest.mark.parametrize(("codec", "verdict"), [
    ("mpeg2video", None),       # an encode
    ("mpeg2video", "made again"),
    ("hevc", None),             # a copy with a contract of its own
])
def test_no_contract_is_written_beside_an_older_first_rung_that_stays(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, verdict: str | None) -> None:
    # A first rung the storage holds busy, which can be neither removed nor
    # replaced: the step fails, and the older handoff is left as it was.
    unlink, move, inbox = Path.unlink, Path.replace, tmp_path / "inbox"

    def busy(*_a: object) -> None:
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(Path, "unlink", lambda self, **kw: busy()
                        if self == inbox / "prepared.mkv" else unlink(self, **kw))
    monkeypatch.setattr(Path, "replace", lambda self, target: busy()
                        if Path(target) == inbox / "prepared.mkv" else move(self, target))
    older = ("prepared.mkv", "renditions.json", "v1.mkv")
    ok = FieldsVerification(ok=True, frames=1500, sample_done="progressive",
                            sample_found="progressive")
    run = Run(tmp_path, monkeypatch, codec, [REFUSED if verdict else ok], older=older,
              ladder="source,480p" if codec == "mpeg2video" else "")
    assert not run.ok and run.steps.written[-1] == "failed"
    # Nothing of this run is beside the older files, its folders neither.
    assert {p.name: p.read_text() for p in inbox.iterdir()} == dict.fromkeys(older,
                                                                             "an older run's")


@pytest.mark.parametrize("codec", ["mpeg2video", "hevc"])
def test_an_older_handoff_is_gone_before_the_first_encode(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str) -> None:
    # A kill while it is made leaves nothing of the older run, whose source may
    # have been another file.
    older = ("prepared.mkv", "v2.mkv", "renditions.json")
    run = Run(tmp_path, monkeypatch, codec, [REFUSED], older=older)
    assert run.ok and run.besides == (
        [[], ["first/prepared.mkv"]] if codec == "mpeg2video" else [[]])
    assert sorted(p.name for p in run.inbox.iterdir()) == ["prepared.mkv", "renditions.json"]


@pytest.mark.parametrize(("codec", "fails", "step", "files"), [
    # An encode's first package stands.
    ("mpeg2video", (2,), "done", {"prepared.mkv": "encode 1"}),
    # And so does a copy whose read-through asked for an encode.
    ("hevc", (1,), "not_applicable", {}),
])
def test_a_second_encode_that_fails_leaves_the_first_package(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, fails: tuple[int, ...],
        step: str, files: dict[str, str]) -> None:
    run = Run(tmp_path, monkeypatch, codec, [REFUSED], fails)
    assert run.ok and run.steps.written == ["in_progress", step]
    assert len(run.encodes) == fails[0]
    assert run.files == files
    assert not (run.inbox / worker.AGAIN_DIR).exists()
    scan = run.contract["scan"]
    # The word is what was done; the record says that it is not borne out.
    assert (scan["found"], scan["done"]) == ("mixed", "progressive")
    v = scan["verified"]
    assert (v["ok"], v["complete"], v["seen"], v["why"]) == (
        False, True, 60, "fields in the title; made again for it, the encode failed")


@pytest.mark.parametrize("verdict", [REFUSED, FieldsVerification(
    ok=True, frames=1500, sample_done="progressive", sample_found="progressive")])
def test_a_ladder_is_put_into_the_inbox_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              verdict: FieldsVerification) -> None:
    run = Run(tmp_path, monkeypatch, "mpeg2video", [verdict], ladder="source,480p,360p")
    made = f"encode {len(run.encodes)}"
    assert len(run.encodes) == (1 if verdict.ok else 2)
    assert run.files == {name: made for name in ("prepared.mkv", "v1.mkv", "v2.mkv")}
    assert sorted(p.name for p in run.inbox.iterdir()) == [
        "prepared.mkv", "renditions.json", "v1.mkv", "v2.mkv"]


@pytest.mark.parametrize(("codec", "refuses", "ok", "files", "encodes"), [
    # The second package cannot be put in its place: the first one stands.
    ("mpeg2video", ("again",), True, ["prepared.mkv", "v1.mkv"], 2),
    # Nor can the first: the title fails, and nothing is handed off.
    ("mpeg2video", ("again", "first"), False, [], 2),
    # A copy stands as it is.
    ("hevc", ("again",), True, [], 1),
])
def test_a_package_that_cannot_be_moved_is_no_half_handoff(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, refuses: tuple[str, ...],
        ok: bool, files: list[str], encodes: int) -> None:
    move = Path.replace

    def replace_(self: Path, target: Path) -> Path:
        # The first rung goes last: the others are there by then.
        if self.parent.name in refuses and self.name == "prepared.mkv":
            raise OSError(errno.ENOSPC, "No space left on device")
        return move(self, target)

    monkeypatch.setattr(Path, "replace", replace_)
    run = Run(tmp_path, monkeypatch, codec, [REFUSED],
              ladder="source,480p" if codec == "mpeg2video" else "")
    assert (run.ok, len(run.encodes)) == (ok, encodes)
    assert run.steps.written[-1] == ("failed" if not ok else "done" if files else
                                     "not_applicable")
    if not ok:
        assert not run.inbox.exists()
        return
    assert run.files == dict.fromkeys(files, "encode 1")
    assert sorted(p.name for p in run.inbox.iterdir()) == sorted([*files, "renditions.json"])
    assert run.contract["scan"]["verified"]["why"] == (
        "fields in the title; made again for it, the encode failed")


LADDER = ["prepared.mkv", "v1.mkv", "v2.mkv"]


@pytest.mark.parametrize(("fails", "tried"), [
    ("v2.mkv", ["v1.mkv", "v2.mkv"]),
    ("the contract", ["v1.mkv", "v2.mkv", "the contract"]),
    ("prepared.mkv", ["v1.mkv", "v2.mkv", "the contract", "prepared.mkv"]),
    ("", ["v1.mkv", "v2.mkv", "the contract", "prepared.mkv"])])
def test_the_first_rung_is_moved_last_after_the_contract_or_nothing_is(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str, tried: list[str]) -> None:
    made = tmp_path / worker.AGAIN_DIR
    made.mkdir()
    rungs = _plan(judge_fields("tb", [WHOLE] * 5)).rungs
    results = []
    for name in LADDER:
        (made / name).write_text("made")
        results.append(ff.RungResult(rung=rungs[0], path=made / name, size_bytes=4, width=720,
                                     height=576, decoder="cpu"))
    move, seen = Path.replace, []

    def step(name: str) -> None:
        # A kill here leaves no first rung without the contract beside it.
        assert not (tmp_path / "prepared.mkv").exists()
        assert (tmp_path / "renditions.json").exists() is (name == "prepared.mkv")
        seen.append(name)
        if name == fails:
            raise (TranscodeError("the source changed") if name == "the contract"
                   else OSError(errno.ENOSPC, "No space left on device"))

    def replace_(self: Path, target: Path) -> Path:
        step(self.name)
        return move(self, target)

    def contract(placed: list) -> dict:
        assert [r.path for r in placed] == [tmp_path / name for name in LADDER]
        step("the contract")
        return {"version": 1}

    monkeypatch.setattr(Path, "replace", replace_)
    if not fails:
        worker._placed(results, tmp_path, contract)
        assert seen == tried
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*LADDER, "renditions.json"])
        return
    with pytest.raises((OSError, TranscodeError)):
        worker._placed(results, tmp_path, contract)
    assert seen == tried
    assert [p.name for p in tmp_path.iterdir()] == [worker.AGAIN_DIR]


def test_the_worker_takes_the_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No verdict is made up: a read-through would ask for one.
    run = Run(tmp_path, monkeypatch, "mpeg2video", [], read_through=False)
    assert run.ok and len(run.encodes) == 1
    scan = run.contract["scan"]
    assert (scan["found"], scan["done"], scan["verified"]) == ("unexamined", "progressive", None)


def _full(*_a: object, **_k: object) -> None:
    raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize(("codec", "step"), [("mpeg2video", "done"), ("hevc", "not_applicable")])
def test_a_full_temporary_folder_fails_no_title(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, step: str) -> None:
    monkeypatch.setattr(worker.tempfile, "mkdtemp", _full)
    run = Run(tmp_path, monkeypatch, codec, [])
    assert run.ok and run.steps.written == ["in_progress", step]
    scan = run.contract["scan"]
    # Made all the same, and said not to be read through.
    assert (scan["found"], scan["done"]) == ("unexamined", "progressive")
    assert scan["verified"] == {
        "ok": False, "why": "no room for the read-through", "sampleDone": "progressive",
        "sampleFound": "progressive", "complete": False}


def test_a_window_with_no_room_for_its_prints_is_a_failed_one(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ff.tempfile, "mkdtemp", _full)
    f = ff.examine_fields(SRC, _probe("h264", 1920, 1080, field_order="progressive"))
    assert (f.found, f.by, f.frames) == ("unknown", "failed", 0)
    plan = plan_renditions(_probe("h264", 1920, 1080, field_order="progressive"),
                           parse_ladder(""), CPU_ENCODERS, fields=f)
    assert (plan.all_copy, plan.scan_done) == (True, "unexamined")


def test_a_folder_left_by_a_crashed_encode_goes(tmp_path: Path) -> None:
    for name in (worker.FIRST_DIR, worker.AGAIN_DIR):
        left = tmp_path / name
        left.mkdir()
        (left / "prepared.mkv").write_text("half")
    (tmp_path / "prepared.mkv").write_text("old")
    worker._clear_inbox_files(tmp_path, "i")
    assert list(tmp_path.iterdir()) == []
