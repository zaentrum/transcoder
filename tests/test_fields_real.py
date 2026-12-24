"""Sources in fields, end to end on made clips (skipped without ffmpeg 7).

Each kind is made here with ffmpeg, never taken from a title:

  * true 50i: testsrc2 at 50 frames a second, woven into 25 frames of two
    fields each (tinterlace=mode=interleave_top), as MPEG-2 coded as fields;
  * 60i, bottom field first, as interlaced H.264 (the H.264 a CPU host used
    to pass through);
  * a telecined film: a 23.976p clip through telecine=pattern=23 (29.97);
  * whole frames marked as fields: a 25p clip through setfield=tff, as HEVC
    in Matroska marked tb, and as MPEG-2 coded as fields — a film transfer
    at 25 frames, with a dark logo of its own in fields in a corner and a
    fade to near black, where the logo is all idet sees;
  * mixed: 25p, then 50i woven; a telecined film, then 60i woven; and a
    telecined film whose last eighth is 60i video (a film with video parts,
    which a decimate would spoil and leave combed);
  * a telecined film cut every 2.5 s, each cut at another place of its
    cadence, and one half of which is a held picture;
  * a source marked progressive (MPEG-2 in MPEG-TS: its first picture is),
    2 s of 25p, then 50i woven;
  * HEVC coded as field pictures: 50i split into its fields
    (separatefields), each a picture of its own (libx265 interlace=tff);
  * end credits in a real font that roll in whole frames (credits.png and
    credits2.png, set for these tests in Aileron, CC0), by themselves, after a
    film and between its parts, and set in columns that fill the width;
  * video in fields that tilts;
  * video in fields between black bars, by itself and in a film, and a film
    whose every cut falls between the two fields of a frame;
  * clips whose every moment is numbered in a code strip, and clips whose
    every picture's closed captions are numbered pair by pair
    (tests/fieldcode.py), read back frame by frame and pair by pair.

The pictures of the progressive clips are testsrc2 drawn at twice their
height and scaled down, as a camera's picture is: testsrc2 as drawn has
detail one line high, which idet reads as combing in a progressive frame.

Every one runs through the worker's `_process_one` with the CPU encoders,
and the handoff is checked: the video's frame rate, frames and mark, idet's
verdict of the encode, and the record in renditions.json.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from transcoder.decision import CPU_ENCODERS, _window_kind, parse_ladder
from transcoder.ffmpeg import (
    FIELDMATCH_CHAIN,
    EncodeSettings,
    _idet_window,
    examine_fields,
    ffprobe,
)
from transcoder.katalog import ClaimedItem
from transcoder.worker import _inbox_dir, _process_one


def _ffmpeg_major() -> int:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return 0
    first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL).stdout.split("\n", 1)[0]
    m = re.search(r"version n?(\d+)\.", first)
    return int(m.group(1)) if m else 99


def _has(kind: str, name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", f"-{kind}"], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL).stdout
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


pytestmark = [
    pytest.mark.skipif(_ffmpeg_major() < 7,
                       reason="needs ffmpeg/ffprobe >= 7 (the image pins 7.1)"),
    pytest.mark.skipif(_ffmpeg_major() >= 7 and not all(
        _has("filters", f) for f in ("idet", "bwdif", "fieldmatch", "decimate", "telecine",
                                     "tinterlace", "setfield")), reason="needs ffmpeg's filters"),
    pytest.mark.skipif(_ffmpeg_major() >= 7 and not all(
        _has("encoders", e) for e in ("libx265", "libx264", "mpeg2video")),
        reason="needs libx265, libx264 and mpeg2video"),
]

ITEM_ID = "0f1e2d3c-0000-4000-8000-0000000000f1"
SECONDS = 4
# MPEG-2 coded as fields, top field first as setfield marks the frames
# (ffmpeg 9 takes no -top on an encoder).
MPEG2_FIELDS = ["-c:v", "mpeg2video", "-flags", "+ildct+ilme", "-q:v", "3"]


def picture(w: int, h: int, rate: str, seconds: int = SECONDS) -> str:
    """A camera's picture: testsrc2 drawn twice as tall, scaled down."""
    return f"testsrc2=s={w}x{h * 2}:r={rate}:d={seconds},scale={w}:{h}"


def _make(path: Path, inputs: list[str], vf: str, vcodec: list[str], *,
          complex_graph: bool = False, extra: list[str] | None = None,
          seconds: int = SECONDS) -> Path:
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for source in inputs:
        args += ["-f", "lavfi", "-i", source]
    args += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}"]
    audio = len(inputs)
    if complex_graph:
        args += ["-filter_complex", vf + "[v]", "-map", "[v]"]
    else:
        args += ["-map", "0:v", "-vf", vf]
    args += ["-map", f"{audio}:a", *vcodec, "-c:a", "aac", *(extra or []), str(path)]
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL)
    return path


def _cut_film(path: Path) -> Path:
    """12 s of a telecined film edited after the pulldown: a shot every 2.5
    s, each telecined on its own and cut at another place of its cadence."""
    graph, names = [], []
    for n, k in enumerate((0, 3, 1, 4, 2)):
        graph.append(f"{picture(720, 480, '24000/1001', 3)},hue=h={n * 60},telecine=pattern=23,"
                     f"trim=start_frame={k}:end_frame={k + 75},setpts=N*1001/30000/TB[s{n}]")
        names.append(f"[s{n}]")
    graph.append("".join(names) + f"concat=n={len(names)}:v=1,setpts=N*1001/30000/TB,setfield=tff")
    return _make(path, [], ";".join(graph), MPEG2_FIELDS, complex_graph=True, seconds=13,
                 extra=["-r", "30000/1001"])


@pytest.fixture(scope="module")
def clips(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("fields")
    return {
        "50i": _make(d / "50i.mkv", [f"testsrc2=s=720x576:r=50:d={SECONDS}"],
                     "tinterlace=mode=interleave_top,setfield=tff", MPEG2_FIELDS),
        "60i_bff": _make(d / "60i.mkv", [picture(720, 480, "60000/1001")],
                         "tinterlace=mode=interleave_bottom,setfield=bff",
                         ["-c:v", "libx264", "-preset", "ultrafast", "-flags", "+ildct+ilme",
                          "-x264-params", "bff=1"]),
        "telecine": _make(d / "telecine.mkv", [picture(720, 480, "24000/1001")],
                          "telecine=pattern=23,setfield=tff", MPEG2_FIELDS),
        "hevc_marked": _make(d / "hevc_marked.mkv", [picture(1280, 720, "25")], "setfield=tff",
                             ["-c:v", "libx265", "-preset", "ultrafast",
                              "-x265-params", "log-level=error"], extra=["-field_order", "tb"]),
        "film_mpeg2": _make(
            d / "film.mkv",
            [picture(720, 576, "25") + f",fade=t=out:st={SECONDS - 1.5}:d=0.5:c=0x101010",
             f"testsrc2=s=96x48:r=50:d={SECONDS},hue=s=0,eq=brightness=-0.25,"
             "tinterlace=mode=interleave_top"],
            "[0][1]overlay=x=600:y=24:shortest=1,setfield=tff", MPEG2_FIELDS, complex_graph=True),
        "mixed": _make(d / "mixed.mkv",
                       [picture(720, 576, "25", SECONDS // 2),
                        picture(720, 576, "50", SECONDS // 2)],
                       "[1]tinterlace=mode=interleave_top[i];[0][i]concat=n=2:v=1,setfield=tff",
                       MPEG2_FIELDS, complex_graph=True),
        "hevc_field_pictures": _make(
            d / "hevc_fields.mkv", [picture(720, 576, "50")],
            "tinterlace=mode=interleave_top,setfield=tff,separatefields",
            ["-c:v", "libx265", "-preset", "ultrafast",
             "-x265-params", "log-level=error:interlace=tff"]),
        "film_85_video_15": _make(
            d / "film_85_video_15.mkv",
            [picture(720, 480, "24000/1001", 7), picture(720, 480, "60000/1001", 1)],
            "[0]telecine=pattern=23[f];[1]tinterlace=mode=interleave_top[i];"
            "[f][i]concat=n=2:v=1,setfield=tff", MPEG2_FIELDS, complex_graph=True,
            seconds=8),
        "telecine_cuts": _cut_film(d / "telecine_cuts.mkv"),
        "telecine_held": _make(
            d / "telecine_held.mkv",
            [picture(720, 480, "24000/1001", 2), picture(720, 480, "24000/1001", 1),
             picture(720, 480, "24000/1001", 2), picture(720, 480, "24000/1001", 1)],
            "[1]trim=end_frame=1,loop=loop=71:size=1,setpts=N/(24000/1001)/TB[h1];"
            "[3]trim=end_frame=1,loop=loop=71:size=1,setpts=N/(24000/1001)/TB[h3];"
            "[0][h1][2][h3]concat=n=4:v=1,fps=24000/1001,telecine=pattern=23,setfield=tff",
            MPEG2_FIELDS, complex_graph=True, seconds=10),
        "progressive_then_50i": _make(
            d / "progressive_then_50i.ts",
            [picture(720, 576, "25", 2), picture(720, 576, "50", 6)],
            "[1]tinterlace=mode=interleave_top[i];[0][i]concat=n=2:v=1",
            ["-c:v", "mpeg2video", "-q:v", "3"], complex_graph=True, seconds=8),
        "film_and_60i": _make(
            d / "film_and_60i.mkv",
            [picture(720, 480, "24000/1001", SECONDS // 2),
             picture(720, 480, "60000/1001", SECONDS // 2)],
            "[0]telecine=pattern=23[f];[1]tinterlace=mode=interleave_top[i];"
            "[f][i]concat=n=2:v=1,setfield=tff", MPEG2_FIELDS, complex_graph=True),
    }


class StubKatalog:
    def __init__(self) -> None:
        self.steps: list[tuple[str, dict]] = []

    def upsert_step(self, _item_id: str, status: str, **kw: object) -> None:
        self.steps.append((status, kw))


def _run(tmp_path: Path, src: Path, ladder: str = "", **settings) -> tuple[bool, StubKatalog, Path]:
    cfg = EncodeSettings(ladder=tuple(parse_ladder(ladder)), encoders=CPU_ENCODERS,
                         x264_preset="ultrafast", x265_preset="ultrafast", segment_seconds=2,
                         **settings)
    client = StubKatalog()
    item = ClaimedItem(id=ITEM_ID, type="movie", title="clip", year=None, duration_ms=None,
                       path=str(src))
    (tmp_path / "packages").mkdir(parents=True, exist_ok=True)    # the store
    ok = _process_one(item, client, _inbox_dir(tmp_path / "packages", ITEM_ID), cfg)
    return ok, client, tmp_path / "packages" / "_inbox" / ITEM_ID


def _video(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                          "-show_entries", "stream=codec_name,avg_frame_rate,field_order,"
                          "nb_read_frames,width,height", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def _idet(path: Path) -> dict[str, int]:
    """idet's single-frame verdicts over the whole of a file's video."""
    out = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-i", str(path),
                          "-map", "0:v:0", "-vf", "idet,metadata=mode=print:file=-",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stdout
    found = re.findall(r"lavfi\.idet\.single\.current_frame=(\w+)", out)
    return {k: found.count(k) for k in ("tff", "bff", "progressive", "undetermined")}


def _progressive_in_fact(path: Path, most: float = 0.02) -> None:
    """idet calls no more than `most` of the frames it determines TFF or
    BFF."""
    c = _idet(path)
    determined = c["tff"] + c["bff"] + c["progressive"]
    assert determined > 0
    assert c["tff"] + c["bff"] <= most * determined, c


def _contract(inbox: Path) -> dict:
    return json.loads((inbox / "renditions.json").read_text())


def test_each_kind_is_found_what_it_is(clips: dict[str, Path]) -> None:
    found = {}
    for name, path in clips.items():
        f = examine_fields(path, ffprobe(path))
        found[name] = (f.found, f.by, f.order)
    assert found == {
        "50i": ("fields", "pictures", "tff"),
        "60i_bff": ("fields", "pictures", "bff"),
        "telecine": ("telecine", "pictures", "tff"),
        "hevc_marked": ("progressive", "pictures", "tff"),
        "film_mpeg2": ("progressive", "pictures", "tff"),
        "mixed": ("mixed", "pictures", "tff"),          # whole frames in its first window
        "film_85_video_15": ("mixed", "pictures", "tff"),
        "telecine_cuts": ("film", "pictures", "tff"),   # its cadence breaks: field-matched
        "telecine_held": ("film", "pictures", "tff"),   # its held pictures read whole
        "progressive_then_50i": ("mixed", "pictures", "tff"),   # likewise
        "film_and_60i": ("mixed", "pictures", "tff"),
        "hevc_field_pictures": ("field_pictures", "bitstream", "tff"),
    }


def test_the_field_matched_chain_does_not_take_chance_for_combing() -> None:
    # Whole frames of a soft picture moving by half a pixel: idet's own
    # threshold calls most of them combed by chance, and the chain's second
    # bwdif would rebuild them from one field. It changes none that fieldmatch
    # does not mark itself.
    clip = ("color=gray:s=1800x1400:r=25:d=0.04,format=gray,noise=alls=100:all_seed=7,"
            "gblur=sigma=2,eq=contrast=6,format=yuv420p,loop=loop=99:size=1,"
            "setpts=N/25/TB,crop=1440:1152:x=n:y=0,scale=720:576,setfield=tff,")

    def frames(chain: str) -> list[str]:
        out = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-f", "lavfi",
                              "-i", clip + chain, "-pix_fmt", "yuv420p", "-f", "framemd5", "-"],
                             capture_output=True, text=True, check=True).stdout
        return [ln.split(",")[-1] for ln in out.splitlines() if not ln.startswith("#")]

    chain = FIELDMATCH_CHAIN.format(order="tff")
    made = frames(chain)
    assert len(made) == 100
    assert made == frames(chain.partition(",copy,")[0])


def test_50i_is_deinterlaced_at_its_field_rate(tmp_path: Path, clips: dict[str, Path]) -> None:
    src = clips["50i"]
    ok, client, inbox = _run(tmp_path, src, deinterlace="field")
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    assert "scan=fields:pictures:deinterlaced-field@50/1 " in details
    assert "src_codec=mpeg2video" in details
    out, before = _video(inbox / "prepared.mkv"), _video(src)
    assert (out["codec_name"], out["avg_frame_rate"], out["field_order"]) == (
        "hevc", "50/1", "progressive")
    assert int(out["nb_read_frames"]) == 2 * int(before["nb_read_frames"])
    _progressive_in_fact(inbox / "prepared.mkv")
    scan = _contract(inbox)["scan"]
    assert {k: scan[k] for k in ("found", "judgedBy", "fieldOrder", "done", "order",
                                 "frameRate", "filter")} == {
        "found": "fields", "judgedBy": "pictures", "fieldOrder": "tb",
        "done": "deinterlaced-field", "order": "tff", "frameRate": "50/1",
        # 25 frames: no captions handed on twice (README "Closed captions").
        "filter": "bwdif=mode=send_field:parity=tff:deint=all,sidedata=mode=delete:type=A53_CC"}
    assert scan["idet"]["tff"] > 0.9 * scan["idet"]["frames"]
    # The audio goes with it, from the same start.
    streams = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time", "-of", "json",
         str(inbox / "prepared.mkv")], capture_output=True, text=True, check=True,
    ).stdout)["streams"]
    starts = {s["codec_type"]: float(s.get("start_time") or 0) for s in streams}
    assert starts["audio"] == pytest.approx(starts["video"], abs=0.03)


def test_50i_at_its_frame_rate_by_default(tmp_path: Path, clips: dict[str, Path]) -> None:
    # The default setting: one frame of every two fields.
    src = clips["50i"]
    ok, client, inbox = _run(tmp_path, src)
    assert ok and "scan=fields:pictures:deinterlaced-frame@25/1 " in str(
        client.steps[-1][1]["details"])
    out = _video(inbox / "prepared.mkv")
    assert (out["avg_frame_rate"], out["field_order"]) == ("25/1", "progressive")
    assert int(out["nb_read_frames"]) == int(_video(src)["nb_read_frames"])
    _progressive_in_fact(inbox / "prepared.mkv")
    scan = _contract(inbox)["scan"]
    assert (scan["done"], scan["frameRate"], scan["filter"]) == (
        "deinterlaced-frame", "25/1", "bwdif=mode=send_frame:parity=tff:deint=all")


def test_interlaced_h264_is_no_longer_passed_through(tmp_path: Path,
                                                      clips: dict[str, Path]) -> None:
    # Browser-friendly H.264, which a CPU host copied: in fields, it is
    # encoded, bottom field first as idet and its mark say, at 59.94.
    ok, client, inbox = _run(tmp_path, clips["60i_bff"], deinterlace="field")
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    assert "scan=fields:pictures:deinterlaced-field@60000/1001 " in details
    contract = _contract(inbox)
    [v0] = contract["video"]
    assert (v0["mode"], v0["encoder"]) == ("encode", "libx265")
    assert contract["scan"]["filter"] == "bwdif=mode=send_field:parity=bff:deint=all"
    _progressive_in_fact(inbox / "prepared.mkv")
    out = _video(inbox / "prepared.mkv")
    assert int(out["nb_read_frames"]) == 2 * int(_video(clips["60i_bff"])["nb_read_frames"])


def test_a_telecined_film_is_brought_back_to_its_frames(tmp_path: Path,
                                                         clips: dict[str, Path]) -> None:
    src = clips["telecine"]
    ok, client, inbox = _run(tmp_path, src)
    assert ok and "scan=telecine:pictures:inverse-telecine@24000/1001 " in str(
        client.steps[-1][1]["details"])
    out, before = _video(inbox / "prepared.mkv"), _video(src)
    assert (out["avg_frame_rate"], out["field_order"]) == ("24000/1001", "progressive")
    assert int(out["nb_read_frames"]) == pytest.approx(int(before["nb_read_frames"]) * 4 / 5, abs=1)
    _progressive_in_fact(inbox / "prepared.mkv")
    scan = _contract(inbox)["scan"]
    assert (scan["found"], scan["done"], scan["frameRate"]) == (
        "telecine", "inverse-telecine", "24000/1001")
    assert scan["idet"]["repeatedTop"] > 0 and scan["idet"]["repeatedBottom"] > 0


def test_whole_frames_marked_as_fields_are_copied_and_say_so(tmp_path: Path,
                                                              clips: dict[str, Path]) -> None:
    # HEVC Main marked tb, its frames whole: copied as before, and the
    # record of the copy says it was found progressive.
    ok, client, inbox = _run(tmp_path, clips["hevc_marked"])
    assert ok and client.steps[-1][0] == "not_applicable"
    details = str(client.steps[-1][1]["details"])
    assert "reason=source_already_hevc:hevc" in details
    assert "scan=progressive:pictures:progressive@25/1 " in details
    assert sorted(p.name for p in inbox.iterdir()) == ["renditions.json"]
    contract = _contract(inbox)
    [v0] = contract["video"]
    assert (v0["file"], v0["mode"], v0["carries"]) == (None, "copy",
                                                       ["video", "audio", "subtitles"])
    assert {k: contract["scan"][k] for k in ("found", "judgedBy", "fieldOrder", "done",
                                             "filter")} == {
        "found": "progressive", "judgedBy": "pictures", "fieldOrder": "tb",
        "done": "progressive", "filter": None}


def test_an_mpeg2_film_transfer_at_25_frames_is_left_as_it_is(tmp_path: Path,
                                                               clips: dict[str, Path]) -> None:
    # Progressive frames in an MPEG-2 stream coded and marked as fields, a
    # dark logo of its own in fields: encoded frame for frame, not
    # deinterlaced (bwdif would only soften it), and marked progressive.
    src = clips["film_mpeg2"]
    ok, client, inbox = _run(tmp_path, src)
    assert ok and client.steps[-1][0] == "done"
    assert "scan=progressive:pictures:progressive@25/1 " in str(
        client.steps[-1][1]["details"])
    out, before = _video(inbox / "prepared.mkv"), _video(src)
    assert (out["avg_frame_rate"], out["field_order"]) == ("25/1", "progressive")
    assert out["nb_read_frames"] == before["nb_read_frames"]
    scan = _contract(inbox)["scan"]
    assert (scan["done"], scan["filter"]) == ("progressive", "setfield=prog")
    assert scan["idet"]["tff"] + scan["idet"]["bff"] == 0


def _copied(src: Path, to: Path, *before: str, bsf: str = "") -> Path:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *before, "-i", str(src),
                    "-map", "0", "-c", "copy", "-copyinkf",
                    *(["-bsf:v", bsf] if bsf else []), str(to)],
                   check=True, stdin=subprocess.DEVNULL)
    return to


@pytest.mark.parametrize(("vcodec", "bytes_in", "missing", "step", "why"), [
    # A copy, read through on its own: the decoder says so.
    (["-c:v", "libx265", "-preset", "ultrafast", "-field_order", "tb", "-x265-params",
      "log-level=error:keyint=25:min-keyint=25:scenecut=0:bframes=2:b-adapt=0:open-gop=0"],
     1, 1, "not_applicable", "error submitting packet to decoder"),
    # An encode; MPEG-2's decoder leaves the picture out without a word.
    ([*MPEG2_FIELDS, "-bf", "2", "-g", "12"], 1, 1, "done", "99 of 100 packets read through"),
    # One byte in 500: every frame is there, one of them not whole.
    ([*MPEG2_FIELDS, "-bf", "2", "-g", "12"], 500, 0, "done", "corrupt decoded frame"),
])
def test_a_damaged_picture_in_the_middle_is_not_a_complete_read(
        tmp_path: Path, vcodec: list[str], bytes_in: int, missing: int, step: str,
        why: str) -> None:
    # A B-frame, which no other picture needs.
    whole = _make(tmp_path / "whole.mkv", [picture(720, 576, "25")], "setfield=tff", vcodec)
    src = _copied(whole, tmp_path / "damaged.mkv",
                  bsf=f"noise=amount='if(eq(n,53),{bytes_in},0)'")
    ok, client, inbox = _run(tmp_path, src)
    assert ok and client.steps[-1][0] == step
    scan = _contract(inbox)["scan"]
    assert (scan["found"], scan["done"], scan["verified"]["ok"], scan["verified"]["complete"]) == (
        "unexamined", "progressive", False, False), scan
    # One missing, no more than a decoder may leave out at the start.
    assert scan["verified"]["frames"] == SECONDS * 25 - missing
    assert scan["verified"]["why"] == f"not read whole: {why}"


# --------------------------------------------- a ticker in fields over a film
def _ticker_film(path: Path, seconds: int, enable: str = "1", at: int = 234) -> Path:
    """Film that pans at 25 frames, a ticker of a tenth of its height over it
    that moves at 50 fields a second, `at` lines from its top."""
    return _make(
        path, [picture(1056, 288, "25", seconds), f"testsrc2=s=1056x28:r=50:d={seconds}"],
        "[0]crop=352:288:x=mod(n*3\\,700):y=0[film];"
        "[1]crop=352:28:x=mod(n*3\\,700):y=0,tinterlace=mode=interleave_top[tape];"
        f"[film][tape]overlay=x=0:y={at}:enable='{enable}':shortest=1,setfield=tff",
        ["-c:v", "mpeg2video", "-flags", "+ildct+ilme", "-q:v", "2"], complex_graph=True,
        seconds=seconds)


@pytest.mark.parametrize(("at", "done", "whole"), [
    # Over the margin the middle leaves out: the middle of the picture, and
    # all of it, read whole.
    (256, "fields-left", 5),    # the lowest lines
    (232, "fields-left", 5),    # where a picture is sure to be seen
    # In the middle, where so low a picture shows it without its strip.
    (140, "field-matched", 0),
])
def test_a_ticker_in_fields_over_a_film_is_found(tmp_path: Path, at: int, done: str,
                                                 whole: int) -> None:
    ok, client, inbox = _run(tmp_path, _ticker_film(tmp_path / "ticker.mkv", 12, at=at))
    assert ok and f"scan=mixed:pictures:{done}@25/1 " in str(client.steps[-1][1]["details"])
    scan = _contract(inbox)["scan"]
    assert scan["idet"]["windows"]["whole"] == whole
    if done == "fields-left":    # its film is not deinterlaced for it
        assert scan["filter"] == "setfield=prog"


def test_a_ticker_between_the_windows_of_two_minutes_is_found(tmp_path: Path) -> None:
    # 130 s: the windows are 200 frames long and lie 26 s apart.
    src = _ticker_film(tmp_path / "long.mkv", 130, enable="between(t,25,28)", at=232)
    ok, client, inbox = _run(tmp_path, src)
    assert ok and "scan=mixed:pictures:progressive@25/1 " in str(client.steps[-1][1]["details"])
    scan = _contract(inbox)["scan"]
    # As many frames as asked for, no two more a window.
    assert (scan["idet"]["frames"], scan["idet"]["windows"]["whole"]) == (1000, 5)
    v = scan["verified"]
    assert (v["ok"], v["complete"], v["why"], v["frames"], v["chunksInFields"]) == (
        False, True, "woven frames in the title", 3250, 0)
    assert v["seen"] >= 60


# ------------------------------------------- whole frames that comb by chance
# End credits set in a font (Aileron, CC0), 720 pixels wide, in one tall picture
# that rolls up by two lines a frame: idet says of every frame that it combs.
CREDITS = Path(__file__).with_name("credits.png")
CREDITS_THAT_COMB = Path(__file__).with_name("credits2.png")
DEPTHS = pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le"], ids=["8 bits", "10 bits"])


def _lossless(fmt: str) -> list[str]:
    return ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", fmt]


def _luma(path: Path, start: int, count: int) -> bytes:
    """`count` frames of a video from `start`, their luma, 8 bits."""
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf",
         f"trim=start_frame={start}:end_frame={start + count},format=gray", "-fps_mode",
         "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout


def _psnr(a: bytes, b: bytes) -> float:
    assert len(a) == len(b) > 0
    wrong = sum((x - y) ** 2 for x, y in zip(a[::7], b[::7], strict=True)) / len(a[::7])
    return 99.0 if not wrong else 10 * math.log10(255 ** 2 / wrong)


def _combed(path: Path, start: int, end: int) -> int:
    """How many of a video's frames comb, by idet, but for the ticker's lines."""
    said = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:v:0", "-vf",
         f"trim=start_frame={start}:end_frame={end},crop=352:200:0:16,idet", "-f", "null", "-"],
        capture_output=True, text=True, check=True).stderr
    return sum(map(int, re.findall(r"Multi frame detection: TFF:\s*(\d+)\s*BFF:\s*(\d+)",
                                   said)[-1]))


@DEPTHS
def test_credits_that_roll_are_no_video(tmp_path: Path, fmt: str) -> None:
    src = tmp_path / "credits.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-framerate", "25", "-i",
                    str(CREDITS), "-vf", "crop=720:576:0:2*n,setfield=prog", "-frames:v", "200",
                    *_lossless(fmt), str(src)], check=True, stdin=subprocess.DEVNULL)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == (
        "mixed", "fields-left", None), scan
    # They comb in every frame, and are whole all the same.
    assert max(scan["idet"]["tff"], scan["idet"]["bff"]) >= 0.9 * scan["idet"]["frames"]
    assert (scan["idet"]["windows"]["video"], scan["verified"]["ok"]) == (0, False)
    assert _psnr(_luma(src, 100, 4), _luma(inbox / "prepared.mkv", 100, 4)) > 45


@DEPTHS
def test_credits_after_the_last_window_leave_the_film_as_it_is(tmp_path: Path, fmt: str) -> None:
    # 143 s of a film that pans, then 7 s of credits, which the read-through
    # alone sees.
    src = _make(tmp_path / "film.mkv", [picture(1056, 288, "25", 143),
                                        f"movie=filename={CREDITS},loop=loop=174:size=1"],
                "[0]crop=352:288:x=mod(n*3\\,700):y=0,format=yuv420p,setsar=1[film];"
                "[1]setpts=N/25/TB,fps=25,crop=352:288:184:2*n,format=yuv420p,setsar=1[end];"
                "[film][end]concat=n=2:v=1,setfield=prog", _lossless(fmt), complex_graph=True,
                seconds=150)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == ("mixed", "none", None), scan
    assert scan["idet"]["windows"]["whole"] == 5
    v = scan["verified"]
    assert (v["ok"], v["complete"], v["why"]) == (False, True, "woven frames in the title"), v
    assert _psnr(_luma(src, 1000, 8), _luma(inbox / "prepared.mkv", 1000, 8)) > 45


@DEPTHS
def test_a_part_in_fields_between_the_windows_is_made_again(tmp_path: Path, fmt: str) -> None:
    # 2 minutes of a film that pans, a ticker in fields over it, and 10 s of
    # video in fields between two of the windows. The ticker, which the sample
    # sees, hides the video from nobody, and the film stays as sharp as it was.
    src = _make(
        tmp_path / "part.mkv",
        [picture(1056, 288, "25", 120), picture(1056, 288, "50", 10),
         "testsrc2=s=1056x28:r=50:d=120"],
        f"[0]format={fmt},crop=352:288:x=mod(n*3\\,700):y=0,split[a][b];"
        "[a]trim=end_frame=1150,setpts=PTS-STARTPTS[head];"
        "[b]trim=start_frame=1400,setpts=PTS-STARTPTS[tail];"
        f"[1]format={fmt},crop=352:288:x=mod(n*3\\,700):y=0,tinterlace=mode=interleave_top,"
        "setpts=N/25/TB,fps=25[part];[head][part][tail]concat=n=3:v=1[film];"
        f"[2]format={fmt},crop=352:28:x=mod(n*3\\,700):y=0,tinterlace=mode=interleave_top[tape];"
        "[film][tape]overlay=x=0:y=232:shortest=1:format=auto,setfield=prog",
        _lossless(fmt), complex_graph=True, seconds=120)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"]) == ("mixed", "deinterlaced-frame"), scan
    assert scan["idet"]["windows"]["whole"] == 5 and "deint=all" not in scan["filter"]
    v = scan["verified"]
    assert (v["why"], v["sampleDone"]) == ("fields in the title", "fields-left"), v
    package = inbox / "prepared.mkv"
    was, now = _combed(src, 1160, 1390), _combed(package, 1160, 1390)
    # What idet's marks at 1.25 miss of it is left.
    assert was >= 150 and now <= was / 5, (was, now)
    assert _psnr(_luma(src, 500, 8)[:352 * 230], _luma(package, 500, 8)[:352 * 230]) > 45


def _own_lines_comb(path: Path, start: float | None = None) -> str:
    """What a window of a video would be, were its sides not asked: its frames'
    own lines comb as a video's do."""
    w, _why = _idet_window(path, "0:v:0", start)
    return _window_kind(w.single, w.matched["bff"], w.repeated, w.side, w.own)


def test_credits_whose_own_lines_comb_are_no_video(tmp_path: Path) -> None:
    # Set a little smaller, and further apart: by the frames' own lines they
    # comb too, up to 8 in a row. The strips at the sides say what they are.
    src = tmp_path / "credits.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-framerate", "25", "-i",
                    str(CREDITS_THAT_COMB), "-vf", "crop=720:576:0:2*n,setfield=prog",
                    "-frames:v", "200", *_lossless("yuv420p"), str(src)], check=True,
                   stdin=subprocess.DEVNULL)
    assert _own_lines_comb(src) == "video"
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"], scan["verified"]["sampleFound"]
                   ) == ("mixed", "fields-left", None, "mixed"), scan
    assert _psnr(_luma(src, 100, 4), _luma(inbox / "prepared.mkv", 100, 4)) > 45


def test_credits_whose_own_lines_comb_between_the_windows_are_left(tmp_path: Path) -> None:
    # 104 s of a film, its windows from 260, 780 and so on: credits in 570 to
    # 770, which fill most of the fourth chunk.
    src = _make(tmp_path / "film.mkv", [picture(1420, 576, "25", 104),
                                        f"movie=filename={CREDITS_THAT_COMB},loop=loop=199:size=1"],
                "[0]crop=720:576:x=mod(n*3\\,700):y=0,format=yuv420p,setsar=1,split[a][b];"
                "[a]trim=end_frame=570,setpts=PTS-STARTPTS[head];"
                "[b]trim=start_frame=770,setpts=PTS-STARTPTS[tail];"
                "[1]setpts=N/25/TB,fps=25,crop=720:576:0:2*n,format=yuv420p,setsar=1[roll];"
                "[head][roll][tail]concat=n=3:v=1,setfield=prog", _lossless("yuv420p"),
                complex_graph=True, seconds=104)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == ("mixed", "none", None), scan
    v = scan["verified"]
    assert (v["ok"], v["why"], v["sampleFound"]) == (
        False, "woven frames in the title", "progressive"), v
    assert v["chunksInFields"] >= 1
    assert _psnr(_luma(src, 700, 4), _luma(inbox / "prepared.mkv", 700, 4)) > 45


# Names of the same credits set in four columns, which fill the width.
WIDE = "crop=180:ih:360:0,split=4[c0][c1][c2][c3];[c0][c1][c2][c3]hstack=4"


def _fields_but_for_the_roll(path: Path, start: float | None = None) -> int:
    """The frames of a window that are each the one before it moved; without
    them it would be video, by its middle and its sides."""
    w, _why = _idet_window(path, "0:v:0", start)
    assert _window_kind(w.single, w.matched["bff"], w.repeated, w.side, w.own,
                        w.side_own) in ("video", "unsure")
    return w.rolled.count(True)


@DEPTHS
@pytest.mark.parametrize("vcodec", [None, ["-crf", "30"]], ids=["lossless", "coded low"])
@pytest.mark.parametrize("roll", ["2*n", "400-2*n"], ids=["up", "down"])
def test_credits_that_fill_the_width_are_no_video(tmp_path: Path, fmt: str,
                                                  vcodec: list[str] | None, roll: str) -> None:
    src = tmp_path / "credits.mkv"
    coded = ["-c:v", "libx264", "-pix_fmt", fmt, *vcodec] if vcodec else _lossless(fmt)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-framerate", "25", "-i",
                    str(CREDITS_THAT_COMB), "-vf", f"{WIDE},crop=720:576:0:{roll},setfield=prog",
                    "-frames:v", "200", *coded, str(src)], check=True, stdin=subprocess.DEVNULL)
    assert _fields_but_for_the_roll(src) == 199
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == (
        "mixed", "fields-left", None), scan
    if vcodec and fmt == "yuv420p":
        # H.264 in 8 bits stays the file it is: nothing is made of it.
        assert scan["verified"] is None and not (inbox / "prepared.mkv").exists(), scan
        return
    assert scan["verified"]["ok"] is False, scan
    # The noise of a low bit rate is hard to code again. Softened, the letters
    # would be 25 dB and less from their source.
    near = _psnr(_luma(src, 100, 4), _luma(inbox / "prepared.mkv", 100, 4))
    assert near > (38 if vcodec else 45)


@pytest.mark.parametrize("vcodec", [None, ["-crf", "30"]], ids=["lossless", "coded low"])
def test_credits_that_fill_the_width_shown_twice_are_no_video(tmp_path: Path,
                                                              vcodec: list[str] | None) -> None:
    # 25p in 50p: every frame comes twice, and the second did not move.
    src = tmp_path / "credits.mkv"
    coded = (["-c:v", "libx264", "-pix_fmt", "yuv420p", *vcodec] if vcodec
             else _lossless("yuv420p"))
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-framerate", "25", "-i",
                    str(CREDITS_THAT_COMB), "-vf",
                    f"{WIDE},crop=720:576:0:2*n,setfield=prog,fps=50", "-frames:v", "200",
                    *coded, str(src)], check=True, stdin=subprocess.DEVNULL)
    w, _why = _idet_window(src, "0:v:0", None)
    assert (w.rolled.count(True), w.rolled.count(None)) == (99, 100)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == (
        "mixed", "fields-left", None), scan


def test_credits_that_fill_the_width_at_the_end_leave_the_film_as_it_is(tmp_path: Path) -> None:
    # 164 s of a film, then 8 s of them, after the last window and from the
    # middle of a chunk of the read-through on.
    src = _make(tmp_path / "film.mkv", [picture(1420, 576, "25", 164),
                                        f"movie=filename={CREDITS_THAT_COMB},loop=loop=199:size=1"],
                "[0]crop=720:576:x=mod(n*3\\,700):y=0,format=yuv420p,setsar=1[film];"
                f"[1]setpts=N/25/TB,fps=25,{WIDE},crop=720:576:0:2*n,format=yuv420p,setsar=1[end];"
                "[film][end]concat=n=2:v=1,setfield=prog", _lossless("yuv420p"),
                complex_graph=True, seconds=172)
    assert _fields_but_for_the_roll(src, 164.0) == 199
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == ("mixed", "none", None), scan
    v = scan["verified"]
    assert (v["ok"], v["complete"], v["why"], v["sampleFound"]) == (
        False, True, "woven frames in the title", "progressive"), v
    assert _psnr(_luma(src, 4200, 4), _luma(inbox / "prepared.mkv", 4200, 4)) > 45


@pytest.mark.parametrize(("tilt", "found", "done"), [
    # A line a field cannot be told from titles that roll: left woven, and said.
    # By a line and a half fields of two frames match now and then.
    ("n", "mixed", "fields-left"),
    ("1.5*n", "mixed", "field-matched"), ("2*n", "fields", "deinterlaced-frame")])
def test_video_that_tilts_is_found_but_at_a_line_a_field(tmp_path: Path, tilt: str, found: str,
                                                         done: str) -> None:
    src = _make(tmp_path / "tilt.mkv", [picture(720, 1400, "50", 8) + ",trim=end_frame=1,"
                                        "scale=720:5600,loop=loop=399:size=1,setpts=N/50/TB"],
                f"crop=720:2304:0:4*{tilt},scale=720:576,"
                "tinterlace=mode=interleave_top,setfield=prog", _lossless("yuv420p"), seconds=8)
    f = examine_fields(src, ffprobe(src))
    ok, _client, inbox = _run(tmp_path, src)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"]) == (found, done), (f, scan)


# A picture of 4:3 between black bars, an eighth of the width each.
PILLARS = "crop=540:576:x=mod(n*{step}\\,700):y=0,pad=720:576:90:0:black"


@pytest.mark.parametrize(("field", "mark"), [("prog", "progressive"), ("tff", "tb")])
def test_video_between_black_bars_is_found(tmp_path: Path, field: str, mark: str) -> None:
    src = _make(tmp_path / "pillars.mkv", [picture(1240, 576, "50", 8)],
                PILLARS.format(step=3) + f",tinterlace=mode=interleave_top,setfield={field}",
                _lossless("yuv420p"), seconds=8)
    f = examine_fields(src, ffprobe(src))
    assert (f.found, f.video_windows, f.mark) == ("fields", 5, mark), f


def test_a_part_in_fields_between_black_bars_is_made_again(tmp_path: Path) -> None:
    # 80 s of a film, 6 s of video in fields between two of its windows.
    src = _make(
        tmp_path / "part.mkv", [picture(1240, 576, "25", 80), picture(1240, 576, "50", 6)],
        f"[0]{PILLARS.format(step=3)},split[a][b];"
        "[a]trim=end_frame=420,setpts=PTS-STARTPTS[head];"
        "[b]trim=start_frame=570,setpts=PTS-STARTPTS[tail];"
        f"[1]{PILLARS.format(step=3)},tinterlace=mode=interleave_top,"
        "setpts=N/25/TB,fps=25[part];[head][part][tail]concat=n=3:v=1,setfield=prog",
        _lossless("yuv420p"), complex_graph=True, seconds=80)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"], scan["verified"]["why"]) == (
        "mixed", "deinterlaced-frame", "fields in the title"), scan


def test_a_film_cut_between_two_fields_is_not_called_whole(tmp_path: Path) -> None:
    # A cut every second, and its frame holds a field of either shot: 40 woven
    # frames, no two in a row.
    src = _make(tmp_path / "cuts.mkv", [picture(1056, 288, "25", 40)],
                "[0]crop=352:288:x=mod(n*3+211*floor((n+12)/25)\\,700):y=0,split[a][b];"
                "[b]trim=start_frame=1,setpts=PTS-STARTPTS[next];"
                "[a][next]blend=all_expr='if(eq(mod(N\\,25)\\,12)*mod(Y\\,2)\\,B\\,A)',"
                "setfield=prog", _lossless("yuv420p"), complex_graph=True, seconds=40)
    ok, _client, inbox = _run(tmp_path, src, x265_crf=8)
    scan = _contract(inbox)["scan"]
    v = scan["verified"]
    assert ok and (scan["found"], scan["done"], scan["filter"]) == ("mixed", "none", None), scan
    assert (v["ok"], v["why"], v["sampleFound"]) == (
        False, "woven frames in the title", "progressive"), v
    assert v["combedOut"] >= 20 and v["seen"] == 0
    assert _psnr(_luma(src, 500, 8), _luma(inbox / "prepared.mkv", 500, 8)) > 45


# ------------------------------------------------- whether all of it was read
def test_a_recording_begun_inside_a_group_of_pictures_is_judged(tmp_path: Path) -> None:
    # Its first keyframe is its 36th packet: no picture is made of those
    # ahead of it. A part of it between the windows is in fields.
    whole = _make(
        tmp_path / "whole.mkv", [picture(352, 288, "25", 120), picture(352, 288, "50", 10)],
        "[0]split[a][b];[a]trim=end_frame=1150,setpts=PTS-STARTPTS[head];"
        "[b]trim=start_frame=1400,setpts=PTS-STARTPTS[tail];"
        "[1]tinterlace=mode=interleave_top,setpts=N/25/TB,fps=25[part];"
        "[head][part][tail]concat=n=3:v=1,setfield=prog",
        [*_lossless("yuv420p"), "-x264-params", "keyint=60:min-keyint=60:scenecut=0"],
        complex_graph=True, seconds=120)
    src = _copied(whole, tmp_path / "begun.mkv", bsf="noise=drop='lt(n,25)'")
    ok, _client, inbox = _run(tmp_path, src)
    scan = _contract(inbox)["scan"]
    assert ok and (scan["found"], scan["done"]) == ("mixed", "deinterlaced-frame"), scan
    v = scan["verified"]
    assert (v["why"], v["ok"], v["complete"]) == ("fields in the title", False, False), v


def test_a_transport_stream_is_read_whole(tmp_path: Path) -> None:
    # Its keyframes 10 s apart: a seek lands between two of them, and nothing
    # is decoded before the next one.
    src = _make(tmp_path / "whole.ts", [picture(352, 288, "25", 60)], "setfield=tff",
                ["-c:v", "libx264", "-preset", "ultrafast", "-x264-params",
                 "tff=1:keyint=250:min-keyint=250:scenecut=0"], seconds=60)
    ok, _client, inbox = _run(tmp_path, src)
    scan = _contract(inbox)["scan"]
    assert ok and scan["found"] == "progressive" and 950 <= scan["idet"]["frames"] <= 1000, scan
    v = scan["verified"]
    assert (v["ok"], v["complete"], v["frames"]) == (True, True, 1500), v


@pytest.mark.parametrize("damage", ["hole", "cut"])
def test_a_title_with_a_hole_is_not_read_whole_and_a_cut_one_is_no_title(tmp_path: Path,
                                                                         damage: str) -> None:
    whole = _make(tmp_path / "whole.mkv", [picture(352, 288, "25", 60)], "setfield=tff",
                  ["-c:v", "libx264", "-preset", "ultrafast", "-x264-params",
                   "tff=1:keyint=25:min-keyint=25:scenecut=0"], seconds=60)
    src = tmp_path / "damaged.mkv"
    if damage == "hole":
        _copied(whole, src, bsf="noise=drop='between(n,600,849)'")
    else:
        data = whole.read_bytes()
        src.write_bytes(data[:int(len(data) * 0.95)])
    ok, client, inbox = _run(tmp_path, src)
    if damage == "cut":
        # The file holds less than its header says: nothing is handed over.
        assert not ok and client.steps[-1][0] == "failed"
        assert "the file ends before its end" in str(client.steps[-1][1])
        assert not inbox.exists()
        return
    # 10 s of whole groups of pictures gone from the middle: what is left
    # decodes without a complaint. Its time to 0.1 s: B-frames' first time is
    # not every release's 0.
    assert ok
    scan = _contract(inbox)["scan"]
    v = scan["verified"]
    assert (scan["found"], v["ok"], v["complete"]) == ("unexamined", False, False), scan
    assert v["why"].startswith("not read whole: no picture for 10.04 s at 23.9"), v


# ------------------------------------------------------ more than 8 bits
def test_a_10_bit_film_in_fields_keeps_its_bits(tmp_path: Path) -> None:
    # A film shifted by a field, which fieldmatch would put back at 8 bits.
    src = _make(tmp_path / "film10.mkv", [picture(720, 576, "50", 4)],
                "format=yuv420p10le,framestep=2,fps=50,trim=start_frame=1,setpts=PTS-STARTPTS,"
                "tinterlace=mode=interleave_top,setfield=tff",
                ["-c:v", "libx265", "-preset", "ultrafast", "-crf", "12", "-x265-params",
                 "log-level=error"], extra=["-field_order", "tb"])
    ok, client, inbox = _run(tmp_path, src)
    # Film, or mixed: fieldmatch reads one of so short a clip's windows
    # otherwise in one ffmpeg release than in another.
    assert ok and re.search(r"scan=(film|mixed):pictures:deinterlaced-frame@25/1 ",
                            str(client.steps[-1][1]["details"]))
    scan = _contract(inbox)["scan"]
    assert (scan["filter"], scan["verified"]) == (
        "bwdif=mode=send_frame:parity=tff:deint=all", None)
    fmt = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=pix_fmt", "-of", "default=nk=1:nw=1",
                          str(inbox / "prepared.mkv")], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert fmt == "yuv420p10le"


def test_a_cut_inside_an_open_gop_is_read_completely(tmp_path: Path) -> None:
    # The B-frames ahead of the first keyframe have lost their reference: the
    # decoder leaves them out, and nothing else.
    whole = _make(tmp_path / "whole.mkv", [picture(720, 576, "25", 14)], "setfield=tff",
                  [*MPEG2_FIELDS, "-bf", "2", "-g", "12"], seconds=14)
    src = _copied(whole, tmp_path / "cut.mkv", "-ss", "3.1")
    packets = int(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=nb_read_packets", "-of", "default=nk=1:nw=1", str(src)],
        capture_output=True, text=True, check=True).stdout)
    ok, client, inbox = _run(tmp_path, src)
    assert ok and client.steps[-1][0] == "done"
    scan = _contract(inbox)["scan"]
    assert packets - scan["verified"]["frames"] == 2
    assert (scan["found"], scan["verified"]["ok"], scan["verified"]["complete"]) == (
        "progressive", True, True), scan["verified"]


def test_whole_frames_beside_video_in_one_window_are_never_deinterlaced(
        tmp_path: Path, clips: dict[str, Path]) -> None:
    # 2 s of 25p, then 50i, the video in every window: field-matched, so the
    # 25p part is left whole, whatever the setting.
    ok, client, inbox = _run(tmp_path, clips["mixed"], deinterlace="field")
    assert ok and "scan=mixed:pictures:field-matched@25/1 " in str(
        client.steps[-1][1]["details"])
    _progressive_in_fact(inbox / "prepared.mkv", most=0.12)


@pytest.mark.parametrize("name", ["film_and_60i", "film_85_video_15"])
def test_a_film_with_video_parts_is_field_matched_never_decimated(
        tmp_path: Path, clips: dict[str, Path], name: str) -> None:
    # Field-matched at the source's rate, its video part deinterlaced, never
    # decimated (which would drop its motion and leave it combed), its record
    # a word that keeps the original: also where 85 % of it is film and its
    # cadence covers what idet sees of that.
    ok, client, inbox = _run(tmp_path, clips[name], deinterlace="field")
    assert ok and "scan=mixed:pictures:field-matched@30000/1001 " in str(
        client.steps[-1][1]["details"])
    scan = _contract(inbox)["scan"]
    assert (scan["done"], scan["frameRate"]) == ("field-matched", "30000/1001")
    assert "decimate" not in scan["filter"]
    assert int(_video(inbox / "prepared.mkv")["nb_read_frames"]) == int(
        _video(clips[name])["nb_read_frames"])
    # Frames idet marks only once its last few agree are left at a cut from
    # film to video (its record keeps the original).
    _progressive_in_fact(inbox / "prepared.mkv", most=0.12)


def test_a_telecined_film_whose_held_pictures_read_whole_is_field_matched(
        tmp_path: Path, clips: dict[str, Path]) -> None:
    # Held pictures that idet reads as whole frames, not undetermined (a
    # detailed still): blocks of whole frames with no repeat are no proof of
    # the cadence, so it is field-matched at 29.97, every frame kept. (A held
    # picture idet leaves undetermined keeps the cadence: test_fields.py.)
    ok, client, inbox = _run(tmp_path, clips["telecine_held"])
    assert ok and "scan=film:pictures:field-matched@30000/1001 " in str(
        client.steps[-1][1]["details"])
    out, before = _video(inbox / "prepared.mkv"), _video(clips["telecine_held"])
    assert (out["avg_frame_rate"], out["nb_read_frames"]) == (
        "30000/1001", before["nb_read_frames"])
    _progressive_in_fact(inbox / "prepared.mkv")


def test_a_telecined_film_cut_after_its_pulldown_is_field_matched(
        tmp_path: Path, clips: dict[str, Path]) -> None:
    # Cut at other places of its cadence, decimate would drop a film frame at
    # a cut: field-matched at 29.97 instead, every frame kept, and kept.
    ok, client, inbox = _run(tmp_path, clips["telecine_cuts"])
    assert ok and "scan=film:pictures:field-matched@30000/1001 " in str(
        client.steps[-1][1]["details"])
    out, before = _video(inbox / "prepared.mkv"), _video(clips["telecine_cuts"])
    assert (out["avg_frame_rate"], out["nb_read_frames"]) == (
        "30000/1001", before["nb_read_frames"])
    _progressive_in_fact(inbox / "prepared.mkv")


def test_a_source_marked_progressive_that_holds_fields_is_made_progressive(
        tmp_path: Path, clips: dict[str, Path]) -> None:
    # ffprobe's mark is its first picture's: progressive. Its pictures say
    # fields, in one order, after whole frames: field-matched, recorded so.
    src = clips["progressive_then_50i"]
    assert _video(src)["field_order"] == "progressive"
    ok, client, inbox = _run(tmp_path, src)
    assert ok and "scan=mixed:pictures:field-matched@25/1 " in str(
        client.steps[-1][1]["details"])
    _progressive_in_fact(inbox / "prepared.mkv", most=0.12)


def test_an_examination_that_fails_encodes_the_safe_chain_and_keeps_the_original(
        tmp_path: Path, clips: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    # No window read: an unmarked or any source fails safe, never "none".
    from transcoder import ffmpeg as ff
    from transcoder.decision import FieldsWindow
    monkeypatch.setattr(ff, "_idet_window", lambda *_a, **_k: (FieldsWindow(), "no frame read"))
    ok, client, inbox = _run(tmp_path, clips["hevc_marked"])
    assert ok and client.steps[-1][0] == "done"
    assert "scan=unknown:failed:unexamined@25/1 " in str(client.steps[-1][1]["details"])
    scan = _contract(inbox)["scan"]
    assert (scan["done"], scan["judgedBy"]) == ("unexamined", "failed")
    assert scan["filter"].startswith("fieldmatch=order=tff:combmatch=full,bwdif=")
    assert "decimate" not in scan["filter"]


def test_a_ladder_of_a_source_in_fields(tmp_path: Path, clips: dict[str, Path]) -> None:
    # Every rung of one run is made from the same deinterlaced frames, and
    # keyframes come every segment on each.
    ok, _client, inbox = _run(tmp_path, clips["50i"], "source,360p", deinterlace="field")
    assert ok
    contract = _contract(inbox)
    assert [(v["id"], v["encoder"]) for v in contract["video"]] == [("v0", "libx265"),
                                                                    ("v1", "libx264")]
    assert contract["keyframes"] == "interval"
    for name in ("prepared.mkv", "v1.mkv"):
        assert _video(inbox / name)["avg_frame_rate"] == "50/1"
        _progressive_in_fact(inbox / name)
        keys = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                               "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0",
                               str(inbox / name)], capture_output=True, text=True,
                              check=True).stdout
        assert sorted(round(float(t)) for t, f in (ln.split(",")[:2] for ln in keys.splitlines())
                      if "K" in f) == [0, 2]


def test_the_bounded_field_pictures_read_still_finds_the_flag(clips: dict[str, Path]) -> None:
    # libx265 interlace=tff writes field_seq_flag 1; the read stops after
    # FIELD_PICTURES_READ_SECONDS on every ffmpeg, and still sees it.
    from transcoder import ffmpeg as ff
    assert ff.hevc_field_pictures(clips["hevc_field_pictures"], "0:0") is True
    assert ff.hevc_field_pictures(clips["hevc_marked"], "0:0") is False


def test_hevc_field_pictures_are_copied_and_keep_their_original(tmp_path: Path,
                                                                 clips: dict[str, Path]) -> None:
    # ffmpeg decodes them as frames half as tall at the field rate, the
    # stream marked progressive: copied as before, and the copy's record
    # says it kept the fields (fields-kept), which lets no original go.
    src = clips["hevc_field_pictures"]
    before = _video(src)
    assert (before["height"], before["avg_frame_rate"], before["field_order"]) == (
        288, "50/1", "progressive")
    ok, client, inbox = _run(tmp_path, src)
    assert ok and client.steps[-1][0] == "not_applicable"
    assert "scan=field-pictures:bitstream:fields-kept@50/1 " in str(
        client.steps[-1][1]["details"])
    contract = _contract(inbox)
    [v0] = contract["video"]
    assert (v0["file"], v0["mode"]) == (None, "copy")
    assert {k: contract["scan"][k] for k in ("found", "judgedBy", "done", "filter")} == {
        "found": "field-pictures", "judgedBy": "bitstream", "done": "fields-kept",
        "filter": None}
    # Not examined: its pictures are fields, half as tall, no frame to judge.
    assert contract["scan"]["idet"] is None


# ------------------------------------------------------- every moment, read back
# Made clips whose every moment carries its number (tests/fieldcode.py), long
# enough (48 s) that parts of them lie between the examination's windows. The
# guarantee: a word that says the package lost nothing to its fields
# (SCAN_RELEASES) only for a package with no combing, no moment lost and no
# frame doubled; elsewhere the title is made again, no film frame lost.
CUTS = ",".join(f"film32k{k}:2.5" for k in (0, 3, 1, 4, 2, 0, 2, 4, 1, 3, 0, 1))


@pytest.fixture(scope="module")
def coded(tmp_path_factory) -> dict[str, Path]:
    import fieldcode as fc

    d = tmp_path_factory.mktemp("coded")
    return {
        "film32": fc.make(d / "film32.mkv", "film32:48"),
        "vid50": fc.make(d / "vid50.mkv", "vid50:48", h=576),
        "film32_video_gap": fc.make(d / "gap.mkv", "film32:11.8,vid60:2,film32:34.2"),
        "pal_film_video_gap": fc.make(d / "palgap.mkv", "film25:13,vid50:1.2,film25:33.8",
                                      h=576, mark="tff"),
        "film32_cuts": fc.make(d / "cuts.mkv", CUTS),
        "pal_shifted": fc.make(d / "shifted.mkv", "film25s:30", h=576, mark="bff"),
        "euro": fc.make(d / "euro.mkv", "film24e:30", h=576),
        "vid50_bff_gap": fc.make(d / "bffgap.mkv", "vid50:13,vid50b:1.2,vid50:33.8", h=576,
                                 mark="tff"),
        "vid50_film_gap": fc.make(d / "filmgap.mkv", "vid50:13,film25:1.2,vid50:33.8", h=576),
    }


@pytest.fixture
def lossless(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every rung is written by a lossless encoder, the rest of the command as
    it is: the numbers read back are those the filters handed on. libx265 may
    leave a block of one frame's number as it was in the frame before, at any
    crf, and on several threads not in the same frames twice: a whole frame
    then reads as a doubled or a combed one."""
    monkeypatch.setattr("transcoder.ffmpeg._video_args",
                        lambda *_args, **_kw: ["-c:v", "ffv1", "-pix_fmt", "yuv420p"])


@pytest.mark.usefixtures("lossless")
@pytest.mark.parametrize(("setting", "done", "rate", "why"), [
    # At the field rate every moment of the video is kept, the film shown
    # twice a frame: the package stands, found "mixed".
    ("field", "deinterlaced-field", "50/1", "whole frames at the field rate"),
    # At the frame rate the film would lose half of its lines: made again.
    ("frame", "field-matched", "25/1", "whole frames in the title"),
])
def test_a_film_part_between_the_windows_of_video_is_found(
        tmp_path: Path, coded: dict[str, Path], setting: str, done: str, rate: str,
        why: str) -> None:
    import fieldcode as fc

    ok, client, inbox = _run(tmp_path, coded["vid50_film_gap"], deinterlace=setting)
    assert ok and f"scan=mixed:pictures:{done}@{rate} " in str(client.steps[-1][1]["details"])
    scan = _contract(inbox)["scan"]
    assert (scan["verified"]["ok"], scan["verified"]["why"], scan["verified"]["sampleDone"]) == (
        False, why, f"deinterlaced-{setting}")
    got = fc.compare(fc.read(coded["vid50_film_gap"]), fc.read(inbox / "prepared.mkv"))
    assert (got["whole_lost"], got["back"]) == (0, 0), got


@pytest.mark.usefixtures("lossless")
@pytest.mark.parametrize(("name", "setting", "word"), [
    ("film32", "frame", "inverse-telecine"),
    ("vid50", "field", "deinterlaced-field"),
    ("pal_shifted", "frame", "inverse-telecine"),
])
def test_a_word_that_stands_has_every_moment_once_and_no_combing(
        tmp_path: Path, coded: dict[str, Path], name: str, setting: str, word: str) -> None:
    import fieldcode as fc

    ok, client, inbox = _run(tmp_path, coded[name], deinterlace=setting)
    assert ok
    scan = _contract(inbox)["scan"]
    assert scan["done"] == word and scan["verified"]["ok"], scan
    got = fc.compare(fc.read(coded[name]), fc.read(inbox / "prepared.mkv"))
    # By rule, nothing but the two edge cases: an orphan field of the first
    # or last frame, and the last short cycle's duplicate.
    assert (got["combed"], got["whole_lost"], got["field_lost_inside"], got["repeats_inside"],
            got["back"]) == (0, 0, 0, 0, 0), got


@pytest.mark.usefixtures("lossless")
@pytest.mark.parametrize(("name", "setting"), [
    ("film32_video_gap", "frame"),     # 59.94 video between two windows of a 3:2 film
    ("pal_film_video_gap", "frame"),   # 50i between two windows of a 2:2 film marked tt
    ("film32_cuts", "frame"),          # a 3:2 film cut at every place of its cadence
    ("euro", "frame"),                 # a euro pulldown: a field repeated every 12 frames
    ("vid50_bff_gap", "field"),        # bottom first between two windows of top-first 50i
])
def test_what_the_sample_misses_is_made_again_and_loses_no_film_frame(
        tmp_path: Path, coded: dict[str, Path], name: str, setting: str) -> None:
    import fieldcode as fc

    from transcoder.decision import SCAN_RELEASES

    ok, client, inbox = _run(tmp_path, coded[name], deinterlace=setting)
    assert ok
    scan = _contract(inbox)["scan"]
    assert scan["done"] not in SCAN_RELEASES, scan
    got = fc.compare(fc.read(coded[name]), fc.read(inbox / "prepared.mkv"))
    # Made again where the read-through said otherwise: no film frame lost,
    # nothing stepping back in time.
    assert (got["whole_lost"], got["back"]) == (0, 0), got


# ------------------------------------------------- closed captions, pair by pair
# Made clips whose every picture carries closed captions numbered pair by pair
# (tests/fieldcode.py): each chain hands on every valid CEA-608 pair of the
# source once, in order, decimate's dropped frames' among them.
@pytest.fixture(scope="module")
def captioned(tmp_path_factory) -> dict[str, Path]:
    import fieldcode as fc

    d = tmp_path_factory.mktemp("captioned")
    cuts = ",".join(f"film32k{k}:2.5" for k in (0, 3, 1, 4, 2, 0, 2, 4, 1, 3))
    return {
        "film32": fc.make(d / "film32.mkv", "film32:30", captions=True),
        "film32_cuts": fc.make(d / "cuts.mkv", cuts, captions=True),
        "film_video": fc.make(d / "film_video.mkv", "film32:20,vid60:10", captions=True),
        "vid60": fc.make(d / "vid60.mkv", "vid60:20", captions=True),
        "vid50": fc.make(d / "vid50.mkv", "vid50:20", h=576, captions=True),
    }


@pytest.mark.parametrize(("name", "setting", "chain"), [
    ("film32", "frame", "inverse-telecine"),       # decimate drops one frame in five
    ("film32_cuts", "frame", None),                # the cadence cut at every place of it
    ("film_video", "frame", "field-matched"),      # fieldmatch, every frame kept
    ("vid60", "frame", "deinterlaced-frame"),
    ("vid60", "field", "deinterlaced-field"),      # bwdif re-times them at 59.94
])
def test_every_caption_pair_is_carried_once_and_in_order(
        tmp_path: Path, captioned: dict[str, Path], name: str, setting: str,
        chain: str | None) -> None:
    import fieldcode as fc

    src = captioned[name]
    ok, _client, inbox = _run(tmp_path, src, deinterlace=setting)
    assert ok
    scan = _contract(inbox)["scan"]
    if chain is not None:
        assert scan["done"] == chain, scan
    pairs = fc.caption_pairs(src)
    assert len(pairs) == 2 * int(_video(src)["nb_read_frames"])
    assert fc.caption_pairs(inbox / "prepared.mkv") == pairs


def test_captions_bwdif_would_hand_on_twice_are_left_out(
        tmp_path: Path, captioned: dict[str, Path]) -> None:
    # 25 frames at the field rate: bwdif's fifo has no table for 50 and
    # would give both fields' frames the frame's captions. None are kept,
    # so the package claims none and its original is kept for them.
    import fieldcode as fc

    src = captioned["vid50"]
    ok, _client, inbox = _run(tmp_path, src, deinterlace="field")
    assert ok
    scan = _contract(inbox)["scan"]
    assert (scan["done"], scan["frameRate"]) == ("deinterlaced-field", "50/1")
    assert fc.caption_pairs(src) and fc.caption_pairs(inbox / "prepared.mkv") == []
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=closed_captions", "-of", "csv=p=0",
                            str(inbox / "prepared.mkv")], capture_output=True, text=True,
                           check=True).stdout.strip()
    assert probe in ("0", "")   # ffprobe 9.0 leaves the field out where 7.1 says 0
