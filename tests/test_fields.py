"""Sources that may hold fields: the verdict on what idet says of a sample as
it is and after fieldmatch, the plan, the command and the record (no ffmpeg
run; tests/test_fields_real.py runs made clips).

The principle: the record (scan.done) says inverse-telecine, progressive or
deinterlaced-field, the words that let an original in fields go, only for a
package with no combing left and no moment of its source dropped; in doubt
it says a word that keeps the original."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from transcoder import ffmpeg as ff
from transcoder.config import Config
from transcoder.decision import (
    CPU_ENCODERS,
    DEFAULT_DEINTERLACE,
    FIELDS_MIN_DETERMINED,
    FIELDS_MIN_FRAMES,
    NVENC_ENCODERS,
    SCAN_DONE,
    SCAN_RELEASES,
    Fields,
    FieldsVerification,
    FieldsWindow,
    LadderError,
    Plan,
    SourceInfo,
    fields_by_mark,
    judge_fields,
    parse_ladder,
    plan_renditions,
    verify_title,
)
from transcoder.ffmpeg import EncodeSettings, TranscodeError, build_encode_command
from transcoder.renditions import build_contract, scan_record
from transcoder.worker import _scan_details

SRC = Path("/media/title.mkv")
INBOX = Path("/packages/_inbox/item")
NTSC = "30000/1001"
WORDS = {"t": "tff", "b": "bff", "p": "progressive", "u": "undetermined"}
REPS = {"n": "neither", "t": "top", "b": "bottom"}


def _w(single: str, repeated: str | None = None, matched: str | None = None,
       matched_bff: str | None = None) -> FieldsWindow:
    """A window in idet's letters: t b p u its single-frame verdicts as the
    frames are, n t b its repeated fields (none when not given), and its
    single-frame verdicts after fieldmatch top field first (`matched`: as the
    frames are when not given: video, which fieldmatch cannot put back) and
    bottom first (as top first when not given). Its sides as its middle."""
    repeated = repeated if repeated is not None else "n" * len(single)
    matched = matched if matched is not None else single
    matched_bff = matched_bff if matched_bff is not None else matched
    said = tuple(WORDS[c] for c in single)
    return FieldsWindow(said, tuple(REPS[c] for c in repeated),
                        {"tff": tuple(WORDS[c] for c in matched),
                         "bff": tuple(WORDS[c] for c in matched_bff)}, side=said)


def _telecine(blocks: int = 40, shift: int = 0) -> FieldsWindow:
    """A window of a 3:2 film: 4 of 5 frames combed, one top and one bottom
    field repeated in every 5 frames, all whole once fieldmatch puts them
    back."""
    single = ("ptttt" * (blocks + 1))[shift:shift + 5 * blocks]
    repeated = ("nntnb" * (blocks + 1))[shift:shift + 5 * blocks]
    return _w(single, repeated, "p" * len(single))


# ------------------------------------------------------------- the verdict
def test_true_interlacing_is_video_in_the_order_its_mark_names() -> None:
    f = judge_fields("tb", [_w("u" + "t" * 199)] * 5)
    assert (f.found, f.by, f.order, f.order_by, f.order_seen) == (
        "fields", "pictures", "tff", "mark", True)
    assert (f.frames, f.tff, f.undetermined, f.residue) == (1000, 995, 5, 1.0)
    assert f.in_fields


def test_idet_overrules_a_mark_that_names_the_other_field_first() -> None:
    f = judge_fields("tb", [_w("b" * 200)] * 5)
    assert (f.found, f.order, f.order_by, f.order_seen) == ("fields", "bff", "pictures", True)


def test_combing_in_both_orders_is_no_verdict_of_fields() -> None:
    # 43 % TFF and 57 % BFF: the finest detail of a whole picture crawling by,
    # or fields of both orders side by side. The pictures can't tell, whatever
    # the mark, and never "progressive": marked as fields it gets the safe
    # chain, else nothing is done to it and its record says so.
    sharp = _w("ttbbbp" * 33 + "pp")
    assert judge_fields("tb", [sharp] * 5).found == "unknown"
    # A few frames elsewhere in one order name none for it.
    few = [_w("t" * 8 + "p" * 192)] * 4 + [_w("ttbbtt" * 5 + "p" * 170)]
    for mark in ("progressive", ""):
        for windows in ([sharp] * 5, few):
            f = judge_fields(mark, windows)
            assert (f.found, f.by, f.order_named) == ("unknown", "pictures", False)


@pytest.mark.parametrize("mark", ["progressive", "", "unknown"])
def test_a_source_marked_progressive_or_not_marked_is_examined_all_the_same(mark: str) -> None:
    # ffprobe's mark is the first picture's: 2 s of 25p, then 50i woven.
    # Its 50 whole frames in the first window would be deinterlaced with the
    # video: mixed. Seen in video throughout, it is video.
    part = _w("p" * 50 + "t" * 150)
    for first, found in ((part, "mixed"), (_w("t" * 200), "fields")):
        f = judge_fields(mark, [first] + [_w("t" * 200)] * 4)
        assert (f.found, f.by, f.order, f.order_by, f.order_seen) == (
            found, "pictures", "tff", "pictures", True)


def test_a_source_marked_progressive_takes_more_to_be_found_in_fields() -> None:
    # 15 % of its frames in fields, in one order (video among whole frames,
    # mixed): a source marked as fields is found so; one marked progressive,
    # or not marked, is not (20 % and 50 frames).
    windows = [_w("t" * 30 + "p" * 170)] * 5
    assert judge_fields("tb", windows).found == "mixed"
    assert judge_fields("progressive", windows).found == "progressive"
    assert judge_fields("", windows).found == "progressive"
    assert judge_fields("progressive", [_w("t" * 45 + "p" * 155)] * 5).found == "mixed"


def test_a_32_pulldown_at_29_97_is_telecine() -> None:
    f = judge_fields("tb", [_telecine()] * 5, NTSC)
    assert (f.found, f.by) == ("telecine", "pictures")
    assert (f.repeated_top, f.repeated_bottom, f.cadence_blocks, f.other_blocks) == (
        200, 200, 200, 0)
    assert (f.residue, f.coverage) == (0.0, 1.0)


def test_the_same_pulldown_at_25_is_film_never_decimated() -> None:
    # Decimated, a 25-frame source would come out at 20.
    assert judge_fields("tb", [_telecine()] * 5, "25/1").found == "film"


def test_cuts_inside_a_window_keep_the_cadence() -> None:
    # A cut every 15 blocks (2.5 s), each moving the cadence by a frame or two.
    def cut_up(shifts: list[int]) -> FieldsWindow:
        parts = [_telecine(15, k) for k in shifts]
        return FieldsWindow(sum((p.single for p in parts), ()),
                            sum((p.repeated for p in parts), ()),
                            {o: sum((p.matched[o] for p in parts), ()) for o in ("tff", "bff")})
    f = judge_fields("tb", [cut_up([0, 3, 1]), cut_up([4, 2, 0]), cut_up([2, 4, 1])] * 2, NTSC)
    assert f.found == "telecine"
    assert f.coverage >= 0.9


def test_held_pictures_count_neither_way() -> None:
    # Half of the film a held picture: no repeat and no combing, blind.
    # idet leaves a held picture's frames undetermined (a still has no
    # combing and nothing to call progressive by).
    held = _w("u" * 200, None, "u" * 200)
    f = judge_fields("tb", [_telecine(), held, _telecine(), held, _telecine()], NTSC)
    assert (f.found, f.blind_blocks, f.coverage) == ("telecine", 80, 1.0)


def test_one_repeat_a_block_on_the_cadence_is_on_it() -> None:
    # A held drawing hides one of the two repeats: the other, at its place,
    # holds the cadence.
    single, repeated = "ptttt" * 40, ("nntnb" + "nntnn" + "nnnnb") * 13 + "nntnb"
    f = judge_fields("tb", [_w(single, repeated, "p" * 200)] * 5, NTSC)
    assert (f.found, f.coverage) == ("telecine", 1.0)


def test_a_window_cut_short_whose_one_pair_is_its_last_block_is_blind() -> None:
    # The last window of a short title: 11 frames, its first block one repeat
    # (blind), its second the window's only pair, nothing after it to confirm
    # it by. Blind, as a window's first block is; one more block after it
    # that does not confirm it, and it is off (a cut).
    from transcoder.decision import _blocks

    single = tuple(WORDS[c] for c in "pttttptttt" + "t")
    assert _blocks(single, tuple(REPS[c] for c in "nnntnbnntnb")) == (0, 0, 2)
    longer = tuple(WORDS[c] for c in "ptttt" * 3)
    assert _blocks(longer, tuple(REPS[c] for c in "nnntn" + "bnntn" + "ntnnb"))[1] == 2
    f = judge_fields("tb", [_telecine()] * 4 + [_w("pttttptttt" + "t", "nnntnbnntnb",
                                                    "p" * 11)], NTSC)
    assert (f.found, f.other_blocks) == ("telecine", 0)


def test_repeats_off_a_cadence_are_no_telecine() -> None:
    # As many repeats as 3:2 makes, at other places in every block.
    drifting = ("tnbnn" + "nbntn" + "nntnb" + "bnntn" + "ntnnb") * 8
    f = judge_fields("tb", [_w("ptttt" * 40, drifting, "p" * 200)] * 5, NTSC)
    assert f.coverage < 0.8
    assert f.found == "film"


def test_a_film_with_a_video_part_over_80_percent_film_is_mixed() -> None:
    # 85 % 3:2 film, 15 % video: its cadence covers what idet sees of the
    # film, but fieldmatch leaves the video combed, in a run: mixed, never
    # decimated.
    video = _w("t" * 150, None, "t" * 150)
    f = judge_fields("tb", [_telecine()] * 4 + [_telecine(10), video], NTSC)
    assert f.coverage >= 0.8
    assert (f.found, f.matched_run) == ("mixed", 150)


def test_orphan_fields_here_and_there_leave_a_film_a_film() -> None:
    # One combed frame after fieldmatch every 40 (a cut's orphan field, grain):
    # 2.5 %, never two in a row.
    window = _telecine()
    matched = tuple("tff" if i % 40 == 7 else v for i, v in enumerate(window.matched["tff"]))
    film = FieldsWindow(window.single, window.repeated, {"tff": matched, "bff": matched})
    f = judge_fields("tb", [film] * 5, NTSC)
    assert (f.found, f.matched_run) == ("telecine", 1)
    assert 0.02 < f.residue < 0.05


def test_a_film_shifted_by_a_field_is_film() -> None:
    # 2:2 PAL shifted by a field: every frame combed, bottom first, whole once
    # matched.
    f = judge_fields("bt", [_w("b" * 200, None, "p" * 200, "p" * 200)] * 5, "25/1")
    assert (f.found, f.order, f.residue) == ("film", "bff", 0.0)


def test_each_window_is_judged_on_its_own() -> None:
    # Video: fieldmatch leaves nearly all of a moving one combed, four of five
    # frames of a slow one.
    video = _w("t" * 200, None, "ttttp" * 40)
    film = _w("t" * 200, None, "p" * 200)
    whole = _w("p" * 200)
    unsure = _w("t" * 200, None, "t" * 20 + "p" * 180)
    assert judge_fields("tb", [video] * 5).found == "fields"
    assert judge_fields("tb", [film] * 5).found == "film"
    # A film's whole windows are its frames, whole already.
    assert judge_fields("tb", [film, whole, film, whole, film]).found == "film"
    # Film and video; a film body in whole frames with credits in fields
    # (deinterlaced whole, every frame of the film would be rebuilt from one
    # field); a window neither film nor video: mixed.
    assert judge_fields("tb", [film] * 4 + [video]).found == "mixed"
    assert judge_fields("tb", [whole] * 4 + [video]).found == "mixed"
    assert judge_fields("tb", [video] * 4 + [unsure]).found == "mixed"
    f = judge_fields("tb", [film, film, video, whole, unsure])
    assert (f.film_windows, f.video_windows, f.whole_windows, f.unsure_windows) == (2, 1, 1, 1)


SLOW = "ttttp" * 40           # a slow video: 80 % of its frames combed, none whole for long


@pytest.mark.parametrize(("single", "repeated", "matched", "side", "found"), [
    pytest.param(SLOW, None, SLOW, SLOW, "fields", id="video"),
    # A film crawling by, 63 % of its frames combed.
    pytest.param("ttttttpupu" * 20, None, "t" * 200, SLOW, "mixed", id="too-few-combed"),
    # Titles in fields over a 3:2 film: fieldmatch puts two of five back.
    pytest.param("t" * 200, None, "tttpp" * 40, SLOW, "mixed", id="too-many-put-back"),
    # 0.4 s of whole frames in 8 s of video.
    pytest.param("t" * 190 + "p" * 10, None, "t" * 200, SLOW, "mixed", id="a-whole-part"),
    pytest.param("t" * 191 + "p" * 9, None, "t" * 200, SLOW, "fields", id="a-shorter-one"),
    # What idet leaves undetermined in it does not break it.
    pytest.param("t" * 180 + "ppppuuuupppp" + "uuuuuupp", None, "t" * 200, SLOW, "mixed",
                 id="a-whole-part-hardly-seen"),
    # Two blocks of a 3:2 film in it; a cut's two repeats are none.
    pytest.param("t" * 200, "n" * 100 + "nntnb" * 2 + "n" * 90, "t" * 200, SLOW, "mixed",
                 id="a-pulldown-part"),
    pytest.param("t" * 200, ("n" * 58 + "tb") * 3 + "n" * 20, "t" * 200, SLOW, "fields",
                 id="cuts"),
    # Titles in fields over a film in whole frames, or in 3:2 (two of five
    # frames combed): it shows at the sides.
    pytest.param("t" * 200, None, "t" * 200, "p" * 200, "mixed", id="titles-over-whole-frames"),
    pytest.param("t" * 200, None, "t" * 200, "pttpp" * 40, "mixed", id="titles-over-a-pulldown"),
])
def test_video_is_what_shows_every_sign_of_it(single: str, repeated: str | None, matched: str,
                                              side: str, found: str) -> None:
    window = replace(_w(single, repeated, matched), side=tuple(WORDS[c] for c in side))
    for mark in ("tb", "progressive"):
        f = judge_fields(mark, [window] * 5, NTSC)
        assert f.found == found
        assert (f.video_windows, f.unsure_windows) == ((5, 0) if found == "fields" else (0, 5))


def test_sides_too_still_to_tell_leave_it_to_the_other_windows() -> None:
    # Video of a studio, only its middle moving: its sides say nothing. Titles in
    # fields rolling over a held picture look the same, so one window at least
    # must show video at its sides.
    video = _w("t" * 200)
    still = replace(video, side=tuple(WORDS[c] for c in "u" * 101 + "p" * 99))
    f = judge_fields("tb", [still] * 4 + [video])
    assert (f.found, f.video_windows) == ("fields", 5)
    f = judge_fields("tb", [still] * 5)
    assert (f.found, f.video_windows) == ("mixed", 5)


def test_whole_frames_fieldmatch_leaves_combed_are_not_surely_whole() -> None:
    # Video near black: too faint to read combed as it is, but fieldmatch weaves
    # fields of two moments of it. Whole frames stay whole through it.
    faint = _w("p" * 200, None, "t" * 20 + "p" * 180)
    assert judge_fields("tb", [faint] * 5).found == "mixed"
    # Without a mark of fields it is left as it is, and not called progressive.
    f = judge_fields("progressive", [faint] * 5)
    assert (f.found, f.left_combed) == ("progressive", True)
    assert judge_fields("tb", [_w("p" * 200, None, "t" * 9 + "p" * 191)] * 5).found == "progressive"


def test_a_film_fieldmatch_could_not_put_back_is_never_video() -> None:
    # Grain over a soft telecined picture: fieldmatch leaves it combed, but
    # its repeats keep a 3:2 cadence: mixed, field-matched, kept.
    grainy = _w("ptttt" * 40, "nntnb" * 40, "tp" * 100)
    assert judge_fields("tb", [grainy] * 5, NTSC).found == "mixed"


def test_whole_frames_marked_as_fields_are_progressive() -> None:
    f = judge_fields("tb", [_w("u" + "p" * 199)] * 5)
    assert (f.found, f.by) == ("progressive", "pictures")
    assert not f.in_fields


def test_the_share_and_the_least_number_of_frames_in_fields() -> None:
    n = FIELDS_MIN_FRAMES
    assert judge_fields("tb", [_w("t" * n + "p" * (100 - n))]).found == "mixed"
    assert judge_fields("tb", [_w("t" * (n - 1) + "p" * (101 - n))]).found == "progressive"
    assert judge_fields("tb", [_w("t" * 49 + "p" * 951)]).found == "progressive"
    assert judge_fields("tb", [_w("t" * 50 + "p" * 950)]).found == "mixed"


def test_a_still_can_not_tell() -> None:
    few = FIELDS_MIN_DETERMINED - 1
    windows = [_w("u" * 200)] * 4 + [_w("t" * few + "u" * (200 - few))]
    # Whatever the mark: the pictures can't tell, the safe chain, unexamined.
    for mark in ("tb", "", "progressive"):
        f = judge_fields(mark, windows)
        assert (f.found, f.by) == ("unknown", "mark")


@pytest.mark.parametrize("mark", ["", "tb", "progressive"])
def test_an_examination_that_read_nothing_fails_safe(mark: str) -> None:
    f = judge_fields(mark, [FieldsWindow()] * 5)
    assert (f.found, f.by, f.frames) == ("unknown", "failed", 0)
    # Made over only in an order the mark names.
    assert f.may_hold_fields
    assert f.in_fields == (mark == "tb")


@pytest.mark.parametrize(("mark", "found", "order"), [
    ("tt", "unknown", "tff"), ("tb", "unknown", "tff"), ("bb", "unknown", "bff"),
    ("bt", "unknown", "bff"), ("progressive", "progressive", "tff"), ("", "progressive", "tff"),
    ("TB", "unknown", "tff"),
])
def test_the_mark_alone(mark: str, found: str, order: str) -> None:
    # A source marked as fields that nothing examined may hold anything.
    f = fields_by_mark(mark)
    assert (f.found, f.by, f.order) == (found, "mark", order)


# Sources whose field order nothing names: unmarked (or marked progressive),
# and idet sees no order in them.
NO_ORDER = [
    pytest.param("", [FieldsWindow()], "unknown", "unexamined", id="failed"),
    pytest.param("progressive", [_w("u" * 200)] * 5, "unknown", "unexamined", id="still"),
    pytest.param("", [_w("t" * 200)] * 2 + [_w("b" * 200)] * 2, "fields", "fields-left",
                 id="both-orders"),
    pytest.param("progressive", [_w("t" * 200, matched="p" * 200)] * 2
                 + [_w("b" * 200, matched="p" * 200)] * 2, "film", "fields-left",
                 id="film-both-orders"),
]


@pytest.mark.parametrize(("mark", "windows", "found", "done"), NO_ORDER)
@pytest.mark.parametrize("codec", ["h264", "mpeg2video"])
def test_a_field_order_nothing_names_is_never_guessed(
    mark: str, windows: list[FieldsWindow], found: str, done: str, codec: str,
) -> None:
    fields = judge_fields(mark, windows)
    assert (fields.found, fields.order_named) == (found, False)
    probe = _probe(codec, 720, 576, field_order=mark)
    plan = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS, fields=fields,
                           deinterlace="field")
    # As a source without fields would be: nothing that takes an order is
    # run, and none is recorded.
    plain = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS)
    assert [r.mode for r in plan.rungs] == [r.mode for r in plain.rungs]
    assert ff.fields_chain(plan) is None
    assert not plan.needs_verification
    assert (plan.scan_done, plan.frame_rate) == (done, "25/1")
    record = scan_record(plan)
    assert (record["order"], record["orderBy"], record["filter"]) == (None, None, None)
    assert record["found"] == found


def test_a_remake_takes_the_order_the_whole_title_names_and_never_guesses_one() -> None:
    # The sample saw whole frames and named no order; fields lie elsewhere.
    whole = judge_fields("", [_w("p" * 200)] * 5)
    assert (whole.found, whole.order_named) == ("progressive", False)
    plan = plan_renditions(_probe("mpeg2video", 720, 576, field_order=""), parse_ladder(""),
                           CPU_ENCODERS, fields=whole)

    def read(raw: str) -> Plan:
        full = [{"t": "tff", "b": "bff", "p": "progressive"}[c] for c in raw]
        return replace(plan, verification=verify_title(plan, full, [], None, None))

    one_order = read("p" * 200 + "b" * 200)
    assert one_order.verification.order == "bff"
    assert one_order.remade_done == "deinterlaced-frame"
    both_orders = read("p" * 200 + "t" * 200 + "b" * 200)
    assert both_orders.verification.order == ""
    assert (both_orders.verification.ok, both_orders.remade_done) == (False, None)
    assert both_orders.found_word == "mixed"


# ------------------------------------------------------------ examined
def _probe(codec: str, w: int, h: int, rate: str = "25/1", **video: object) -> dict:
    v = {"codec_name": codec, "width": w, "height": h, "pix_fmt": "yuv420p",
         "avg_frame_rate": rate, "profile": {"hevc": "Main", "h264": "High"}.get(codec, ""),
         **video}
    return {"video": v, "video_index": 0, "audio": [], "subtitles": [], "duration_ms": 60_000}


@pytest.mark.parametrize(("codec", "field_order", "height", "examined"), [
    ("mpeg2video", "tt", 576, True), ("h264", "progressive", 1080, True),
    ("hevc", "progressive", 1080, True), ("vp9", "", 576, True), ("av1", "", 1080, True),
    ("hevc", "progressive", 1088, True), ("hevc", "progressive", 1440, False),
    ("hevc", "progressive", 2160, False),
    # No format in fields is as tall: the mark is the container's mistake, as
    # good as always, and the pictures say so.
    ("h264", "tt", 2160, True), ("hevc", "tb", 2160, True),
])
def test_which_sources_are_examined(codec: str, field_order: str, height: int,
                                    examined: bool) -> None:
    src = SourceInfo.from_probe(_probe(codec, 1920, height, field_order=field_order))
    assert src.fields_examined() is examined


def test_dolby_vision_is_not_examined_but_where_it_is_marked_as_fields() -> None:
    # No Dolby Vision profile is interlaced: only a mark says otherwise, the
    # stream's or a stored record's.
    record = {"side_data_type": "DOVI configuration record", "dv_profile": 7,
              "dv_bl_signal_compatibility_id": 6}
    src = SourceInfo.from_probe(_probe("hevc", 1920, 1080, side_data_list=[record]))
    assert not src.fields_examined() and not src.fields_examined("progressive")
    assert src.fields_examined("tb")
    marked = SourceInfo.from_probe(_probe("hevc", 1920, 1080, side_data_list=[record],
                                          field_order="tt"))
    assert marked.fields_examined() and not marked.may_be_in_fields
    assert not SourceInfo.from_probe(_probe("hevc", 1920, 1080, codec_tag_string="dvh1")
                                     ).fields_examined()


# ---------------------------------------------------------------- the plan
FIELDS = Fields(found="fields", by="pictures", mark="tb", order="tff", order_by="mark",
                order_seen=True, frames=1000, tff=990, undetermined=10, matched_combed=990,
                matched_determined=990)
FILM_22 = Fields(found="film", by="pictures", mark="bt", order="bff", order_by="mark",
                 order_seen=True, frames=1000, bff=1000, matched_determined=1000)
TELECINE = Fields(found="telecine", by="pictures", mark="tb", order="tff", order_by="mark",
                  order_seen=True, frames=1000, tff=800, progressive=200, repeated_top=200,
                  repeated_bottom=200, matched_determined=1000, cadence_blocks=200)
MIXED = Fields(found="mixed", by="pictures", mark="tb", order="tff", order_by="mark",
               order_seen=True, frames=1000, tff=850, progressive=150, matched_combed=150,
               matched_determined=1000, matched_run=150)
AS_FOUND = Fields(found="progressive", by="pictures", mark="tb", order="tff", order_by="mark",
                  frames=1000, progressive=990, undetermined=10)
UNMARKED = Fields(found="progressive", by="pictures", mark="", frames=1000, progressive=1000)


def test_an_hevc_source_in_fields_is_encoded_never_copied() -> None:
    probe = _probe("hevc", 1920, 1080, field_order="tb")
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=FIELDS)
    [rung] = plan.rungs
    assert (rung.mode, rung.encoder, rung.reason) == ("encode", "hevc_nvenc",
                                                       "hevc_not_copyable:fields")
    assert rung.maxrate_bps == 8_000_000
    assert (plan.made_progressive, plan.scan_done, plan.frame_rate) == (
        "deinterlaced", "deinterlaced-frame", "25/1")
    field = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=FIELDS,
                            deinterlace="field")
    assert (field.scan_done, field.frame_rate, field.fps) == ("deinterlaced-field", "50/1", 50.0)


def test_a_source_marked_as_fields_nothing_examined_gets_the_safe_chain() -> None:
    plan = plan_renditions(_probe("hevc", 1920, 1080, field_order="tb"), parse_ladder(""),
                           NVENC_ENCODERS, deinterlace="field")
    [rung] = plan.rungs
    assert (rung.mode, rung.reason) == ("encode", "hevc_not_copyable:unknown")
    assert (plan.made_progressive, plan.scan_done, plan.frame_rate) == (
        "field_matched", "unexamined", "25/1")
    assert ff.fields_chain(plan) == (
        "fieldmatch=order=tff:combmatch=full,"
        "bwdif=mode=send_frame:parity=tff:deint=interlaced,copy,idet=intl_thres=1.25,"
        "bwdif=mode=send_frame:parity=tff:deint=interlaced")


def test_the_field_rate_is_taken_only_in_an_order_idet_saw() -> None:
    # The mark alone named the order: a field-rate deinterlace in a wrong one
    # costs 7.5 dB, so the frame rate, and its keeping word.
    unseen = Fields(**{**FIELDS.__dict__, "order_seen": False, "order_by": "mark"})
    plan = plan_renditions(_probe("mpeg2video", 720, 576, field_order="tb"), parse_ladder(""),
                           CPU_ENCODERS, fields=unseen, deinterlace="field")
    assert (plan.deinterlace_rate, plan.scan_done, plan.frame_rate) == (
        "frame", "deinterlaced-frame", "25/1")
    assert ff.fields_chain(plan) == "bwdif=mode=send_frame:parity=tff:deint=all"


def test_hevc_field_pictures_are_copied_and_keep_their_fields() -> None:
    probe = _probe("hevc", 1920, 540, "50/1", field_order="progressive")
    pictures = Fields(found="field_pictures", by="bitstream", mark="progressive")
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=pictures)
    [rung] = plan.rungs
    assert (rung.mode, rung.reason) == ("copy", "source_already_hevc:hevc")
    assert (plan.made_progressive, plan.scan_done, plan.frame_rate) == (
        "fields_kept", "fields-kept", "50/1")
    assert ff.fields_chain(plan) is None
    assert plan.scan_done not in SCAN_RELEASES


def test_whole_frames_marked_as_fields_are_copied_as_today() -> None:
    probe = _probe("hevc", 1920, 1080, field_order="tb")
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=AS_FOUND)
    [rung] = plan.rungs
    assert (rung.mode, rung.reason) == ("copy", "source_already_hevc:hevc")
    assert plan.all_copy and plan.made_progressive == "as_found"
    assert plan.scan_done == "progressive"


@pytest.mark.parametrize("fields", [FIELDS, FILM_22, TELECINE, MIXED,
                                    fields_by_mark("tt"), judge_fields("tb", [FieldsWindow()])])
def test_a_source_that_may_hold_fields_is_never_passed_through(fields: Fields) -> None:
    probe = _probe("h264", 1920, 1080, field_order=fields.mark or "progressive")
    [rung] = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS, fields=fields).rungs
    assert (rung.codec, rung.mode, rung.encoder) == ("hevc", "encode", "libx265")
    assert rung.reason == f"h264_not_copyable:{fields.found}"


def test_progressive_h264_still_passes_through_on_a_cpu_host() -> None:
    probe = _probe("h264", 1920, 1080, field_order="progressive")
    progressive = Fields(found="progressive", by="pictures", mark="progressive", frames=1000,
                         progressive=1000)
    [rung] = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS, fields=progressive).rungs
    assert (rung.mode, rung.reason) == ("copy", "cpu_passthrough_h264")


@pytest.mark.parametrize(("rate", "fields", "deinterlace", "out", "done"), [
    ("25/1", FIELDS, "field", "50/1", "deinterlaced-field"),
    ("30000/1001", FIELDS, "field", "60000/1001", "deinterlaced-field"),
    ("25/1", FIELDS, "frame", "25/1", "deinterlaced-frame"),
    ("30000/1001", TELECINE, "field", "24000/1001", "inverse-telecine"),
    ("25/1", FILM_22, "field", "25/1", "inverse-telecine"),
    ("30000/1001", FILM_22, "field", "30000/1001", "field-matched"),
    ("30000/1001", MIXED, "field", "30000/1001", "field-matched"),
    ("25/1", AS_FOUND, "field", "25/1", "progressive"),
])
def test_the_encoded_frame_rate_and_the_word(rate: str, fields: Fields, deinterlace: str,
                                             out: str, done: str) -> None:
    probe = _probe("mpeg2video", 720, 576, rate, field_order=fields.mark)
    plan = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS, fields=fields,
                           deinterlace=deinterlace)
    assert (plan.frame_rate, plan.scan_done) == (out, done)


def test_video_whose_motion_idet_barely_sees_is_not_released_as_film() -> None:
    # A slow object over a still: fieldmatch makes it look whole, every second
    # moment gone. Its sample mostly undetermined, its film keeps its original.
    slow = Fields(found="film", by="pictures", mark="tb", order="tff", order_by="mark",
                  order_seen=True, frames=1000, tff=220, undetermined=780,
                  matched_determined=700)
    plan = plan_renditions(_probe("mpeg2video", 720, 576, field_order="tb"), parse_ladder(""),
                           CPU_ENCODERS, fields=slow)
    assert plan.scan_done == "field-matched"


def test_the_rate_is_one_of_two() -> None:
    with pytest.raises(LadderError, match="deinterlace must be one of field, frame"):
        plan_renditions(_probe("mpeg2video", 720, 576), parse_ladder(""), CPU_ENCODERS,
                        deinterlace="double")


# -------------------------------------------------------------- the command
def _cmd(probe: dict, ladder: str, fields: Fields | None, encoders=NVENC_ENCODERS,
         deinterlace: str = "field", decoder: str = "cpu"):
    settings = EncodeSettings(ladder=tuple(parse_ladder(ladder)), encoders=encoders,
                              deinterlace=deinterlace)
    plan = plan_renditions(probe, list(settings.ladder), encoders, fields=fields,
                           deinterlace=deinterlace)
    args, outputs = build_encode_command(SRC, INBOX, plan, settings, probe_subtitles=[],
                                         video_index=0, decoder=decoder)
    return plan, args, outputs


def _after(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_the_nvenc_command_deinterlaces_at_the_field_rate_first() -> None:
    plan, args, _ = _cmd(_probe("h264", 1920, 1080, field_order="tb"), "", FIELDS)
    # 25 frames: no rate bwdif re-times captions at, so none are kept twice.
    assert _after(args, "-filter_complex") == (
        "[0:0]bwdif=mode=send_field:parity=tff:deint=all,sidedata=mode=delete:type=A53_CC,"
        "format=yuv420p[ov0]")
    assert "-hwaccel" not in args
    assert _after(args, "-c:v") == "hevc_nvenc"
    assert _after(args, "-g") == "300"
    assert _after(args, "-force_key_frames") == "expr:gte(t,n_forced*6)"


def test_the_frame_rate_setting_names_send_frame() -> None:
    bff = Fields(**{**FIELDS.__dict__, "mark": "bt", "order": "bff"})
    _, args, _ = _cmd(_probe("mpeg2video", 720, 576, field_order="bt"), "", bff,
                      deinterlace="frame")
    assert _after(args, "-filter_complex").startswith(
        "[0:0]bwdif=mode=send_frame:parity=bff:deint=all,")
    assert _after(args, "-g") == "150"


def test_a_ladder_splits_after_the_deinterlace() -> None:
    _, args, outputs = _cmd(_probe("mpeg2video", 720, 576, field_order="tb"), "source,360p",
                            FIELDS, encoders=CPU_ENCODERS)
    graph = _after(args, "-filter_complex")
    assert graph.startswith("[0:0]bwdif=mode=send_field:parity=tff:deint=all,"
                            "sidedata=mode=delete:type=A53_CC,split=2[bv0][bv1];")
    assert "[bv1]scale=450:360,setsar=1,format=yuv420p[ov1]" in graph
    assert [o.rung.encoder for o in outputs] == ["libx265", "libx264"]


def test_a_telecined_film_is_field_matched_and_decimated() -> None:
    _, args, _ = _cmd(_probe("mpeg2video", 720, 480, NTSC, field_order="tb"), "",
                      TELECINE, encoders=CPU_ENCODERS)
    # Ahead of decimate, which numbers by count, the frames are put on the
    # grid of their own rate by their times, a gap held. decimate's frames
    # lose their captions; every frame's go ahead of the film frame at four
    # fifths of its number, and fps keeps them for it; on a timeline from 0,
    # put back at the source's first picture.
    rate = "24000/1001"
    assert _after(args, "-filter_complex") == (
        "[0:0]fieldmatch=order=tff:combmatch=full,"
        "bwdif=mode=send_frame:parity=tff:deint=interlaced,copy,idet=intl_thres=1.25,"
        "bwdif=mode=send_frame:parity=tff:deint=interlaced,settb=AVTB,"
        "setpts='(st(1,if(N,ld(1),min(0.000000,PTS*TB)))*0"
        "+st(0,if(N*lte(abs((PTS*TB-ld(1))*30000/1001-ld(0)-1),0.75),ld(0)+1,"
        "round((PTS*TB-ld(1))*30000/1001))))/(30000/1001)/TB',"
        "fps=30000/1001:start_time=0,settb=AVTB[fitm];"
        "[fitm]split=2[ccc][ccp];"
        "[ccp]decimate=dupthresh=4,sidedata=mode=delete:type=A53_CC,tpad=stop=1:stop_mode=clone,"
        f"setpts=round(N/({rate})/TB)[ccd];"
        f"[ccc]setpts=round((ceil(N*4/5)-0.1)/({rate})/TB)[cck];"
        f"[cck][ccd]interleave,fps={rate},settb=AVTB,setpts=PTS+0[fout];"
        "[fout]format=yuv420p[ov0]")
    assert _after(args, "-g") == "144"


@pytest.mark.parametrize(("rate", "stream_rate", "left_out"), [
    ("30000/1001", "30000/1001", False), ("30/1", "30/1", False), ("25/1", "25/1", True),
    ("30000/1001", "60000/1001", True), ("2997/100", "2997/100", True)])
def test_captions_at_the_field_rate_only_where_bwdif_re_times_them(
        rate: str, stream_rate: str, left_out: bool) -> None:
    # Elsewhere its fifo hands a frame's captions on with both fields'
    # frames, each pair twice: left out, the package carries none.
    plan = plan_renditions(_probe("mpeg2video", 720, 480, rate, field_order="tb",
                                  r_frame_rate=stream_rate),
                           parse_ladder(""), CPU_ENCODERS, fields=FIELDS, deinterlace="field")
    assert ff.captions_at_field_rate(plan) is not left_out
    assert ff.fields_chain(plan).endswith(",sidedata=mode=delete:type=A53_CC") is left_out
    frame = plan_renditions(_probe("mpeg2video", 720, 480, rate, field_order="tb"),
                            parse_ladder(""), CPU_ENCODERS, fields=FIELDS, deinterlace="frame")
    assert "sidedata" not in ff.fields_chain(frame)


@pytest.mark.parametrize(("rate", "film"), [
    ("30000/1001", "24000/1001"), ("2997/100", "24000/1001"), ("30/1", "24/1"),
    ("7180812/239593", "24000/1001")])
def test_an_inverse_telecine_is_at_the_film_rate_the_caption_fifo_knows(rate: str,
                                                                        film: str) -> None:
    plan = plan_renditions(_probe("mpeg2video", 720, 480, rate, field_order="tb"),
                           parse_ladder(""), CPU_ENCODERS, fields=TELECINE)
    assert (plan.made_progressive, plan.frame_rate) == ("inverse_telecine", film)
    assert ff.fields_graph(plan, "0:0", "fout")[-1] == (
        f"[cck][ccd]interleave,fps={film},settb=AVTB,setpts=PTS+0[fout]")


@pytest.mark.parametrize("fields", [FILM_22, MIXED])
def test_film_at_its_rate_and_mixed_are_field_matched_without_decimate(fields: Fields) -> None:
    _, args, _ = _cmd(_probe("mpeg2video", 720, 576, field_order=fields.mark), "", fields,
                      encoders=CPU_ENCODERS)
    graph = _after(args, "-filter_complex")
    o = fields.order
    assert graph == (f"[0:0]fieldmatch=order={o}:combmatch=full,"
                     f"bwdif=mode=send_frame:parity={o}:deint=interlaced,copy,idet=intl_thres=1.25,"
                     f"bwdif=mode=send_frame:parity={o}:deint=interlaced,format=yuv420p[ov0]")
    assert "decimate" not in graph and "parity=auto" not in graph


@pytest.mark.parametrize(("fields", "rate", "own"), [
    (FIELDS, "25/1", ["out"]), (TELECINE, NTSC, ["matched", "kept", "mafd", "out"]),
])
def test_the_source_is_read_through_beside_the_encodes_own_graph(
        tmp_path: Path, fields: Fields, rate: str, own: list[str]) -> None:
    # What is read of the source as it is decoded has a graph, so a thread, of
    # its own; what is read of the frames the chain makes stays in the chain's.
    plan = plan_renditions(_probe("mpeg2video", 720, 576, rate, field_order="tb"),
                           parse_ladder(""), CPU_ENCODERS, fields=fields, deinterlace="field")
    args, _ = build_encode_command(SRC, INBOX, plan, EncodeSettings(encoders=CPU_ENCODERS),
                                   probe_subtitles=[], video_index=0, verify_dir=tmp_path)
    graph, beside = (args[i + 1] for i, a in enumerate(args) if a == "-filter_complex")
    assert beside == f"[0:0]{ff.FIELDS_CROP},{ff.idet_reading(tmp_path / 'raw.txt')}[vck_raw]"
    assert re.findall(r"\[vck_(\w+)\]", graph) == own
    assert graph.count("[0:0]") == 1 and "raw.txt" not in graph
    # Every one of them runs, to a null output.
    labels = [f"[vck_{k}]" for k in (*own, "raw")]
    assert [args[i + 1] for i, a in enumerate(args) if a == "-map"][-len(labels):] == labels


@pytest.mark.parametrize("fields", [AS_FOUND, UNMARKED])
def test_whole_frames_marked_as_fields_or_not_marked_are_encoded_marked_progressive(
        fields: Fields) -> None:
    _, args, _ = _cmd(_probe("mpeg2video", 720, 576, field_order=fields.mark), "", fields,
                      encoders=CPU_ENCODERS)
    assert _after(args, "-filter_complex") == "[0:0]setfield=prog,format=yuv420p[ov0]"
    assert "bwdif" not in " ".join(args)


def test_a_progressive_source_has_no_fields_filter() -> None:
    progressive = Fields(found="progressive", by="pictures", mark="progressive", frames=1000,
                         progressive=1000)
    _, args, _ = _cmd(_probe("mpeg2video", 720, 576, field_order="progressive"), "",
                      progressive, encoders=CPU_ENCODERS)
    assert "-filter_complex" not in args


def test_a_source_that_may_hold_fields_is_never_decoded_on_the_gpu() -> None:
    probe = _probe("h264", 1920, 1080, field_order="")
    settings = EncodeSettings(ladder=tuple(parse_ladder("")), encoders=NVENC_ENCODERS,
                              decoder="cuda")
    unmarked = Fields(**{**FIELDS.__dict__, "mark": "", "order_by": "pictures"})
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=unmarked)
    assert plan.source.cuda_decode_blocker is None
    assert ff.cuda_decode_blocker(plan, settings) == "interlaced"
    with pytest.raises(TranscodeError, match="interlaced"):
        build_encode_command(SRC, INBOX, plan, settings, probe_subtitles=[], video_index=0,
                             decoder="cuda")
    for fields, why in ((TELECINE, "telecine"), (MIXED, "field_matched"), (UNMARKED, None)):
        p = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS,
                            fields=Fields(**{**fields.__dict__, "mark": ""}))
        assert ff.cuda_decode_blocker(p, settings) == why
    marked = plan_renditions(_probe("h264", 1920, 1080, field_order="tt"), parse_ladder(""),
                             NVENC_ENCODERS, fields=FIELDS)
    assert ff.cuda_decode_blocker(marked, settings) == "interlaced"


# --------------------------------------------------------------- the record
def test_the_record_says_what_was_done() -> None:
    plan = plan_renditions(_probe("mpeg2video", 720, 576, field_order="tb"), parse_ladder(""),
                           CPU_ENCODERS, fields=FIELDS)
    assert scan_record(plan) == {
        "found": "fields", "judgedBy": "pictures", "fieldOrder": "tb",
        "done": "deinterlaced-frame", "order": "tff", "orderBy": "mark", "orderSeen": True,
        "frameRate": "25/1", "filter": "bwdif=mode=send_frame:parity=tff:deint=all",
        "idet": {"frames": 1000, "tff": 990, "bff": 0, "progressive": 0, "undetermined": 10,
                 "repeatedTop": 0, "repeatedBottom": 0, "matchedCombed": 990,
                 "matchedDetermined": 990, "matchedRun": 0, "cadenceBlocks": 0,
                 "otherBlocks": 0, "blindBlocks": 0,
                 "windows": {"film": 0, "video": 0, "whole": 0, "unsure": 0, "detail": 0}},
        "verified": None,
    }
    contract = build_contract("i", plan, [], CPU_ENCODERS, duration_ms=60_000)
    assert contract["scan"] == scan_record(plan)
    assert contract["version"] == 1
    field = plan_renditions(_probe("mpeg2video", 720, 576, field_order="tb"), parse_ladder(""),
                            CPU_ENCODERS, fields=FIELDS, deinterlace="field")
    rec = scan_record(field)
    assert (rec["done"], rec["frameRate"], rec["filter"]) == (
        "deinterlaced-field", "50/1",
        "bwdif=mode=send_field:parity=tff:deint=all,sidedata=mode=delete:type=A53_CC")


def test_the_record_of_film_mixed_and_whole_frames() -> None:
    tc = plan_renditions(_probe("mpeg2video", 720, 480, NTSC, field_order="tb"),
                         parse_ladder(""), CPU_ENCODERS, fields=TELECINE)
    rec = scan_record(tc)
    assert (rec["found"], rec["done"], rec["frameRate"]) == (
        "telecine", "inverse-telecine", "24000/1001")
    assert rec["filter"].endswith(",decimate=dupthresh=4")
    mixed = scan_record(plan_renditions(_probe("mpeg2video", 720, 480, NTSC, field_order="tb"),
                                        parse_ladder(""), CPU_ENCODERS, fields=MIXED))
    assert (mixed["found"], mixed["done"], mixed["frameRate"]) == (
        "mixed", "field-matched", "30000/1001")
    copied = plan_renditions(_probe("hevc", 1920, 1080, field_order="tb"), parse_ladder(""),
                             NVENC_ENCODERS, fields=AS_FOUND)
    rec = scan_record(copied)
    # Whole frames by the sample's windows alone: not "progressive" until
    # the whole title is read through and bears it out.
    assert (rec["found"], rec["done"], rec["frameRate"], rec["filter"]) == (
        "unexamined", "progressive", "25/1", None)
    read = scan_record(replace(copied, verification=FieldsVerification(ok=True, frames=1500)))
    assert read["found"] == "progressive"
    short = scan_record(replace(copied, verification=FieldsVerification(
        ok=False, why="1200 of 1500 frames read through", frames=1200)))
    assert short["found"] == "unexamined"
    failed = scan_record(plan_renditions(_probe("mpeg4", 720, 576, field_order="tb"),
                                         parse_ladder(""), CPU_ENCODERS,
                                         fields=judge_fields("tb", [FieldsWindow()])))
    assert (failed["found"], failed["judgedBy"], failed["done"], failed["idet"]) == (
        "unknown", "failed", "unexamined", None)
    assert failed["filter"].startswith("fieldmatch=order=tff:")


def test_the_words_of_what_was_done() -> None:
    # No word lets an original go (ADR-0015); three say the package lost
    # nothing to its fields, each borne out by the whole title read through.
    assert SCAN_DONE == ("inverse-telecine", "progressive", "deinterlaced-field",
                         "deinterlaced-frame", "field-matched", "fields-kept", "fields-left",
                         "unexamined", "none")
    assert SCAN_RELEASES == ("inverse-telecine", "progressive", "deinterlaced-field")


def test_the_record_of_a_source_nothing_examined() -> None:
    plan = plan_renditions(_probe("mpeg2video", 720, 576, field_order="progressive"),
                           parse_ladder(""), CPU_ENCODERS)
    rec = scan_record(plan)
    assert (rec["found"], rec["judgedBy"], rec["done"], rec["filter"], rec["idet"]) == (
        "unexamined", "mark", "none", None, None)


def test_the_step_details_say_it() -> None:
    probe = _probe("mpeg2video", 720, 576, field_order="tb")
    cases = [
        (FIELDS, "field", "scan=fields:pictures:deinterlaced-field@50/1 "),
        (FIELDS, "frame", "scan=fields:pictures:deinterlaced-frame@25/1 "),
        (AS_FOUND, "field", "scan=unexamined:pictures:progressive@25/1 "),
        (MIXED, "field", "scan=mixed:pictures:field-matched@25/1 "),
        (FILM_22, "field", "scan=film:pictures:inverse-telecine@25/1 "),
    ]
    for fields, rate, details in cases:
        plan = plan_renditions(probe, parse_ladder(""), CPU_ENCODERS, fields=fields,
                               deinterlace=rate)
        assert _scan_details(plan) == details
    tc = plan_renditions(_probe("mpeg2video", 720, 480, NTSC, field_order="tb"),
                         parse_ladder(""), CPU_ENCODERS, fields=TELECINE)
    assert _scan_details(tc) == "scan=telecine:pictures:inverse-telecine@24000/1001 "
    pictures = plan_renditions(_probe("hevc", 1920, 540, "50/1", field_order="progressive"),
                               parse_ladder(""), NVENC_ENCODERS,
                               fields=Fields(found="field_pictures", by="bitstream",
                                             mark="progressive"))
    assert _scan_details(pictures) == "scan=field-pictures:bitstream:fields-kept@50/1 "
    failed = plan_renditions(_probe("mpeg4", 720, 576, field_order=""), parse_ladder(""),
                             CPU_ENCODERS, fields=judge_fields("", [FieldsWindow()]))
    assert _scan_details(failed) == "scan=unknown:failed:unexamined@25/1 "
    progressive = plan_renditions(_probe("mpeg2video", 720, 576, field_order="progressive"),
                                  parse_ladder(""), CPU_ENCODERS)
    assert _scan_details(progressive) == ""


# ---------------------------------------------------------------- the setting
def _env(monkeypatch: pytest.MonkeyPatch, **env: str) -> Config:
    for key, value in {"KATALOG_API_URL": "http://katalog", "OIDC_TOKEN_URL": "http://t",
                       "OIDC_CLIENT_ID": "c", "OIDC_CLIENT_SECRET": "s", **env}.items():
        monkeypatch.setenv(key, value)
    return Config.from_env()


def test_the_setting_defaults_to_the_frame_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEINTERLACE", raising=False)
    assert DEFAULT_DEINTERLACE == "frame"
    assert _env(monkeypatch).deinterlace == "frame"
    assert _env(monkeypatch, DEINTERLACE="").deinterlace == "frame"
    assert _env(monkeypatch, DEINTERLACE=" Field ").deinterlace == "field"
    assert EncodeSettings().deinterlace == "frame"
    with pytest.raises(RuntimeError, match="DEINTERLACE must be field or frame"):
        _env(monkeypatch, DEINTERLACE="50p")


def test_the_read_through_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("READ_THROUGH", raising=False)
    assert _env(monkeypatch).read_through is True and EncodeSettings().read_through is True
    assert _env(monkeypatch, READ_THROUGH=" Off ").read_through is False
    with pytest.raises(RuntimeError, match="READ_THROUGH must be on or off"):
        _env(monkeypatch, READ_THROUGH="no")


# ------------------------------------------------------- the examination run
FRAME = ("frame:0 pts:0 pts_time:0\nlavfi.idet.repeated.current_frame=neither\n"
         "lavfi.idet.single.current_frame={v}\nlavfi.idet.multiple.current_frame={v}\n")


def _printed(args: list[str]) -> list[str]:
    """The files the filters of a command print to."""
    return [target for i, a in enumerate(args) if a == "-filter_complex"
            for target in re.findall(r"file=([^\[\],;]+)", args[i + 1])]


def _fake_ffmpeg(raw: str, matched: str, runs: list[list[str]], trace: str = ""):
    """subprocess.run as ffmpeg answers the examination: idet's verdict `raw`
    of every frame as it is and `matched` after fieldmatch, written to the
    files the metadata filters name; trace_headers' `trace`."""
    def run(args, **_kw):
        runs.append(args)
        if "-filter_complex" in args:
            for target in _printed(args):
                v = matched if re.search(r"/[tb]ff\.txt", target) else raw
                if target.endswith((ff.IDET_OWN_SUFFIX, ff.IDET_FLIPPED_SUFFIX)):
                    # idet never calls a field order there: combed frames read
                    # undetermined.
                    v = "progressive" if v == "progressive" else "undetermined"
                # Two frames are printed past the 200 the output takes.
                Path(target).write_text(FRAME.format(v=v) * 202)
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 0, "", trace)
    return run


def test_the_examination_reads_five_windows_of_the_middle_of_the_picture(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[list[str]] = []
    monkeypatch.setattr(ff.subprocess, "run", _fake_ffmpeg("tff", "tff", runs))
    probe = _probe("mpeg2video", 720, 576, field_order="tb")
    probe["video_index"] = 3
    f = ff.examine_fields(SRC, probe)
    assert (f.found, f.by, f.frames, f.tff, f.matched_combed) == (
        "fields", "pictures", 1000, 1000, 1000)
    assert [a[a.index("-ss") + 1] for a in runs] == ["6.000", "18.000", "30.000", "42.000",
                                                     "54.000"]
    for a in runs:
        graph = a[a.index("-filter_complex") + 1]
        assert graph.startswith(
            "[0:3]crop=w=trunc(iw*0.8/4)*4:h=trunc(ih*0.7/4)*4:x=trunc(iw*0.1/4)*4"
            # `copy`: idet reads one line size (ffmpeg.FIELDS_CROP).
            ":y=trunc(ih*0.15/4)*4,copy,split=5[raw][tff][bff][side][roll];[raw]idet,")
        # As the field-matched chain has it, or what it leaves is another's.
        for order in ("tff", "bff"):
            matched = ff.FIELDMATCH_CHAIN.format(order=order).partition(",")[0]
            assert f"[{order}]{matched},idet," in graph
        # The strips at the sides of it, side by side.
        assert ("[l]crop=w=trunc(iw*0.15/4)*4:h=ih:x=0:y=0[ls];"
                "[r]crop=w=trunc(iw*0.15/4)*4:h=ih:x=trunc(iw*0.85/4)*4:y=0[rs];"
                "[ls][rs]hstack,idet,") in graph
        # Each read by the frame's own lines too, as it is and upside down.
        assert graph.count(",idet=intl_thres=1000000,metadata=mode=print:key=") == 8
        assert graph.count(",vflip,idet=intl_thres=1000000,") == 4
        # Each beside the one before it, as they are and moved by 2 lines.
        # The picture's own size and depth: nothing scaled.
        [formats] = re.findall(r"\[roll\]format=([^,]+),settb=1/25,split=2\[rnow\]\[rwas\];", graph)
        assert {"yuv420p", "yuv420p10le"} <= set(formats.split("|"))
        assert "[rnow]setpts=N,split=3" in graph and "[rwas]setpts=N+1,split=3" in graph
        for kind, now, was in (("still", 0, 0), ("up", 0, 2), ("down", 2, 0)):
            assert (f"[n{kind}]crop=iw:ih-2:0:{now}[c{kind}];"
                    f"[w{kind}]crop=iw:ih-2:0:{was}[b{kind}];"
                    f"[c{kind}][b{kind}]psnr=shortest=1,") in graph
        assert a.count("-frames:v") == 17 and "-hwaccel" not in a


def test_the_strips_cover_the_height_of_the_picture_and_share_it() -> None:
    # A ticker of a twentieth of the height lies whole in one of them,
    # wherever it runs.
    crops = {}
    for crop in ff.FIELDS_STRIPS.values():
        for h in (480, 576, 720, 1080, 1088):
            said = re.fullmatch(r"crop=w=iw:h=(.+):x=0:y=(.+),copy", crop)
            tall, at = (eval(e, {"ih": h, "trunc": int}) for e in said.groups())
            assert tall % 4 == at % 4 == 0 and 0 <= at <= at + tall <= h
            crops.setdefault(h, []).append((at, at + tall))
    for h, strips in crops.items():
        assert len(strips) == 10 and strips[0][0] == 0 and h - strips[-1][1] < 4
        ticker = 0.05 * h - 8
        assert all(any(a <= at and at + ticker <= b for a, b in strips)
                   for at in range(0, int(h - ticker) - 4))


def test_a_frame_whole_by_its_own_lines_is_no_combed_one(tmp_path: Path) -> None:
    # idet calls a frame TFF where the sums for the two field orders differ by
    # 4 %, by chance in a whole frame that moves: its own lines say whether it
    # is whole, against the smaller sum, which is idet's second one in a frame
    # called TFF and, upside down, in one called BFF.
    reading = tmp_path / "raw.txt"
    line = "lavfi.idet.repeated.current_frame=neither\nlavfi.idet.single.current_frame={}\n"

    def said(suffix: str, letters: str) -> None:
        (tmp_path / f"raw.txt{suffix}").write_text("".join(line.format(WORDS[c]) for c in letters))

    said("", "ttbbup")
    # Not all three readings: nothing is told of any frame.
    assert ff._idet_lines(reading) == ([], [])
    said(".own", "pupuup")
    assert ff._idet_lines(reading) == ([], [])
    said(".flipped", "upupup")
    # A TFF frame whole by its own lines, one not; a BFF frame whose larger
    # sum alone says whole (video, bottom field first), one whole; one idet
    # left undetermined stays so.
    assert ff._idet_lines(reading)[0] == [WORDS[c] for c in "ptbpup"]
    # One that stopped short leaves the reading short.
    said(".own", "pup")
    single, repeated = ff._idet_lines(reading)
    assert (len(single), len(repeated)) == (3, 3)


@pytest.mark.parametrize("order", ["t", "b"])
def test_an_order_that_holds_frame_after_frame_is_no_chance(tmp_path: Path, order: str) -> None:
    # A slow video coded at a low rate: every frame's own lines pass for whole
    # ones, but idet calls one order in all of them. In whole frames chance
    # falls both ways, a few in a row at most.
    n = ff.ORDER_RUN
    assert n < ff.ORDER_RUN_MADE
    other = {"t": "b", "b": "t"}[order]
    line = "lavfi.idet.repeated.current_frame=neither\nlavfi.idet.single.current_frame={}\n"

    def read(first: str, own: str, run: int) -> str:
        for suffix, letters in (("", first), (".own", own), (".flipped", own)):
            (tmp_path / f"raw.txt{suffix}").write_text(
                "".join(line.format(WORDS[c]) for c in letters))
        return "".join({v: k for k, v in WORDS.items()}[v]
                       for v in ff._idet_lines(tmp_path / "raw.txt", run)[0])

    first = order * n + "p" + order * (n - 1) + other * (n - 1) + "u"
    whole = "p" * len(first)
    assert read(first, whole, n) == order * n + "p" * (2 * n - 1) + "u"
    # Made frames (after fieldmatch, an output) take a longer run.
    assert read(first, whole, ff.ORDER_RUN_MADE) == "p" * (len(first) - 1) + "u"
    # A frame combed by its own lines too ends no run and needs none.
    assert read(order * 3, "pup", n) == "p" + order + "p"


def test_a_film_is_found_by_what_fieldmatch_puts_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ff.subprocess, "run", _fake_ffmpeg("bff", "progressive", []))
    f = ff.examine_fields(SRC, _probe("mpeg2video", 720, 576, field_order="bt"))
    assert (f.found, f.order, f.residue) == ("film", "bff", 0.0)


def test_an_examination_without_a_duration_reads_nothing_and_fails_safe(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Without a duration only the start could be read: no verdict on the rest.
    monkeypatch.setattr(ff.subprocess, "run", lambda *a, **k: pytest.fail("read a window"))
    probe = _probe("mpeg2video", 720, 576, field_order="")
    probe["duration_ms"] = 0
    with capture_logs() as logs:
        f = ff.examine_fields(SRC, probe)
    assert (f.found, f.by, f.order) == ("unknown", "failed", "tff")
    assert [e["event"] for e in logs] == ["transcoder.fields.no_duration"]


def test_a_window_short_of_its_frames_before_the_end_fails_the_examination(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # 200 frames are there to be read from 30 s of 60: one read gives 120.
    runs: list[list[str]] = []
    full = _fake_ffmpeg("progressive", "progressive", runs)

    def run(args, **kw):
        result = full(args, **kw)
        if len(runs) in short:
            for target in _printed(args):
                Path(target).write_text(FRAME.format(v="progressive") * 120)
        return result

    monkeypatch.setattr(ff.subprocess, "run", run)
    short = {3, 4}
    f = ff.examine_fields(SRC, _probe("mpeg2video", 720, 576, field_order="tb"))
    assert (f.found, f.by) == ("unknown", "failed")
    # A seek in a transport stream lands between two keyframes, and nothing is
    # decoded before the next one: read once more, from 10 s ahead.
    runs.clear()
    short = {3}
    f = ff.examine_fields(SRC, _probe("mpeg2video", 720, 576, field_order="tb"))
    assert (f.found, f.by, f.frames) == ("progressive", "pictures", 1000)
    assert [a[a.index("-ss") + 1] for a in runs] == [
        "6.000", "18.000", "30.000", "20.000", "42.000", "54.000"]


def test_the_windows_lie_across_the_picture_and_its_end_is_read_to_a_frame_or_two(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # The audio runs 10 s past a 60 s picture (its DURATION tag): the windows
    # start at 10 .. 90 % of the picture's 60 s, and the last, 6 s from its
    # end (150 frames at 25), may read two frames short of what is left.
    starts: list[float] = []

    def window(_path, _vin, start, frames=200):
        starts.append(start)
        left = round((60 - start) * 25)
        return _w("p" * min(frames, left - 2)), None

    monkeypatch.setattr(ff, "_idet_window", window)
    probe = _probe("mpeg2video", 720, 576, field_order="tb")
    probe["duration_ms"] = 70_000
    probe["video"]["tags"] = {"DURATION": "00:01:00.000000000"}
    f = ff.examine_fields(SRC, probe)
    assert starts == pytest.approx([6.0, 18.0, 30.0, 42.0, 54.0])
    assert (f.found, f.by) == ("progressive", "pictures")


def test_an_unreadable_picture_size_fails_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ff.subprocess, "run", lambda *a, **k: pytest.fail("ran ffmpeg"))
    f = ff.examine_fields(SRC, _probe("hevc", 0, 0, field_order="progressive"))
    assert (f.found, f.by) == ("unknown", "failed")


def test_a_source_not_examined_runs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ff.subprocess, "run", lambda *a, **k: pytest.fail("ran ffmpeg"))
    f = ff.examine_fields(SRC, _probe("h264", 3840, 2160, field_order="progressive"))
    assert (f.found, f.by, f.frames) == ("progressive", "mark", 0)


SPS = "[trace_headers @ 0x1] 40          sps_seq_parameter_set_id    1 = 0\n"


@pytest.mark.parametrize(("trace", "raw", "found"), [
    (SPS + "[trace_headers @ 0x1] 265         field_seq_flag      1 = 1\n", "progressive",
     "field_pictures"),
    # Field pictures whatever idet reads of frames half as tall: never made
    # over and released.
    (SPS + "[trace_headers @ 0x1] 265         field_seq_flag      1 = 1\n", "tff",
     "field_pictures"),
    (SPS + "[trace_headers @ 0x1] 259         field_seq_flag      0 = 0\n", "progressive",
     "progressive"),
    # A sequence parameter set without the VUI that carries the flag: not told.
    (SPS, "progressive", "unknown"),
])
def test_hevc_field_pictures_by_their_parameter_sets(monkeypatch: pytest.MonkeyPatch, trace: str,
                                                     raw: str, found: str) -> None:
    # A stream that says field pictures but holds woven frames (idet finds
    # them in fields) is made progressive as any other.
    runs: list[list[str]] = []
    monkeypatch.setattr(ff.subprocess, "run", _fake_ffmpeg(raw, raw, runs, trace))
    f = ff.examine_fields(SRC, _probe("hevc", 720, 576, field_order="progressive"))
    assert f.found == found
    traced = [a for a in runs if "trace_headers" in a]
    assert len(traced) == 1 and traced[0][traced[0].index("-c") + 1] == "copy"


def test_the_field_pictures_read_is_bounded_on_the_input(monkeypatch: pytest.MonkeyPatch) -> None:
    # -frames:v 1 on the output did not stop ffmpeg 7.1 from tracing nearly
    # every packet of a feature-length file: the read is bounded before -i.
    runs: list[list[str]] = []
    monkeypatch.setattr(ff.subprocess, "run", _fake_ffmpeg("progressive", "progressive", runs,
                                                           SPS))
    ff.hevc_field_pictures(SRC, "0:0")
    [args] = runs
    assert args.index("-t") < args.index("-i")
    assert args[args.index("-t") + 1] == str(ff.FIELD_PICTURES_READ_SECONDS)
    assert "-frames:v" not in args


@pytest.mark.parametrize("outcome", ["timeout", "error", "no sps", "no start"])
def test_a_field_pictures_check_that_cannot_tell_fails_safe(
        monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    # A large remux that runs past the time, a run that fails, or one that
    # sees no sequence parameter set is no "not field pictures": the source
    # gets a keeping word whatever its size, and the safe chain where its
    # mark names the order to run it in; where it names none, or is no proof
    # (no format in fields is 2160 lines tall), it is copied.
    def run(args, **_kw):
        if "trace_headers" not in args:
            pytest.fail("examined after an unknown field-pictures check")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(args, ff.FIELD_PICTURES_TIMEOUT)
        if outcome == "no start":
            raise OSError("ffmpeg not found")
        return subprocess.CompletedProcess(args, 1 if outcome == "error" else 0, "",
                                           "" if outcome == "no sps" else SPS)

    monkeypatch.setattr(ff.subprocess, "run", run)
    assert ff.hevc_field_pictures(SRC, "0:0") is None
    for height, taken in ((1080, "encode"), (2160, "copy")):
        for mark, mode in (("tb", taken), ("progressive", "copy")):
            probe = _probe("hevc", 1920, height, field_order=mark)
            with capture_logs() as logs:
                f = ff.examine_fields(SRC, probe)
            assert (f.found, f.by) == ("unknown", "failed")
            assert "transcoder.fields.field_pictures_unknown" in [e["event"] for e in logs]
            plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS, fields=f)
            [rung] = plan.rungs
            assert (rung.mode, plan.scan_done) == (mode, "unexamined")
            chain = ff.fields_chain(plan)
            if mode == "copy":
                assert chain is None
            else:
                assert chain.startswith("fieldmatch=order=tff:combmatch=full,bwdif=")


def test_a_window_that_fails_fails_the_examination_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    # Four windows read whole frames; the fifth times out. What the four say
    # is no verdict on the part the fifth would have read.
    runs: list[list[str]] = []
    whole = _fake_ffmpeg("progressive", "progressive", runs)

    def run(args, **kw):
        if len(runs) == 4:
            runs.append(args)
            raise subprocess.TimeoutExpired(args, ff.FIELDS_WINDOW_TIMEOUT)
        return whole(args, **kw)

    monkeypatch.setattr(ff.subprocess, "run", run)
    f = ff.examine_fields(SRC, _probe("mpeg2video", 720, 576, field_order="tb"))
    assert (f.found, f.by, f.frames) == ("unknown", "failed", 800)
    # A window past the end that exits 0 having read nothing is blind, no
    # failure.
    assert judge_fields("tb", [_w("p" * 200)] * 4 + [FieldsWindow()]).found == "progressive"
    assert judge_fields("tb", [_w("p" * 200)] * 4 + [FieldsWindow(failed=True)]).found == (
        "unknown")


# ------------------------------------------------------------ a copy's record
BOTH_ORDERS = [_w("t" * 200)] * 2 + [_w("b" * 200)] * 3


@pytest.mark.parametrize(("mark", "windows", "scan"), [
    # Fields in both orders and no mark: no order to make it over in, so the
    # copy goes out woven, and says so.
    ("", BOTH_ORDERS, ("fields", "fields-left")),
    ("progressive", BOTH_ORDERS, ("fields", "fields-left")),
    # Fields too few to make a source marked progressive over.
    ("progressive", [_w("p" * 200)] * 4 + [_w("t" * 60 + "p" * 140)], ("mixed", "fields-left")),
    # Nothing told, and nothing read.
    ("", [_w("u" * 200)] * 5, ("unknown", "unexamined")),
    ("", [FieldsWindow(failed=True)], ("unknown", "unexamined")),
    # Whole frames, no mark of fields: as before, no contract.
    ("", [_w("p" * 200)] * 5, None),
    ("progressive", [_w("p" * 200)] * 5, None),
])
def test_a_copy_of_what_is_not_surely_whole_frames_has_a_record(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mark: str, windows: list[FieldsWindow],
        scan: tuple[str, str] | None) -> None:
    from transcoder import worker
    from transcoder.katalog import ClaimedItem

    source = tmp_path / "copy.mkv"
    source.write_bytes(b"\0")
    monkeypatch.setattr(worker, "ffprobe", lambda _p: _probe("hevc", 1920, 1080,
                                                             field_order=mark))
    monkeypatch.setattr(worker, "examine_fields",
                        lambda *_a, **_k: judge_fields(mark, windows, "25/1"))
    monkeypatch.setattr(worker, "run_encode", lambda *_a, **_k: pytest.fail("encoded"))
    steps: list[str] = []

    class Steps:
        def upsert_step(self, _item_id: str, status: str, **_k: object) -> None:
            steps.append(status)

    item = ClaimedItem(id="0f1e2d3c-0000-4000-8000-0000000000f3", type="movie", title="t",
                       year=None, duration_ms=None, path=str(source))
    inbox = tmp_path / "inbox"
    assert worker._process_one(item, Steps(), inbox, EncodeSettings(encoders=NVENC_ENCODERS))
    assert steps[-1] == "not_applicable"
    contract = inbox / "renditions.json"
    assert contract.exists() is (scan is not None)
    if scan is not None:
        record = json.loads(contract.read_text())
        assert [v["file"] for v in record["video"]] == [None]
        assert (record["scan"]["found"], record["scan"]["done"]) == scan


# ------------------------------------------------------------ the stored mark
def test_the_worker_hands_the_stored_field_order_to_the_examination(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from transcoder import worker
    from transcoder.katalog import ClaimedItem

    source = tmp_path / "copy.mp4"
    source.write_bytes(b"\0")
    item = ClaimedItem.from_json({"id": "0f1e2d3c-0000-4000-8000-0000000000f2", "type": "movie",
                                  "title": "t", "path": str(source),
                                  "sourceFieldOrder": " TB "})
    assert item.field_order == "tb"
    assert ClaimedItem.from_json({"id": "i", "type": "movie", "path": "/x"}).field_order is None
    marks: list[str | None] = []

    def examine(_path, _probe, mark=None):
        marks.append(mark)
        return fields_by_mark(mark or "")

    monkeypatch.setattr(worker, "ffprobe", lambda _p: _probe("h264", 1920, 1080,
                                                             field_order="unknown"))
    monkeypatch.setattr(worker, "examine_fields", examine)
    monkeypatch.setattr(worker, "run_encode", lambda *_a, **_k: ([], 0.0))

    class Steps:
        def upsert_step(self, *_a, **_k) -> None:
            pass

    worker._process_one(item, Steps(), tmp_path / "inbox", EncodeSettings(encoders=CPU_ENCODERS))
    assert marks == ["tb"]
