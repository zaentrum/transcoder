"""The read-through of a title: a part of the picture in fields under a moving
one, whether every picture was read, the counts the record leaves out, sources
of more than 8 bits, a full temporary folder and a second encode that fails
(no ffmpeg run; tests/test_fields_real.py runs made clips)."""
from __future__ import annotations

import errno
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from test_fields import SRC, _fake_ffmpeg, _printed
from test_fields_guarantee import WORDS, _packets, _plan, _print, _probe, _telecine, _verified, _w

from transcoder import ffmpeg as ff
from transcoder import worker
from transcoder.decision import (
    CPU_ENCODERS,
    NVENC_ENCODERS,
    FieldsVerification,
    FieldsWindow,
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


def test_an_outputs_packets_are_counted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # ffprobe lists a transport stream's video twice, in its program too.
    said = {"programs": [{"streams": [{"nb_read_packets": "700"}]}],
            "streams": [{"nb_read_packets": "700"}]}
    monkeypatch.setattr(ff.subprocess, "run", lambda args, **_k: subprocess.CompletedProcess(
        args, 0, json.dumps(said), ""))
    assert ff._count_video_packets(Path("x.ts")) == 700
    monkeypatch.setattr(ff.subprocess, "run", lambda args, **_k: subprocess.CompletedProcess(
        args, 1, "", "no such file"))
    assert ff._count_video_packets(Path("x.ts")) is None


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
    # Refused by another limit first: what is seen of it is counted all the same.
    title = ["progressive"] * 1000 + ["tff"] * 60 + ["progressive"] * 440
    v = said(verify_title(plan, title, [], None, title, full=title))
    assert (v["why"], v["seen"]) == ("the output is combed", 320)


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


@pytest.mark.parametrize(("windows", "rate", "found"), [
    ([FILM] * 5, "25/1", "film"),
    ([_telecine()] * 5, "30000/1001", "telecine"),
    ([VIDEO] * 3 + [WHOLE] * 2, "25/1", "mixed"),
    ([STILL] * 5, "25/1", "unknown"),
])
@pytest.mark.parametrize("deinterlace", ["frame", "field"])
def test_more_than_8_bits_never_go_through_fieldmatch(
        windows: list[FieldsWindow], rate: str, found: str, deinterlace: str) -> None:
    # fieldmatch reads 8 bits: ffmpeg cuts deeper pictures down ahead of it,
    # without a word. All of them are deinterlaced at the frame rate, and the
    # record says which way was taken.
    f = judge_fields("tb", windows, rate)
    plan = plan_renditions(_probe("hevc", 1920, 1080, rate, field_order="tb", **TEN),
                           parse_ladder(""), NVENC_ENCODERS, fields=f, deinterlace=deinterlace)
    rec = scan_record(plan)
    assert (rec["found"], rec["done"], rec["frameRate"], rec["filter"]) == (
        found, "deinterlaced-frame", rate, "bwdif=mode=send_frame:parity=tff:deint=all")
    assert not plan.needs_verification
    eight = plan_renditions(_probe("hevc", 1920, 1080, rate, field_order="tb"),
                            parse_ladder(""), NVENC_ENCODERS, fields=f, deinterlace=deinterlace)
    assert ff.fields_chain(eight).startswith("fieldmatch=")


def test_whole_10_bit_frames_with_fields_between_the_windows_are_deinterlaced() -> None:
    # What the read-through finds is made again without fieldmatch too.
    probe = _probe("hevc", 1920, 1080, field_order="tb", **TEN)
    plan = plan_renditions(probe, parse_ladder(""), NVENC_ENCODERS,
                           fields=judge_fields("tb", [WHOLE] * 5))
    title = "p" * 1400 + "t" * 76 + "p" * 600
    refused = _verified(plan, title, out=title.replace("t", "p"))
    assert refused.remade_done == "deinterlaced-frame"
    remade = worker._remade(refused, probe, _item(SRC), EncodeSettings(encoders=NVENC_ENCODERS))
    rec = scan_record(remade)
    assert (rec["found"], rec["done"], rec["filter"]) == (
        "mixed", "deinterlaced-frame", "bwdif=mode=send_frame:parity=tff:deint=all")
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
                 verdicts: list[FieldsVerification], fails: tuple[int, ...] = ()) -> None:
        self.source = tmp_path / "clip.mkv"
        self.source.write_bytes(b"source")
        self.inbox, self.steps = tmp_path / "inbox", Steps()
        self.encodes: list[Path] = []
        verdicts = list(verdicts)

        def encode(args, outputs, **_kw):
            self.encodes.append(outputs[0].final)
            # The first package is still there while the second is made.
            self.beside = sorted(p.name for p in self.inbox.rglob("*.mkv"))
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
                                      EncodeSettings(encoders=CPU_ENCODERS))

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
    assert run.beside == ["prepared.mkv"] and len(run.encodes) == 2
    assert run.files == {"prepared.mkv": "encode 2"}
    assert sorted(p.name for p in run.inbox.iterdir()) == ["prepared.mkv", "renditions.json"]
    assert [v["file"] for v in run.contract["video"]] == ["prepared.mkv"]
    scan = run.contract["scan"]
    assert (scan["found"], scan["done"], scan["verified"]["sampleDone"]) == (
        "mixed", "field-matched", "progressive")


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


def test_a_folder_left_by_a_crashed_second_encode_goes(tmp_path: Path) -> None:
    left = tmp_path / worker.AGAIN_DIR
    left.mkdir()
    (left / "prepared.mkv").write_text("half")
    (tmp_path / "prepared.mkv").write_text("old")
    worker._clear_inbox_files(tmp_path, "i")
    assert list(tmp_path.iterdir()) == []
