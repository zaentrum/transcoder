"""A storage that fails a read, and a file that ends before its end (README
"A source the storage fails").

A failed read is made up here: ffmpeg is given only the first seconds of the
clip (`-t` before `-i`), which ends it with exit code 0, and says what it says
of a failed read, or nothing; the transcoder's own reads fail where a test says
the storage is still down. A file that ends early is a made clip cut short.

The tests that run the worker over a clip need ffmpeg 7 with libx264 and
libx265, and are skipped without."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_fields_read_through import Run as ReadThrough
from test_fields_real import _ffmpeg_major, _has, picture

from transcoder import ffmpeg as ff
from transcoder import lengths, storage, worker
from transcoder.decision import (
    CPU_ENCODERS,
    FieldsVerification,
    FieldsWindow,
    RungPlan,
    parse_ladder,
)
from transcoder.ffmpeg import EncodeSettings, ffprobe
from transcoder.katalog import ClaimedItem
from transcoder.sourcefile import read_source_file

needs_ffmpeg = pytest.mark.skipif(
    _ffmpeg_major() < 7 or not all(_has("encoders", e) for e in ("libx264", "libx265", "aac")),
    reason="needs ffmpeg >= 7 with libx264 and libx265")

EIO = os.strerror(errno.EIO)
SECONDS = 12


def _down(monkeypatch: pytest.MonkeyPatch) -> None:
    """The storage gives no byte to the transcoder's own reads."""

    def reads(_path: Path, start: int):
        yield start
        raise OSError(errno.EIO, EIO)

    monkeypatch.setattr(storage, "_reads", reads)


def _short_reads(monkeypatch: pytest.MonkeyPatch, said: str = "", at: str = "5") -> list[int]:
    """Every watched ffmpeg run gets no more than the first `at` seconds of its
    input, exits as it would, and says `said` of it. Answers the runs made."""
    real, runs = ff._run_watched, []

    def run(args: list[str], *more, **kw):
        i = args.index("-i")
        result, stalled = real([*args[:i], "-t", at, *args[i:]], *more, **kw)
        runs.append(result.returncode)
        if said:
            result.stderr += f"[in#0/matroska,webm @ 0x1] Error during demuxing: {said}\n"
        return result, stalled

    monkeypatch.setattr(ff, "_run_watched", run)
    return runs


def _listings(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The files the length check lists packet by packet."""
    real, listed = lengths._listed, []

    def spy(path: Path, *a):
        listed.append(path)
        return real(path, *a)

    monkeypatch.setattr(lengths, "_listed", spy)
    return listed


# --------------------------------------------------------------- made clips
def _clip(path: Path, *, codec: tuple[str, ...] = ("-c:v", "mpeg2video", "-q:v", "4"),
          video: int = SECONDS, audio: int = SECONDS, late: float = 0,
          vf: str = "null", more: tuple[str, ...] = (), shows: str | None = None) -> Path:
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if late:
        args += ["-itsoffset", str(late)]
    args += ["-f", "lavfi", "-i", shows or picture(320, 180, "25", video), "-f", "lavfi", "-i",
             f"sine=frequency=440:sample_rate=48000:duration={audio}", "-map", "0:v", "-map",
             "1:a", "-vf", vf, *codec, "-c:a", "ac3", *more, str(path)]
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL)
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _clip(tmp_path_factory.mktemp("read_errors") / "clip.mkv")


class Run:
    """One run of the worker over `source`."""

    def __init__(self, tmp_path: Path, source: Path, ladder: str = "source:h264") -> None:
        self.source, self.inbox = source, tmp_path / "inbox"
        self.steps: list[tuple[str, str]] = []
        self.item = ClaimedItem(id="0f1e2d3c-0000-4000-8000-0000000000f5", type="movie",
                                title="t", year=None, duration_ms=None, path=str(source))
        self.settings = EncodeSettings(encoders=CPU_ENCODERS, ladder=tuple(parse_ladder(ladder)))

    def upsert_step(self, _id: str, status: str, *, error: str | None = None,
                    details: str | None = None) -> None:
        self.steps.append((status, error or details or ""))

    def __call__(self) -> bool:
        return worker._process_one(self.item, self, self.inbox, self.settings)

    def failure(self) -> str:
        assert self() is False
        status, why = self.steps[-1]
        assert status == "failed", self.steps
        assert not self.files(), "a handoff of a failed run stays"
        return why

    def waits(self) -> storage.StorageFailed:
        with pytest.raises(storage.StorageFailed) as raised:
            self()
        # No result, and nothing of the run kept.
        assert [status for status, _ in self.steps] == ["in_progress"]
        assert not self.files()
        return raised.value

    def files(self) -> list[str]:
        return sorted(str(p.relative_to(self.inbox))
                      for p in self.inbox.rglob("*") if p.is_file())

    def seconds(self) -> float:
        return ffprobe(self.inbox / "prepared.mkv")["duration_ms"] / 1000


# --------------------------------------------- a storage that fails the encode
@needs_ffmpeg
@pytest.mark.parametrize(("said", "down", "moment"), [
    (EIO, True, False),
    (EIO, False, True),
    ("", True, False),
    ("", False, True),
], ids=["said, still down", "said, back at once", "silent, still down", "silent, back at once"])
def test_a_read_that_fails_halfway_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clip: Path, said: str, down: bool,
    moment: bool,
) -> None:
    runs = _short_reads(monkeypatch, said)
    if down:
        _down(monkeypatch)
    error = Run(tmp_path, clip).waits()
    assert runs == [0], "the encode itself ended well"
    assert error.moment is moment
    assert error.reads == clip
    assert (error.still() is not None) is down


@needs_ffmpeg
def test_a_storage_message_after_exit_code_0_is_not_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clip: Path,
) -> None:
    # The whole clip comes out, and the run says a read failed all the same.
    runs = _short_reads(monkeypatch, EIO, at=str(SECONDS * 2))
    error = Run(tmp_path, clip).waits()
    assert runs == [0] and error.moment is True


@needs_ffmpeg
def test_a_healthy_title_costs_no_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clip: Path,
) -> None:
    listed = _listings(monkeypatch)
    run = Run(tmp_path, clip)
    assert run() is True and run.steps[-1][0] == "done"
    assert run.seconds() == pytest.approx(SECONDS, abs=0.1)
    assert listed == []


@needs_ffmpeg
def test_a_damaged_picture_that_ends_the_encode_early_fails_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clip: Path,
) -> None:
    real = ff._run_watched

    def run(args: list[str], *more, **kw):
        i = args.index("-i")
        result, stalled = real([*args[:i], "-t", "5", *args[i:]], *more, **kw)
        result.stderr += "[h264 @ 0x1] error while decoding MB 3 4\n"
        return result, stalled

    monkeypatch.setattr(ff, "_run_watched", run)
    why = Run(tmp_path, clip).failure()
    assert "v0 holds 5.0 of 12.0 s" in why
    assert "the file is damaged (error while decoding); replace it" in why


# --------------------------------------------------- a file that ends early
@needs_ffmpeg
@pytest.mark.parametrize(("name", "more"), [
    ("cut.mkv", ()),
    ("cut.mp4", ("-movflags", "+faststart")),
])
def test_a_file_cut_short_fails_with_its_reason(
    tmp_path: Path, name: str, more: tuple[str, ...],
) -> None:
    source = _clip(tmp_path / name, more=more)
    os.truncate(source, source.stat().st_size // 2)
    why = Run(tmp_path, source).failure()
    assert "the file ends before its end" in why
    assert f"of {SECONDS}.0 s; replace the file" in why


# ------------------------------------------------------ language-tagged lengths
def _tagged(path: Path, claim: int = SECONDS) -> Path:
    """A clip whose picture says its length in a DURATION-eng tag as well, as
    older Matroska muxers wrote it. Its pictures are no case for a read-through,
    so it is encoded without a filter graph, and ffmpeg copies the tag onto what
    it makes."""
    return _clip(path, shows=f"testsrc2=s=320x180:r=25:d={SECONDS}",
                 more=("-metadata:s:v:0", f"DURATION-eng=00:00:{claim:02d}.000000000"))


@needs_ffmpeg
def test_a_cut_file_with_a_language_tagged_length_is_no_title(tmp_path: Path) -> None:
    source = _tagged(tmp_path / "cut.mkv")
    os.truncate(source, source.stat().st_size // 2)
    assert "the file ends before its end" in Run(tmp_path, source).failure()


@needs_ffmpeg
def test_a_copied_length_tag_is_not_the_length_of_what_was_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _tagged(tmp_path / "tagged.mkv")
    _short_reads(monkeypatch)
    assert Run(tmp_path, source).waits().moment is True


@needs_ffmpeg
@pytest.mark.parametrize("claim", [40, 3], ids=["says longer", "says shorter"])
def test_a_healthy_file_with_a_stale_length_tag_is_done(tmp_path: Path, claim: int) -> None:
    run = Run(tmp_path, _tagged(tmp_path / "stale.mkv", claim))
    assert run() is True and run.steps[-1][0] == "done", run.steps


@pytest.mark.parametrize(("tags", "video", "end"), [
    ({"DURATION-eng": "00:00:10.0", "DURATION": "00:00:50.0"}, {}, 50),
    ({"DURATION-eng": "00:00:50.0", "DURATION": "00:00:10.0"}, {}, 50),
    # Sound may run past the picture, so the file's length is no claim of it,
    ({"DURATION": "00:00:50.0"}, {}, 50),
    ({}, {"duration": "20.000000"}, 20),
    # unless there is none but a tag that may be another length's.
    ({"DURATION-eng": "00:00:10.0"}, {}, 60),
    ({}, {}, 60),
])
def test_the_longest_claim_of_a_header_counts(tags: dict, video: dict, end: int) -> None:
    probe = {"duration_ms": 60_000, "video": {"tags": tags, **video}}
    assert lengths.declared_end(probe) == end


def test_a_header_s_length_counts_from_the_file_s_start() -> None:
    probe = {"start_time": "100.000000", "duration_ms": 10_000,
             "video": {"tags": {"DURATION": "00:01:50.000000000"}}}
    assert lengths.declared_end(probe) == 10
    probe["video"] = {"start_time": "101.000000", "duration": "9.000000"}
    assert lengths.declared_end(probe) == 10


# --------------------------------------------- what counts as short, and as why
def _pictures(seconds: float, at: float = 0) -> list[float]:
    """The times of 25 pictures a second for `seconds`, from `at`."""
    return [at + n / 25 for n in range(int(seconds * 25))]


def _judged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, listed: list[float],
            got: list[float], declared: float, *, said: str = "", start: float = 0,
            video: dict | None = None, container: str = "matroska,webm") -> str | None:
    """What becomes of a read that gave `got` of a source whose header says
    `declared` seconds and whose packets are at `listed`."""
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0")
    monkeypatch.setattr(lengths, "_listed", lambda *_a: (listed, len(listed), ""))
    monkeypatch.setattr(lengths, "_read_to", lambda *_a: None)
    probe = {"container": container, "duration_ms": int(declared * 1000),
             "start_time": str(start), "video": video or {}}
    return lengths.read_of(source, probe, 25.0)(got, said)


def test_a_long_film_may_be_short_by_its_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    whole, got = _pictures(10_000), _pictures(9_998.5)
    assert _judged(monkeypatch, tmp_path, whole, got, 10_000) is None
    # And no more than that: 2 s of 10000.
    with pytest.raises(storage.StorageFailed):
        _judged(monkeypatch, tmp_path, whole, _pictures(9_997), 10_000)


def test_a_stretch_without_a_picture_is_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Nothing shown for 5 s in the middle of the source, and what was made of
    # it runs straight on: all of its pictures are there.
    listed = _pictures(5) + _pictures(5, at=10)
    assert _judged(monkeypatch, tmp_path, listed, _pictures(10), 15) is None


@pytest.mark.parametrize("said", [
    "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x1] stream 0, offset 0x9: partial file",
    "[matroska,webm @ 0x1] File ended prematurely",
    "[in#0/matroska,webm @ 0x1] Error during demuxing: Invalid data",
    "[in#0 @ 0x1] corrupt: truncated",
])
def test_a_word_of_the_reader_is_no_damaged_picture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str,
) -> None:
    # The source holds more than was read: it is not damaged for these words.
    with pytest.raises(storage.StorageFailed) as raised:
        _judged(monkeypatch, tmp_path, _pictures(12), _pictures(5), 12, said=said)
    assert raised.value.moment


@pytest.mark.parametrize(("more", "cut"), [(16, False), (17, True)])
def test_an_mp4_may_count_a_few_more_pictures_than_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, more: int, cut: bool,
) -> None:
    times = _pictures(6)
    why = _judged(monkeypatch, tmp_path, times, times, 12, container="mov,mp4,m4a,3gp,3g2,mj2",
                  video={"nb_frames": str(len(times) + more)})
    assert (why is not None) is cut


def test_where_a_cut_file_s_picture_stops_counts_from_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The packets' times are the file's, a read's count from its start.
    why = _judged(monkeypatch, tmp_path, _pictures(6, at=100), _pictures(6), 12, start=100,
                  said="[matroska,webm @ 0x1] File ended prematurely")
    assert why is not None and "its picture stops at 6.0 of 12.0 s" in why


def test_only_the_pictures_a_player_shows_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = ["packet|pts_time=0.000000|flags=__", "packet|pts_time=0.040000|flags=K__",
             "packet|pts_time=0.080000|flags=_D_", "packet|pts_time=0.120000|flags=__C",
             "packet|pts_time=N/A|dts_time=0.160000|flags=___", "stream|index=0"]
    monkeypatch.setattr(lengths, "_ffprobe", lambda *_a: subprocess.CompletedProcess(
        [], 0, "\n".join(lines) + "\n", ""))
    times, count, said = lengths._listed(Path("clip.ts"), "v:0", None)
    assert times == [0.04, 0.16] and count == 5 and said == ""


def test_every_output_is_held_against_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0")
    outputs = [SimpleNamespace(partial=tmp_path / f"{n}.partial", rung=SimpleNamespace(id=n))
               for n in ("v0", "v1")]
    monkeypatch.setattr(lengths, "_made_end", lambda path, _w: 12.0 if "v0" in path.name else 5.0)
    monkeypatch.setattr(lengths, "_listed", lambda path, *_a: (
        (_pictures(5) if "v1" in path.name else _pictures(12)), 300, ""))
    check = lengths.check_of(source, {"duration_ms": 12_000, "video": {}})
    with pytest.raises(storage.StorageFailed, match="v1 holds 5.0 of 12.0 s"):
        check(outputs, "")


@pytest.mark.parametrize(("down", "moment"), [(False, True), (True, False)],
                         ids=["reads again", "still down"])
def test_an_error_of_its_own_counts_as_a_moment_only_once_the_file_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, down: bool, moment: bool,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0")
    if down:
        _down(monkeypatch)
    with pytest.raises(storage.StorageFailed) as raised:
        storage.raise_if_storage("x", OSError(errno.EIO, EIO), reads=source)
    assert raised.value.moment is moment


def test_a_run_that_found_the_storage_down_starts_the_count_again() -> None:
    waits, place = worker.StorageWaits(), (0, 0, b"")
    brief, down = storage.StorageFailed("x", moment=True), storage.StorageFailed("x")
    for error in (brief, brief, brief, down, brief, brief, brief):
        assert waits.for_good(place, error) is None
    why = waits.for_good(place, brief)
    assert why == ("x; 4 runs failed while the file read whole; check the storage and the "
                   "file, then try again")


# --------------------------------------- a file that never got all of its bytes
# Some MB, so that half of it is more than a file's end may hold.
MPEG2_4M = ("-c:v", "mpeg2video", "-b:v", "4M", "-minrate", "4M", "-maxrate", "4M",
            "-bufsize", "2M")


def _zeroed(path: Path, start: float, end: float = 1.0) -> Path:
    """`path` with the bytes from the share `start` to `end` of it zeroed."""
    data = bytearray(path.read_bytes())
    lo, hi = int(len(data) * start), int(len(data) * end)
    data[lo:hi] = bytes(hi - lo)
    path.write_bytes(data)
    return path


@needs_ffmpeg
@pytest.mark.parametrize("name", ["zeroed.mkv", "zeroed.ts"])
def test_a_file_that_is_zeros_from_the_middle_on_is_no_title(tmp_path: Path, name: str) -> None:
    source = _zeroed(_clip(tmp_path / name, codec=MPEG2_4M), 0.5)
    why = Run(tmp_path, source).failure()
    assert "the file is damaged: nothing of its last " in why and "replace it" in why


@needs_ffmpeg
@pytest.mark.parametrize(("name", "upto"), [
    ("hole.mkv", 0.52),
    ("hole.ts", 0.52),
    # Longer than a TS's reader looks for its place before it gives up, once.
    ("long_hole.ts", 0.6),
])
def test_a_file_with_a_damaged_stretch_it_reads_past_is_not_one_that_stops(
    tmp_path: Path, name: str, upto: float,
) -> None:
    source = _zeroed(_clip(tmp_path / name, codec=MPEG2_4M), 0.5, upto)
    run = Run(tmp_path, source)
    assert run() is True and run.steps[-1][0] == "done", run.steps


@needs_ffmpeg
def test_a_ts_is_listed_as_far_as_it_is_read(tmp_path: Path) -> None:
    # A run that came out with 8 s is short: more follows the damage than that.
    source = _zeroed(_clip(tmp_path / "long_hole.ts", codec=MPEG2_4M), 0.5, 0.6)
    title = lengths._Source(source, ffprobe(source))
    with pytest.raises(storage.StorageFailed, match="and the file reads whole"):
        title.short(_pictures(8), "the run", "")


@pytest.mark.parametrize(("container", "told"), [("mpegts", True), ("matroska,webm", False)])
def test_only_a_ts_reader_is_told_to_look_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, container: str, told: bool,
) -> None:
    source, asked = tmp_path / "clip", []
    source.write_bytes(b"\0")
    monkeypatch.setattr(lengths, "_ffprobe", lambda _path, args, *_a: (
        asked.append("-resync_size" in args), subprocess.CompletedProcess([], 0, "", ""))[1])
    title = lengths._Source(source, {"container": container})
    title.packets()
    title.stops()
    assert asked == [told, told]


def _reader_at(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, size: int, last: str,
               container: str = "matroska,webm") -> str | None:
    """What becomes of a source of `size` bytes whose header says more than its
    packets hold, the last one `last` ("size,pos")."""
    source = tmp_path / "clip.mkv"
    with source.open("wb") as f:
        f.truncate(size)
    times = _pictures(6)
    monkeypatch.setattr(lengths, "_listed", lambda *_a: (times, len(times), ""))
    monkeypatch.setattr(lengths, "_ffprobe", lambda *_a: subprocess.CompletedProcess(
        [], 0, f"packet|size=100|pos=0\npacket|{last}\npacket|size=9|pos=N/A\n", ""))
    probe = {"container": container, "duration_ms": 12_000, "video": {}}
    return lengths.read_of(source, probe, 25.0)(times, "")


MB = 1024 * 1024


@pytest.mark.parametrize(("size", "end", "container", "damaged"), [
    # More than 1 MiB and more than 3 % of the file after the last packet.
    (10 * MB, 8 * MB, "matroska,webm", True),
    (10 * MB, 8 * MB, "mpegts", True),
    (10 * MB, 9 * MB, "matroska,webm", False),
    (100 * MB, 98 * MB, "matroska,webm", False),
    # An MP4 ends early by its count, and an edit list drops pictures of it.
    (10 * MB, 8 * MB, "mov,mp4,m4a,3gp,3g2,mj2", False),
])
def test_what_a_file_holds_after_its_last_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, end: int, container: str,
    damaged: bool,
) -> None:
    why = _reader_at(monkeypatch, tmp_path, size=size, last=f"size=100|pos={end - 100}",
                     container=container)
    assert (why is not None) is damaged


@pytest.mark.parametrize("down", [False, True], ids=["reads", "a read fails"])
def test_a_read_that_came_out_whole_and_lost_its_place_is_asked_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, down: bool,
) -> None:
    source = tmp_path / "clip.ts"
    source.write_bytes(b"\0" * (4 * MB))
    monkeypatch.setattr(lengths, "_read_to", lambda *_a: MB)
    if down:
        _down(monkeypatch)
    reached = lengths.read_of(source, {"container": "mpegts", "duration_ms": 6_000}, 25.0)
    said = "[mpegts @ 0x1] max resync size reached, could not find sync byte"
    assert reached(_pictures(6), "") is None
    # A listing that a failed read cut short would look the same.
    if down:
        with pytest.raises(storage.StorageFailed):
            reached(_pictures(6), said)
    else:
        assert "nothing of its last 75 % can be read" in reached(_pictures(6), said)


def test_a_reader_that_gives_no_positions_says_nothing_of_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * (4 * MB))
    monkeypatch.setattr(lengths, "_ffprobe", lambda *_a: subprocess.CompletedProcess(
        [], 0, "packet|size=9|pos=N/A\n", ""))
    assert lengths._read_to(source) is None


def test_a_whole_output_whose_reader_kept_its_place_is_not_held_to_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * (4 * MB))
    monkeypatch.setattr(lengths, "_made_end", lambda *_a: 20.0)
    monkeypatch.setattr(lengths, "_read_to", lambda *_a: MB)
    probe = {"container": "matroska,webm", "duration_ms": 20_000, "video": {}}
    out = SimpleNamespace(partial=tmp_path / "v0.partial", rung=SimpleNamespace(id="v0"))
    assert lengths.check_of(source, probe)([out], "") is None


def test_the_source_is_listed_once_for_its_end_however_many_outputs_are_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 4096)
    times, asked = _pictures(6), []
    monkeypatch.setattr(lengths, "_made_end", lambda *_a: 6.0)
    monkeypatch.setattr(lengths, "_listed", lambda *_a: (times, len(times), ""))
    monkeypatch.setattr(lengths, "_read_to", lambda *_a: asked.append(1) or 4096)
    outputs = [SimpleNamespace(partial=tmp_path / f"v{n}.partial", rung=SimpleNamespace(id=n))
               for n in range(3)]
    probe = {"container": "matroska,webm", "duration_ms": 12_000, "video": {}}
    assert lengths.check_of(source, probe)(outputs, "") is None
    assert len(asked) == 1


@pytest.mark.parametrize("where", [None, *lengths.TAIL_LOOKS])
def test_one_byte_that_is_no_zero_says_the_bytes_came(
    tmp_path: Path, where: float | None,
) -> None:
    path, data = tmp_path / "clip", bytearray(4 * MB)
    if where is not None:
        data[MB + int(where * (3 * MB - lengths.TAIL_LOOK)) + 10] = 1
    path.write_bytes(data)
    assert lengths._zeros(path, MB, 4 * MB) is (where is None)


def test_a_look_at_the_end_the_storage_fails_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fails(*_a, **_kw):
        raise OSError(errno.EIO, EIO)

    monkeypatch.setattr(Path, "open", fails)
    with pytest.raises(storage.StorageFailed):
        lengths._zeros(tmp_path / "clip", 0, MB)


def _padded(path: Path) -> Path:
    """`path`, a Matroska file, with 2 MiB that are no zeros inside its segment
    after all else: as fonts an editor moved to the end."""
    data = bytearray(path.read_bytes())
    at = data.index(b"\x18\x53\x80\x67") + 4
    assert data[at] == 0x01, "a segment's size in 8 bytes"
    void = b"\xec" + (1 << 56 | 2 * MB).to_bytes(8, "big") + b"\xa5" * (2 * MB)
    data[at:at + 8] = (1 << 56 | len(data) - at - 8 + len(void)).to_bytes(8, "big")
    path.write_bytes(data + void)
    return path


@needs_ffmpeg
@pytest.mark.parametrize("damaged", [False, True], ids=["sound", "a stretch read past"])
def test_fonts_at_the_end_of_a_file_are_not_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool,
) -> None:
    real = lengths.declared_end
    monkeypatch.setattr(lengths, "declared_end", lambda probe: real(probe) + 30)
    source = _clip(tmp_path / "fonts.mkv", codec=MPEG2_4M)
    if damaged:
        _zeroed(source, 0.5, 0.52)
    run = Run(tmp_path, _padded(source))
    assert run() is True and run.steps[-1][0] == "done", run.steps


@needs_ffmpeg
def test_null_packets_after_a_clock_jump_are_not_unread(tmp_path: Path) -> None:
    # The clock jumps by 100 s: the header says far more than there is.
    first = _clip(tmp_path / "first.ts", codec=MPEG2_4M)
    second = _clip(tmp_path / "second.ts", codec=MPEG2_4M, more=("-output_ts_offset", "100"))
    null = b"\x47\x1f\xff\x10" + b"\xff" * 184
    source = tmp_path / "jump.ts"
    source.write_bytes(first.read_bytes() + second.read_bytes() + null * (2 * MB // 188))
    assert lengths.declared_end(ffprobe(source)) > 100
    run = Run(tmp_path, source)
    assert run() is True and run.steps[-1][0] == "done", run.steps


# ------------------------------------------------- healthy, and not as named
@needs_ffmpeg
@pytest.mark.parametrize(("name", "how"), [
    ("sound_longer.mkv", {"video": 8}),
    ("sound_longer.mp4", {"video": 8}),
    ("starts_late.mkv", {"late": 3}),
    ("starts_late.mp4", {"late": 3}),
    # A picture held for 4 s in the middle, and one at the end.
    ("held.mkv", {"vf": "setpts=PTS+gte(T\\,6)*4/TB", "more": ("-fps_mode", "passthrough")}),
    ("held_end.mkv", {"video": 8, "vf": "tpad=stop_mode=clone:stop_duration=4",
                      "more": ("-fps_mode", "passthrough")}),
    ("sound_shorter.mkv", {"audio": 4}),
])
def test_healthy_titles_are_not_refused(tmp_path: Path, name: str, how: dict) -> None:
    run = Run(tmp_path, _clip(tmp_path / name, **how))
    assert run() is True, run.steps
    assert run.steps[-1][0] == "done"


@needs_ffmpeg
@pytest.mark.parametrize("name", ["wrong.mkv", "wrong.mp4", "wrong.ts"])
def test_a_header_that_says_more_than_the_file_holds_is_not_a_cut_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    real = lengths.declared_end
    monkeypatch.setattr(lengths, "declared_end", lambda probe: real(probe) + 30)
    listed = _listings(monkeypatch)
    source = _clip(tmp_path / name)
    run = Run(tmp_path, source)
    assert run() is True, run.steps
    # Told apart from a cut file by reading both, packet by packet.
    assert sorted(p.name for p in listed) == sorted([name, "prepared.mkv.partial"])


# ------------------------------------------------------------ a copy's read
HEVC = ("-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
        "-field_order", "tb")


@needs_ffmpeg
@pytest.mark.parametrize(("said", "down"), [(EIO, True), ("", False)],
                         ids=["said, still down", "silent, back at once"])
def test_a_read_through_that_stops_halfway_is_not_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str, down: bool,
) -> None:
    source = _clip(tmp_path / "marked.mkv", codec=HEVC, vf="setfield=tff")
    run = Run(tmp_path, source, "source:hevc")
    assert run() is True and run.steps[-1][0] == "not_applicable", run.steps
    assert json.loads((run.inbox / "renditions.json").read_text())["scan"]["verified"]["ok"]
    runs = _short_reads(monkeypatch, said)
    if down:
        _down(monkeypatch)
    again = Run(tmp_path / "again", source, "source:hevc")
    error = again.waits()
    assert runs == [0]
    assert error.moment is not down


@needs_ffmpeg
def test_a_print_a_full_folder_cut_short_is_no_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _clip(tmp_path / "marked.mkv", codec=HEVC, vf="setfield=tff")
    real = ff.frame_times
    monkeypatch.setattr(ff, "frame_times", lambda path: real(path)[:50])

    def full(**_kw):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(ff.tempfile, "TemporaryFile", full)
    run = Run(tmp_path, source, "source:hevc")
    assert run() is True and run.steps[-1][0] == "not_applicable", run.steps


# --------------------------------------------- probes, and the file itself
@pytest.mark.parametrize("returncode", [0, 1])
def test_a_probe_the_storage_failed_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int,
) -> None:
    monkeypatch.setattr(ff.subprocess, "run", lambda args, **_kw: subprocess.CompletedProcess(
        args, returncode, "{}", f"{tmp_path / 'clip.mkv'}: {EIO}\n"))
    with pytest.raises(storage.StorageFailed):
        ffprobe(tmp_path / "clip.mkv")


@pytest.mark.parametrize("run", [
    lambda p: ff.hevc_field_pictures(p, "0:v:0"),
    lambda p: ff.dovi_metadata_frames(p, 0),
    lambda p: ff.source_packets(p, 0),
    lambda p: ff._probe_colours(p),
    lambda p: ff.cuda_frame_blocker(
        p, SimpleNamespace(source=SimpleNamespace(bit_depth=8)), 0),
    lambda p: ff._probe_video(p),
    lambda p: ff._read_window(p.parent, p, "0:v:0", None, 200),
    lambda p: ff.made_packets(p),
    lambda p: ff._stream_facts(p),
    lambda p: ff._dovi_nal_types(p),
], ids=["field pictures", "dolby vision", "packets", "output tags", "gpu preflight",
        "output size", "a window of fields", "output packets", "output stream",
        "unit types"])
def test_every_tool_run_is_judged_however_it_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run,
) -> None:
    def fake(args, **kw):
        said, out = f"Error during demuxing: {EIO}\n", "{}"
        if not kw.get("text"):
            said, out = said.encode(), b""
        return subprocess.CompletedProcess(args, 0, out, said)

    @contextmanager
    def as_it_comes(_args, **kw):
        kw["stderr"].write(f"Error during demuxing: {EIO}\n".encode())
        yield SimpleNamespace(stdout=[], returncode=0, kill=lambda: None)

    monkeypatch.setattr(ff.subprocess, "run", fake)
    monkeypatch.setattr(ff.subprocess, "Popen", as_it_comes)
    with pytest.raises(storage.StorageFailed):
        run(tmp_path / "clip.mkv")


def test_the_read_of_a_made_files_parameter_sets_is_judged_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(args, **_kw):
        said = f"{EIO}\n" if "trace_headers" in args else ""
        return subprocess.CompletedProcess(args, 0, '{"streams": [{"codec_name": "hevc"}]}', said)

    monkeypatch.setattr(ff.subprocess, "run", fake)
    with pytest.raises(storage.StorageFailed):
        ff._stream_facts(tmp_path / "clip.mkv")


def test_an_examination_the_storage_failed_judges_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The windows come out empty and say nothing; the file cannot be read.
    monkeypatch.setattr(ff, "_idet_window",
                        lambda *_a, **_k: (FieldsWindow(failed=True), "no frame read"))
    _down(monkeypatch)
    probe = {"video": {"codec_name": "mpeg2video", "width": 720, "height": 576,
                       "avg_frame_rate": "25/1", "pix_fmt": "yuv420p"},
             "video_index": 0, "duration_ms": 60_000}
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0")
    with pytest.raises(storage.StorageFailed):
        ff.examine_fields(source, probe)


def test_an_mp4_that_counts_more_pictures_than_it_holds_ends_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Cut, and the reader says nothing of it.
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"\0")
    times = [n / 25 for n in range(150)]
    monkeypatch.setattr(lengths, "_listed", lambda *_a: (times, 150, ""))
    monkeypatch.setattr(lengths, "_read_to", lambda *_a: None)
    probe = {"container": "mov,mp4,m4a,3gp,3g2,mj2", "duration_ms": 12_000,
             "video": {"duration": "12.000000", "nb_frames": "300"}}
    why = lengths.read_of(source, probe, 25.0)(times, "")
    assert why == ("the file ends before its end: its picture stops at 6.0 of 12.0 s; "
                   "replace the file")
    # A header that only says more, in a container that counts nothing, is none.
    probe["container"] = "matroska,webm"
    assert lengths.read_of(source, probe, 25.0)(times, "") is None


@pytest.mark.parametrize(("said", "refused"), [
    # A line that names the file, and what a tool says of the file's tags, are
    # none of its words,
    ("{path}: corrupt input packet in stream 0", None),
    ("  Metadata:\n    title           : truncated", None),
    # these are.
    ("[matroska,webm @ 0x1] File ended prematurely", "the file ends before its end"),
    ("[mov,mp4,m4a,3gp,3g2,mj2 @ 0x1] stream 0, offset 0x9: partial file",
     "the file ends before its end"),
])
def test_a_title_s_name_is_no_word_of_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str, refused: str | None,
) -> None:
    source = tmp_path / "truncated.mkv"
    source.write_bytes(b"\0")
    monkeypatch.setattr(lengths, "_read_to", lambda *_a: None)
    times = [n / 25 for n in range(150)]
    probe = {"container": "matroska,webm", "duration_ms": 12_000, "video": {}}
    said = said.format(path=source)
    for of_run, of_listing in ((said, ""), ("", said)):
        monkeypatch.setattr(lengths, "_listed", lambda *_a, e=of_listing: (times, 150, e))
        why = lengths.read_of(source, probe, 25.0)(times, of_run)
        assert why is None if refused is None else refused in why


def test_a_made_again_title_the_storage_fails_keeps_nothing_of_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real, writes = worker.write_contract, []

    def fails_once(*a, **k):
        writes.append(a)
        if len(writes) == 1:
            raise OSError(errno.EIO, EIO)
        return real(*a, **k)

    monkeypatch.setattr(worker, "write_contract", fails_once)
    refused = FieldsVerification(ok=False, why="fields in the title", frames=200,
                                 sample_done="progressive")
    with pytest.raises(storage.StorageFailed):
        ReadThrough(tmp_path, monkeypatch, "mpeg2video", [refused, refused])
    assert not list((tmp_path / "inbox").rglob("*.mkv"))


def test_a_read_that_gets_no_answer_has_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    answered = threading.Event()

    def hangs(_path: Path, start: int):
        yield start
        answered.wait(30)

    monkeypatch.setattr(storage, "_reads", hangs)
    monkeypatch.setattr(storage, "LOOK_SECONDS", 0.05)
    found = storage.look(tmp_path / "clip.mkv")
    answered.set()
    assert found is not None and "no answer in 0.05 s" in found[0]


@pytest.mark.parametrize(("error", "waits"), [(errno.ENOTCONN, True), (errno.EACCES, False)],
                         ids=["not connected", "not allowed"])
def test_a_run_waits_until_its_folder_takes_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int, waits: bool,
) -> None:
    failed = storage.StorageFailed("encode: …", writes=tmp_path / "not yet there")
    assert failed.still() is None

    def fails(dir: Path, **_k):  # TemporaryFile's own name for it
        # The folder is not there yet: the one above it is asked.
        if not dir.exists():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(storage.tempfile, "TemporaryFile", fails)
    assert (failed.still() is not None) is waits


@pytest.mark.parametrize(("codec", "at"), [
    ("mpeg2video", "write_contract"),       # an encode put into the inbox
    ("hevc", "write_contract"),             # a copy's handoff
    ("hevc", "_log_verification"),          # a copy's read-through
], ids=["encode", "handoff", "read-through"])
def test_a_write_the_storage_fails_is_no_failure_of_the_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str, at: str,
) -> None:
    def fails(*_a, **_k):
        raise OSError(errno.EIO, EIO)

    monkeypatch.setattr(worker, at, fails)
    statuses: list[str] = []
    real = worker._process_one

    def process(item, steps, inbox, settings):
        write = steps.upsert_step

        def upsert(id_, status, /, **kw):
            statuses.append(status)
            write(id_, status, **kw)

        steps.upsert_step = upsert
        return real(item, steps, inbox, settings)

    monkeypatch.setattr(worker, "_process_one", process)
    ok = FieldsVerification(ok=True, frames=1500, sample_done="progressive",
                            sample_found="progressive")
    with pytest.raises(storage.StorageFailed):
        ReadThrough(tmp_path, monkeypatch, codec, [ok])
    assert statuses == ["in_progress"]
    assert not (tmp_path / "inbox").exists()


def test_a_title_is_not_judged_by_its_name_or_its_tags(tmp_path: Path) -> None:
    path = tmp_path / f"{EIO}.mkv"
    said = (f"Input #0, matroska,webm, from '{path}':\n  Metadata:\n    title           : {EIO}\n"
            f"{path}: Invalid data found when processing input\n")
    assert storage.said_failed(said, path) is None
    assert storage.said_failed(f"{path}: {EIO}\n", path) == f": {EIO}"


@pytest.mark.parametrize("where", ["stat", "read_source_file", "ffprobe"])
def test_a_source_the_storage_fails_is_not_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 100)

    def fails(*_a, **_k):
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))

    if where == "stat":
        real = os.stat
        monkeypatch.setattr(worker.os.path, "exists", lambda p: str(p) != str(source))
        monkeypatch.setattr(worker.os, "stat",
                            lambda p, *a, **k: fails() if str(p) == str(source) else real(p))
    else:
        monkeypatch.setattr(worker, where, fails)
    run = Run(tmp_path, source)
    with pytest.raises(storage.StorageFailed):
        run()
    assert "failed" not in [status for status, _ in run.steps]


def test_a_missing_source_fails_as_before(tmp_path: Path) -> None:
    run = Run(tmp_path, tmp_path / "gone.mkv")
    assert run() is False
    assert run.steps == [("failed", f"source file missing: {tmp_path / 'gone.mkv'}")]


def test_a_source_the_storage_fails_at_the_end_is_not_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0" * 100)
    named = read_source_file(source)

    def fails(*_a):
        raise OSError(errno.EIO, EIO)

    monkeypatch.setattr("transcoder.sourcefile.read_source_file", fails)
    with pytest.raises(storage.StorageFailed):
        named.named_if_unchanged()


# ------------------------------------------------------------- the GPU path
def test_a_gpu_run_that_comes_out_short_is_made_again_on_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = ff.EncodeOutput(rung=_rung(), final=tmp_path / "prepared.mkv",
                          partial=tmp_path / "prepared.mkv.partial")
    ran: list[str] = []

    def watched(args: list[str], *_a, **_kw):
        ran.append(args[-1])
        out.partial.write_bytes(args[-1].encode())
        return subprocess.CompletedProcess(args, 0, "", ""), False

    monkeypatch.setattr(ff, "_run_watched", watched)
    monkeypatch.setattr(ff, "_nvenc_failure", lambda *_a, **_k: None)
    monkeypatch.setattr(ff, "_probe_video", lambda _p: (1280, 720, 0.0))

    def check(outputs: list, _stderr: str) -> str | None:
        return "too short" if outputs[0].partial.read_bytes() == b"gpu" else None

    results, _ = ff.run_encode(["gpu"], [out], log_label="t", cpu_fallback=["cpu"], check=check)
    assert ran == ["gpu", "cpu"] and results[0].decoder == "cpu"
    assert out.final.read_bytes() == b"cpu"
    # A GPU run that stopped short of a file that reads whole is made again on
    # the CPU as well, not waited for.
    def stopped_short(outputs: list, _stderr: str) -> str | None:
        if outputs[0].partial.read_bytes() == b"gpu":
            raise storage.StorageFailed("v0 holds less", moment=True)
        return None

    ran.clear()
    ff.run_encode(["gpu"], [out], log_label="t", cpu_fallback=["cpu"], check=stopped_short)
    assert ran == ["gpu", "cpu"] and out.final.read_bytes() == b"cpu"

    # While the storage is down the CPU's run would meet it too: it waits.
    def down(_outputs: list, _stderr: str) -> str | None:
        raise storage.StorageFailed("v0: a read failed")

    ran.clear()
    with pytest.raises(storage.StorageFailed):
        ff.run_encode(["gpu"], [out], log_label="t", cpu_fallback=["cpu"], check=down)
    assert ran == ["gpu"] and not out.partial.exists()
    # What the CPU's run says of the storage counts as the GPU's does.
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"\0")

    def cpu_says(args: list[str], *more, **kw):
        result, stalled = watched(args, *more, **kw)
        result.stderr = f"{EIO}\n" if args[-1] == "cpu" else ""
        return result, stalled

    monkeypatch.setattr(ff, "_run_watched", cpu_says)
    ran.clear()
    with pytest.raises(storage.StorageFailed):
        ff.run_encode(["gpu"], [out], log_label="t", cpu_fallback=["cpu"], source=source,
                      check=check)
    assert ran == ["gpu", "cpu"] and not out.partial.exists()
    monkeypatch.setattr(ff, "_run_watched", watched)
    # And the CPU's run is refused for good.
    with pytest.raises(ff.TranscodeError, match="too short; nothing handed off"):
        ff.run_encode(["gpu"], [out], log_label="t", cpu_fallback=["gpu"], check=check)
    assert not out.partial.exists()


def _rung() -> RungPlan:
    return RungPlan(id="v0", name="source", codec="h264", mode="encode", encoder="h264_nvenc",
                    width=1280, height=720, scaled=False, box_width=1280, box_height=720,
                    maxrate_bps=None, tonemap=False, ten_bit=False, reason="")
