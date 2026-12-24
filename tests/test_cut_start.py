"""An MP4 whose start was cut off without converting it: an edit list that
starts inside a group of pictures, the pictures and the sound from before the
cut still in the file, marked as not to be shown. Nothing of them is seen or
heard, and every quality and every sound track start together.

The clips are made here, each picture numbered in a code strip
(tests/fieldcode.py), the sound loud before the cut and quiet after it, so that
what is heard of the part that was cut off can be told. The cases that run them
are skipped without ffmpeg 7."""

from __future__ import annotations

import array
import json
import subprocess
from pathlib import Path

import fieldcode as fc
import pytest
from test_encode_real import _ffmpeg_has, _ffmpeg_major, _run
from test_film_times import _again

from transcoder import ffmpeg as ff
from transcoder import storage, worker
from transcoder.ffmpeg import TranscodeError, ffprobe, hides_its_start

needs_ffmpeg = pytest.mark.skipif(
    _ffmpeg_major() < 7
    or not all(_ffmpeg_has("encoders", e) for e in ("libx264", "libx265", "aac", "ac3")),
    reason="needs ffmpeg >= 7 with libx264, libx265, aac and ac3")

FPS = 25
PICTURE = 1 / FPS
SECONDS = 8
CUT = 3.3                  # inside the group of pictures that begins at 2 s
FIRST = 83                 # the first picture at or after the cut (3.32 s)
LOUD = 0.3                 # of full scale: before the cut 0.8, after it 0.05
# HEVC asked for, so the top rung of an H.264 source is an encode, and carries
# the sound.
LADDER = "source:hevc,144p:h264"


def _ff(*args: object) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    *map(str, args)], check=True, stdin=subprocess.DEVNULL)


def _whole(path: Path, *, loud_until: float = CUT, audio: tuple[str, ...] = ("aac",),
           cue: bool = False, bframes: int = 3) -> Path:
    """`SECONDS` of numbered pictures, a key picture every 2 s, the sound loud
    until `loud_until`."""
    graph = (f"{fc._background(320, 180, str(FPS), SECONDS, 0)}[b];"
             f"{fc._code(str(FPS), SECONDS, 0)}[c];"
             f"[b][c]overlay=8:8,trim=end_frame={SECONDS * FPS}[v]")
    tone = (f"aevalsrc=if(lt(t\\,{loud_until})\\,0.8\\,0.05)*sin(2*PI*440*t):s=48000"
            f":d={SECONDS}")
    text = path.with_suffix(".srt")
    text.write_text("1\n00:00:02,500 --> 00:00:04,000\nover the cut\n\n"
                    "2\n00:00:05,000 --> 00:00:06,000\nafter\n")
    maps: list[str] = []
    codecs: list[str] = []
    for n, codec in enumerate(audio):
        maps += ["-map", "0:a"]
        codecs += [f"-c:a:{n}", codec]
    captions = ["-map", "1", "-c:s", "mov_text" if path.suffix == ".mp4" else "srt"]
    _ff("-f", "lavfi", "-i", tone, *(["-i", text] if cue else []), "-filter_complex", graph,
        "-map", "[v]", *maps, *(captions if cue else []), "-c:v", "libx264", "-preset",
        "ultrafast", "-g", 2 * FPS, "-bf", bframes, *codecs, path)
    return path


def _cut(whole: Path, *to: object, at: float = CUT) -> Path:
    """`whole` with its start cut off, nothing converted."""
    out = whole.with_name("cut" + whole.suffix)
    _ff("-ss", at, "-i", whole, *to, "-map", "0", "-c", "copy", out)
    return out


def _packets(path: Path) -> list[dict]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "packet=codec_type,stream_index,pts_time,flags", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)["packets"]


def _sound_packets(path: Path, stream: int) -> list[float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", f"a:{stream}", "-show_entries",
         "packet=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout
    return [float(x.split(",")[0]) for x in out.split()]


def _picture(path: Path) -> list[tuple[float, int]]:
    """(when, which number) of every frame of an output."""
    times = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout
    at = [float(x.split(",")[0]) for x in times.split() if x.split(",")[0] not in ("", "N/A")]
    w, h = 16 * fc.BITS, 16
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf",
         f"scale=320:180,crop={w}:{h}:8:8,format=gray", "-fps_mode", "passthrough", "-f",
         "rawvideo", "-"], capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    numbers = []
    for i in range(len(raw) // (w * h)):
        frame = raw[i * w * h:(i + 1) * w * h]
        code = 0
        for b in range(fc.BITS):
            block = sorted(frame[y * w + x] for y in range(3, 13)
                           for x in range(16 * b + 5, 16 * b + 11))
            code |= (block[len(block) // 2] > 126) << b
        n = code
        while code := code >> 1:
            n ^= code
        numbers.append(n)
    assert len(numbers) == len(at)
    return list(zip(at, numbers, strict=True))


def _loud_seconds(path: Path, stream: int = 0) -> float:
    """How much loud sound a decoder plays of a sound stream."""
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", f"0:a:{stream}", "-ac",
         "1", "-ar", "48000", "-f", "f32le", "-"],
        capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return sum(abs(s) > LOUD for s in array.array("f", raw)) / 48000


def _starts_together(inbox: Path, *, sounds: int, shown: float) -> None:
    """Every output begins with the first picture after the cut, every sound
    track within one picture of it, nothing loud in any of them; `shown`: the
    seconds the source shows."""
    outputs = sorted(inbox.glob("*.mkv"))
    assert [p.name for p in outputs] == ["prepared.mkv", "v1.mkv"]
    pictures = {p.name: _picture(p) for p in outputs}
    first = pictures["prepared.mkv"][0][0]
    assert first < PICTURE, first
    for name, frames in pictures.items():
        assert frames[0] == (pytest.approx(first, abs=0.001), FIRST), (name, frames[:2])
        assert len(frames) == pytest.approx(shown * FPS, abs=1), name
    top = inbox / "prepared.mkv"
    for n in range(sounds):
        heard = _sound_packets(top, n)
        assert abs(heard[0] - first) < PICTURE, (n, heard[:3], first)
        assert _loud_seconds(top, n) < PICTURE, (n, _loud_seconds(top, n))
    contract = json.loads((inbox / "renditions.json").read_text())
    assert contract["source"]["durationMs"] / 1000 == pytest.approx(shown, abs=2 * PICTURE)
    for rung in contract["video"]:
        assert rung["videoStart"] < PICTURE, rung


@needs_ffmpeg
def test_nothing_from_before_the_cut_is_seen_or_heard(tmp_path: Path) -> None:
    src = _cut(_whole(tmp_path / "whole.mp4", audio=("aac", "ac3"), cue=True))
    hidden = [p for p in _packets(src) if float(p["pts_time"]) < 0]
    # What the demuxer hands on of the cut part: pictures, about a second of
    # each sound and the caption the cut falls into.
    assert {p["codec_type"] for p in hidden} == {"video", "audio", "subtitle"}
    assert min(float(p["pts_time"]) for p in hidden if p["codec_type"] == "audio") < -0.9
    assert hides_its_start(src, ffprobe(src))

    ok, client, inbox = _run(tmp_path, src, LADDER)
    assert ok and client.steps[-1][0] == "done", client.steps
    _starts_together(inbox, sounds=2, shown=SECONDS - CUT)
    # The captions from the start on, when the source's reader says them.
    said, made = ([float(p["pts_time"]) for p in _packets(path)
                   if p["codec_type"] == "subtitle"] for path in (src, inbox / "prepared.mkv"))
    assert min(said) < 0
    assert made and all(at >= 0 for at in made), made


@needs_ffmpeg
def test_a_cut_just_past_a_key_picture_is_told_by_its_pictures(tmp_path: Path) -> None:
    """The sound then holds no more before the start than an encoder's priming
    would, and the pictures do."""
    src = _cut(_whole(tmp_path / "whole.mp4", loud_until=2.04, bframes=0), at=2.04)
    before = [p["codec_type"] for p in _packets(src) if float(p["pts_time"]) < 0]
    assert before.count("audio") == 3 and "video" in before, before
    assert hides_its_start(src, ffprobe(src))

    ok, client, inbox = _run(tmp_path, src, LADDER)
    assert ok, client.steps
    first = [_picture(inbox / name)[0] for name in ("prepared.mkv", "v1.mkv")]
    assert [number for _, number in first] == [51, 51], first
    assert first[0][0] == first[1][0] < PICTURE, first
    assert abs(_sound_packets(inbox / "prepared.mkv", 0)[0] - first[0][0]) < PICTURE


@needs_ffmpeg
def test_hidden_captions_of_a_film_without_sound_are_left_out(tmp_path: Path) -> None:
    src = _cut(_whole(tmp_path / "whole.mp4", audio=(), cue=True))
    assert hides_its_start(src, ffprobe(src))

    ok, client, inbox = _run(tmp_path, src, LADDER)
    assert ok, client.steps
    assert [_picture(inbox / name)[0][1] for name in ("prepared.mkv", "v1.mkv")] == [FIRST] * 2
    assert _picture(inbox / "prepared.mkv")[0][0] < PICTURE


@needs_ffmpeg
def test_a_cut_of_the_sound_alone_is_left_out_too(tmp_path: Path) -> None:
    """The pictures all shown, the sound cut: nothing of the pictures says so."""
    whole = _whole(tmp_path / "whole.mp4", loud_until=1.0)
    src = tmp_path / "sound-cut.mp4"
    _ff("-i", whole, "-ss", "1", "-i", whole, "-map", "0:v", "-map", "1:a", "-c", "copy", src)
    assert not any(float(p["pts_time"]) < 0 for p in _packets(src) if p["codec_type"] == "video")
    assert hides_its_start(src, ffprobe(src))

    ok, client, inbox = _run(tmp_path, src, LADDER)
    assert ok, client.steps
    assert _picture(inbox / "prepared.mkv")[0] == (0.0, 0)
    assert abs(_sound_packets(inbox / "prepared.mkv", 0)[0]) < PICTURE
    assert _loud_seconds(inbox / "prepared.mkv") < PICTURE


@needs_ffmpeg
@pytest.mark.parametrize(("lost", "why"), [(False, None), (True, "sound track 1 has ")],
                         ids=["the hidden alone", "and more"])
def test_the_proof_asks_for_the_sound_from_the_start_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool, why: str | None) -> None:
    """A cut on a key picture, so that only sound is hidden: what the encode
    leaves out is asked of it nowhere, and every packet after the start is."""
    src = _cut(_whole(tmp_path / "whole.mp4", loud_until=4.0), at=4.0)
    assert {p["codec_type"] for p in _packets(src) if float(p["pts_time"]) < 0} == {"audio"}
    if lost:  # an encode that loses the title's first packets too
        monkeypatch.setattr(ff, "FROM_ITS_START", ["-bsf:a", r"noise=drop=lt(pts*tb\,0.05)"])

    ok, client, inbox = _run(tmp_path, src, LADDER)
    assert ok, client.steps
    proof = json.loads((inbox / "renditions.json").read_text())["scan"]["verified"]
    assert proof["ok"] is not lost, proof
    assert proof["why"] is None if why is None else proof["why"].startswith(why), proof


@pytest.mark.parametrize(("hidden", "heard_from"), [(True, 0.0), (False, None)])
def test_the_listing_made_ahead_of_the_encode_leaves_out_what_the_encode_does(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hidden: bool,
        heard_from: float | None) -> None:
    """Where the sound's clock is asked ahead of the encode, the proof reads
    that listing. Only an MPEG stream's clock is (JUMPING_CONTAINERS), and no
    MP4 has one: what it hides is made up here."""
    (src := tmp_path / "clip.ts").write_bytes(b"\0" * 4096)
    _again(monkeypatch, "ends well", tmp_path / "packages" / "_inbox")
    monkeypatch.setattr(worker, "hides_its_start", lambda *_a: hidden)
    listed: list[tuple] = []
    proved: list[tuple] = []
    monkeypatch.setattr(worker, "source_packets",
                        lambda *a: listed.append(a) or ff.SourcePackets(1))
    monkeypatch.setattr(worker, "read_verification",
                        lambda *a: proved.append(a) or ff.FieldsVerification(ok=True, frames=1439))

    ok, client, _inbox = _run(tmp_path, src)
    assert ok, client.steps
    assert [a[2:] for a in listed] == [(heard_from,)]
    assert [a[-1] for a in proved] == [heard_from]


@needs_ffmpeg
@pytest.mark.parametrize("name", ["whole.mp4", "whole.mkv", "cut.mkv"])
def test_a_file_that_hides_nothing_keeps_all_its_sound(tmp_path: Path, name: str) -> None:
    """A whole file, its AAC priming before the start where an MP4 has one;
    and a cut Matroska file, which has no edit list to hide anything with."""
    whole = _whole(tmp_path / f"whole{Path(name).suffix}", audio=("aac", "ac3"), cue=True)
    src = _cut(whole) if name.startswith("cut") else whole
    assert not hides_its_start(src, ffprobe(src))

    ok, client, inbox = _run(tmp_path, src, LADDER)
    assert ok, client.steps
    for n in range(2):
        assert len(_sound_packets(inbox / "prepared.mkv", n)) == len(_sound_packets(src, n)), n


@needs_ffmpeg
def test_only_an_mp4_is_listed_for_what_it_hides(tmp_path: Path) -> None:
    src = _cut(_whole(tmp_path / "whole.mp4"))
    assert not hides_its_start(src, {**ffprobe(src), "container": "matroska,webm"})


@pytest.mark.parametrize(("code", "said", "error", "why"), [
    (1, "broken", TranscodeError, "ffprobe exited 1: broken"),
    (None, "", TranscodeError, "ffprobe gave no answer in"),
    # The storage's own words, however the run ended.
    (0, "{src}: Input/output error", storage.StorageFailed, "Input/output error"),
], ids=["failed", "no answer", "storage"])
def test_a_list_of_packets_that_cannot_be_had_stops_the_transcode(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int | None, said: str,
        error: type[Exception], why: str) -> None:
    """Never taken for a file that hides nothing."""
    src = tmp_path / "film.mp4"
    src.write_bytes(bytes(4096))

    def run(args: list[str], **_: object) -> subprocess.CompletedProcess:
        if code is None:
            raise subprocess.TimeoutExpired(args, 1)
        return subprocess.CompletedProcess(args, code, "", said.format(src=src) + "\n")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(error, match=why):
        hides_its_start(src, {"container": "mov,mp4,m4a,3gp,3g2,mj2", "start_time": 0.0})
