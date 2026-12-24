"""Real ffmpeg runs on generated lavfi clips (skipped without ffmpeg).

Drives the worker's `_process_one` end to end with the CPU encoders and
a stub katalog client, then checks the handoff on disk: which files
exist, their codecs and sizes, the keyframe positions, and
renditions.json. Fast presets keep the whole module to a few seconds.

The Dolby Vision 5 reshaping needs what no generated clip has: a real
profile 5 stream (TRANSCODER_DOVI5_SAMPLE names one; none ships with the
tests), an ffmpeg with libplacebo and a Vulkan device (a software one
will do here, slowly). Without them it is skipped.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from transcoder import extras, worker
from transcoder.config import DEFAULT_EXTRA_LADDER
from transcoder.decision import CPU_ENCODERS, Caps, SourceInfo, VulkanDevice, parse_ladder
from transcoder.ffmpeg import DOVI_RESHAPE_CHAIN, EncodeSettings, ffprobe, vulkan_preflight
from transcoder.katalog import ClaimedExtra, ClaimedItem, LibraryRecord
from transcoder.sourcefile import qh1
from transcoder.worker import _inbox_dir, _process_one


def _ffmpeg_has(kind: str, name: str) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", f"-{kind}"], capture_output=True,
                         text=True, stdin=subprocess.DEVNULL).stdout
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


def _encodes(encoder: str, pix_fmt: str) -> bool:
    """`encoder` is built in and takes `pix_fmt` (x264 / x265 built for
    10-bit, say)."""
    if not _ffmpeg_has("encoders", encoder):
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-h", f"encoder={encoder}"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    return any(line.strip().startswith("Supported pixel formats:") and pix_fmt in line.split()
               for line in out.splitlines())


def _ffmpeg_major() -> int:
    """'ffmpeg version n7.1.5-12-g…' / '8.1.2' / '6.1.1-3ubuntu5' -> 7 / 8 / 6."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return 0
    first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL).stdout.split("\n", 1)[0]
    m = re.search(r"version n?(\d+)\.", first)
    return int(m.group(1)) if m else 99  # git builds ("N-12345-g…") are new


# The image pins ffmpeg 7.1; `-enc_time_base demux` and 7.x start-time
# handling are what these runs exercise, so older distro builds skip.
pytestmark = pytest.mark.skipif(
    _ffmpeg_major() < 7, reason="needs ffmpeg/ffprobe >= 7 (the image pins 7.1)",
)

ITEM_ID = "0f1e2d3c-0000-4000-8000-000000000001"


class StubKatalog:
    def __init__(self) -> None:
        self.steps: list[tuple[str, dict]] = []

    def upsert_step(self, _item_id: str, status: str, **kw: object) -> None:
        self.steps.append((status, kw))


def _make_clip(path: Path, vcodec: list[str], *, seconds: int = 10, size: str = "1280x720",
               vf: str | None = None, extra: list[str] | None = None) -> Path:
    """10 s test clip: moving test pattern + 5.1 tone + one SRT track. The
    pattern is drawn at twice its height and scaled down, as a camera's
    picture is: as drawn, its detail one line high reads as combing to idet,
    and the examination would take the progressive clip for fields."""
    srt = path.with_suffix(".srt")
    srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nHello\n")
    w, h = (int(n) for n in size.split("x"))
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", (f"testsrc2=size={w}x{2 * h}:rate=24000/1001:duration={seconds},"
                              f"scale={w}:{h},setsar=1"),
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
        "-i", str(srt),
        "-map", "0:v", "-map", "1:a", "-map", "2",
        *(["-vf", vf] if vf else []),
        *vcodec,
        "-c:a", "aac", "-ac", "6", "-c:s", "srt",
        "-metadata:s:a:0", "language=eng", "-metadata:s:s:0", "language=eng",
        *(extra or []),
        str(path),
    ]
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL)
    return path


def _packets(path: Path) -> list[tuple[float, bool]]:
    """(pts, is_keyframe) of every video packet, in presentation order."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,flags", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    rows = [line.split(",")[:2] for line in out.splitlines() if line]
    return sorted((round(float(t), 3), "K" in flags) for t, flags in rows)


def _keyframes(path: Path) -> list[float]:
    return [t for t, key in _packets(path) if key]


def _interval_keyframes(path: Path, seconds: int) -> list[float]:
    """Where `expr:gte(t,n_forced*S)` must put the IDRs: the first frame
    at/after every multiple of S on the file's own (shared) timeline."""
    pts = [t for t, _ in _packets(path)]
    expected, n = [], 0
    for t in pts:
        if t + 1e-6 >= n * seconds:
            expected.append(t)
            while n * seconds <= t + 1e-6:
                n += 1
    return expected


def _streams(path: Path) -> list[dict]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["streams"]


def _run(tmp_path: Path, src: Path, ladder: str, *, item_type: str = "movie",
         **settings) -> tuple[bool, StubKatalog, Path]:
    cfg = EncodeSettings(
        ladder=tuple(parse_ladder(ladder)), encoders=CPU_ENCODERS,
        x264_preset="ultrafast", x265_preset="ultrafast", **settings,
    )
    client = StubKatalog()
    item = ClaimedItem(id=ITEM_ID, type=item_type, title="clip", year=None,
                       duration_ms=None, path=str(src))
    (tmp_path / "packages").mkdir(parents=True, exist_ok=True)    # the store
    ok = _process_one(item, client, _inbox_dir(tmp_path / "packages", ITEM_ID), cfg)
    return ok, client, tmp_path / "packages" / "_inbox" / ITEM_ID


@pytest.fixture(scope="module")
def h264_clip(tmp_path_factory) -> Path:
    # GOP of 100 frames (4.171 s): deliberately NOT a multiple of 6 s.
    d = tmp_path_factory.mktemp("clips")
    return _make_clip(d / "h264.mkv", ["-c:v", "libx264", "-preset", "ultrafast", "-g", "100"])


def test_cpu_default_passes_h264_through(tmp_path: Path, h264_clip: Path) -> None:
    ok, client, inbox = _run(tmp_path, h264_clip, "")
    assert ok
    status, kw = client.steps[-1]
    assert status == "not_applicable"
    assert "reason=cpu_passthrough_h264" in str(kw["details"])
    assert not inbox.exists() or not any(inbox.iterdir())


def test_cpu_ladder_aligns_lower_rungs_to_source_keyframes(tmp_path: Path, h264_clip: Path) -> None:
    ok, client, inbox = _run(tmp_path, h264_clip, "source,480p,360p")
    assert ok and client.steps[-1][0] == "done"
    assert sorted(p.name for p in inbox.iterdir()) == ["renditions.json", "v1.mkv", "v2.mkv"]

    contract = json.loads((inbox / "renditions.json").read_text())
    assert contract["version"] == 1
    assert contract["keyframes"] == "source"
    assert contract["segmentSeconds"] == 6
    # The source as ffprobe reads it: the packager forwards this to the
    # catalog as the title's source asset.
    fmt = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate", "-of", "json",
         str(h264_clip)], capture_output=True, text=True, check=True).stdout)["format"]
    assert contract["source"] == {
        "codec": "h264", "width": 1280, "height": 720, "frameRate": "24000/1001", "hdr": False,
        "durationMs": int(float(fmt["duration"]) * 1000), "bitRate": int(fmt["bit_rate"]),
        "sizeBytes": h264_clip.stat().st_size, "qh1": qh1(h264_clip),
    }
    assert [(v["id"], v["mode"], v["file"], v["width"], v["height"]) for v in contract["video"]] \
        == [("v0", "copy", None, 1280, 720), ("v1", "encode", "v1.mkv", 854, 480),
            ("v2", "encode", "v2.mkv", 640, 360)]
    assert contract["video"][0]["carries"] == ["video", "audio", "subtitles"]

    # Same frames as the source's keyframes, on the shared timeline (the
    # source shifted by timestampOffset — 0 or +0.021 s depending on how
    # the ffmpeg version reads the AAC priming of this clip).
    offset = contract["timestampOffset"]
    source_kf = [round(t + offset, 3) for t in _keyframes(h264_clip)]
    assert len(source_kf) == 3  # GOP 100 @ 23.976: 0, 4.171, 8.342
    assert contract["video"][0]["videoStart"] == pytest.approx(source_kf[0], abs=0.002)
    for rung in ("v1.mkv", "v2.mkv"):
        assert _keyframes(inbox / rung) == pytest.approx(source_kf, abs=0.002)
        kinds = [s["codec_type"] for s in _streams(inbox / rung)]
        assert kinds == ["video"]
    assert [v["videoStart"] for v in contract["video"]] == pytest.approx(
        [source_kf[0]] * 3, abs=0.002)


@pytest.mark.skipif(not _ffmpeg_has("encoders", "libx265"), reason="no libx265")
def test_an_mp4s_text_captions_reach_the_packager(tmp_path: Path) -> None:
    """An MP4's captions (mov_text) cannot be copied into Matroska: they are
    written into prepared.mkv as SubRip, in order, with their languages and
    their text, so the packager has them as any other text subtitle."""
    en, de = tmp_path / "en.srt", tmp_path / "de.srt"
    en.write_text("1\n00:00:01,000 --> 00:00:03,000\nHello\n")
    de.write_text("1\n00:00:01,000 --> 00:00:03,000\nHallo\n")
    src = tmp_path / "captions.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24000/1001:duration=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
        "-i", str(en), "-i", str(de),
        "-map", "0:v", "-map", "1:a", "-map", "2", "-map", "3",
        "-c:v", "mpeg4", "-q:v", "4", "-c:a", "aac", "-c:s", "mov_text",
        "-metadata:s:s:0", "language=eng", "-metadata:s:s:1", "language=deu",
        str(src),
    ], check=True, stdin=subprocess.DEVNULL)
    captions = [s["codec_name"] for s in _streams(src) if s["codec_type"] == "subtitle"]
    assert captions == ["mov_text", "mov_text"]

    ok, client, inbox = _run(tmp_path, src, "source", segment_seconds=2)
    assert ok and client.steps[-1][0] == "done"
    subs = [s for s in _streams(inbox / "prepared.mkv") if s["codec_type"] == "subtitle"]
    assert [s["codec_name"] for s in subs] == ["subrip", "subrip"]
    assert [s["tags"]["language"] for s in subs] == ["eng", "deu"]
    text = [subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(inbox / "prepared.mkv"),
         "-map", f"0:s:{i}", "-f", "srt", "-"],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    ).stdout for i in range(2)]
    assert "Hello" in text[0] and "Hallo" in text[1]


@pytest.mark.skipif(not _ffmpeg_has("encoders", "libx265"), reason="no libx265")
def test_cpu_exotic_source_encodes_hevc_with_fixed_interval(tmp_path: Path) -> None:
    src = _make_clip(tmp_path / "mpeg4.mkv", ["-c:v", "mpeg4", "-q:v", "4", "-g", "100"])
    ok, client, inbox = _run(tmp_path, src, "source,360p", segment_seconds=2)
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    assert "profile=x265-720p" in details and "kf=interval/2s" in details

    prepared = _streams(inbox / "prepared.mkv")
    assert [(s["codec_type"], s["codec_name"]) for s in prepared] == [
        ("video", "hevc"), ("audio", "aac"), ("subtitle", "subrip"),
    ]
    assert prepared[1]["channels"] == 6  # audio copied untouched

    expected = _interval_keyframes(inbox / "prepared.mkv", 2)
    assert len(expected) == 5  # 10 s clip, IDR every 2 s
    assert _keyframes(inbox / "prepared.mkv") == expected
    assert _keyframes(inbox / "v1.mkv") == expected
    contract = json.loads((inbox / "renditions.json").read_text())
    assert contract["keyframes"] == "interval"
    assert [v["encoder"] for v in contract["video"]] == ["libx265", "libx264"]
    # Audio was shifted with the video, not left behind: the copied track
    # starts where the source's earliest stream started on the new timeline.
    audio_start = float(prepared[1].get("start_time") or 0.0)
    assert audio_start == pytest.approx(0.0, abs=0.002)


@pytest.mark.skipif(
    not (_ffmpeg_has("filters", "zscale") and _ffmpeg_has("encoders", "libx265")),
    reason="needs zscale (libzimg) + libx265",
)
def test_hdr_source_gets_a_tonemapped_sdr_h264_rung(tmp_path: Path) -> None:
    src = _make_clip(
        tmp_path / "hdr.mkv",
        ["-c:v", "libx265", "-preset", "ultrafast",
         "-x265-params", "keyint=48:log-level=error:colorprim=bt2020:transfer=smpte2084"
                         ":colormatrix=bt2020nc"],
        seconds=4, vf="format=yuv420p10le",
        extra=["-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc"],
    )
    ok, _client, inbox = _run(tmp_path, src, "source,360p")
    assert ok
    [video] = [s for s in _streams(inbox / "v1.mkv") if s["codec_type"] == "video"]
    assert (video["codec_name"], video["pix_fmt"]) == ("h264", "yuv420p")
    assert video.get("color_transfer") == "bt709"
    contract = json.loads((inbox / "renditions.json").read_text())
    assert [v["hdr"] for v in contract["video"]] == [True, False]


def test_failed_encode_leaves_no_handoff(tmp_path: Path) -> None:
    bogus = tmp_path / "not-a-video.mkv"
    bogus.write_bytes(b"\x1a\x45\xdf\xa3 definitely not matroska")
    ok, client, inbox = _run(tmp_path, bogus, "source,360p")
    assert not ok
    assert client.steps[-1][0] == "failed"
    assert not inbox.exists()


# --------------------------------------------------------------- extras
EXTRA_ID = "1b5c2a8e-0000-4000-8000-0000000000e1"
PARENT_ID = "ea886f9b-0d06-4f0f-babb-d2a1162f9b01"
EXTRAS_TOPIC = "stube.catalog.extra.transcoded"


class StubExtrasCatalog:
    """The extras' worker protocol: one extra's record, and step writes.
    With `inbox`, the record is the v2 layout's and names that inbox."""

    def __init__(self, path: Path, inbox: Path | None = None) -> None:
        library = None if inbox is None else LibraryRecord(contract=1, inbox_dir=str(inbox))
        self.extra = ClaimedExtra(id=EXTRA_ID, parent_id=PARENT_ID, kind="trailer",
                                  title="Trailer", path=str(path), state="queued",
                                  library=library)
        self.steps: list[tuple[str, dict]] = []

    def get_extra(self, extra_id: str) -> ClaimedExtra | None:
        return self.extra if extra_id == EXTRA_ID else None

    def upsert_extra_step(self, _extra_id: str, status: str, **kw: object) -> None:
        self.steps.append((status, kw))


class StubProducer:
    def __init__(self) -> None:
        self.produced: list[tuple[str, str, dict]] = []

    def produce(self, topic: str, key: bytes, value: bytes, on_delivery) -> None:
        self.produced.append((topic, key.decode(), json.loads(value)))
        on_delivery(None, None)

    def flush(self, *_args: object) -> int:
        return 0


def _run_extra(tmp_path: Path, src: Path, *, ladder: str = DEFAULT_EXTRA_LADDER,
               inbox: Path | None = None) -> tuple[StubExtrasCatalog, StubProducer, Path]:
    """One catalog.extra.queued trigger through the extras handler, on the
    extras' default ladder (or `ladder`) and the CPU encoders. With
    `inbox`, the record is the v2 layout's, naming that inbox."""
    cfg = EncodeSettings(
        ladder=tuple(parse_ladder(ladder)), encoders=CPU_ENCODERS,
        x264_preset="ultrafast", x265_preset="ultrafast",
    )
    catalog, producer = StubExtrasCatalog(src, inbox), StubProducer()
    store = inbox.parents[1] if inbox else tmp_path / "packages"
    store.mkdir(parents=True, exist_ok=True)
    trigger = {"eventId": "9f2b", "extraId": EXTRA_ID, "parentId": PARENT_ID, "type": "extra",
               "kind": "trailer", "step": "transcode", "status": "queued", "source": "api"}
    extras._handle_extra(EXTRA_ID, trigger, catalog, producer, EXTRAS_TOPIC,  # type: ignore[arg-type]
                         tmp_path / "packages", cfg)
    return catalog, producer, inbox or tmp_path / "packages" / "_inbox" / f"extra-{EXTRA_ID}"


def _passed_on(producer: StubProducer) -> None:
    [(topic, key, event)] = producer.produced
    assert (topic, key) == (EXTRAS_TOPIC, EXTRA_ID)
    assert "itemId" not in event
    assert {k: event[k] for k in ("extraId", "parentId", "type", "kind", "step", "status",
                                  "source")} == {
        "extraId": EXTRA_ID, "parentId": PARENT_ID, "type": "extra", "kind": "trailer",
        "step": "package", "status": "queued", "source": "transcoder"}


def test_extra_720p_h264_is_a_copy_and_a_480p_encode(tmp_path: Path, h264_clip: Path) -> None:
    catalog, producer, inbox = _run_extra(tmp_path, h264_clip)
    assert [status for status, _ in catalog.steps] == ["in_progress", "done"]
    assert "ladder=v0:copy:1280x720,v1:libx264:854x480" in str(catalog.steps[-1][1]["details"])
    # The extra's inbox only, never one named like an item's.
    assert [p.name for p in (tmp_path / "packages" / "_inbox").iterdir()] == [f"extra-{EXTRA_ID}"]
    assert sorted(p.name for p in inbox.iterdir()) == ["renditions.json", "v1.mkv"]

    # The unchanged contract, named after the extra.
    contract = json.loads((inbox / "renditions.json").read_text())
    assert (contract["version"], contract["itemId"], contract["keyframes"]) == (
        1, EXTRA_ID, "source")
    assert [(v["id"], v["mode"], v["file"], v["codec"], v["encoder"], v["width"], v["height"])
            for v in contract["video"]] == [
        ("v0", "copy", None, "h264", "copy", 1280, 720),
        ("v1", "encode", "v1.mkv", "h264", "libx264", 854, 480),
    ]
    # The 480p rung cuts where the copied source does.
    offset = contract["timestampOffset"]
    source_kf = [round(t + offset, 3) for t in _keyframes(h264_clip)]
    assert _keyframes(inbox / "v1.mkv") == pytest.approx(source_kf, abs=0.002)
    assert [s["codec_type"] for s in _streams(inbox / "v1.mkv")] == ["video"]
    _passed_on(producer)


@pytest.mark.skipif(not _ffmpeg_has("encoders", "libvpx-vp9"), reason="no libvpx-vp9")
def test_extra_480p_vp9_is_one_h264_encode_with_its_tracks(tmp_path: Path) -> None:
    src = _make_clip(tmp_path / "vp9.mkv", ["-c:v", "libvpx-vp9", "-deadline", "realtime",
                                            "-cpu-used", "8", "-b:v", "400k"], size="854x480")
    catalog, producer, inbox = _run_extra(tmp_path, src)
    assert [status for status, _ in catalog.steps] == ["in_progress", "done"]
    assert sorted(p.name for p in inbox.iterdir()) == ["prepared.mkv", "renditions.json"]

    prepared = _streams(inbox / "prepared.mkv")
    assert [(s["codec_type"], s["codec_name"]) for s in prepared] == [
        ("video", "h264"), ("audio", "aac"), ("subtitle", "subrip")]
    assert (prepared[0]["width"], prepared[0]["height"], prepared[0]["pix_fmt"]) == (
        854, 480, "yuv420p")
    contract = json.loads((inbox / "renditions.json").read_text())
    assert contract["source"]["codec"] == "vp9"
    assert contract["keyframes"] == "interval"
    assert [(v["id"], v["mode"], v["file"], v["width"], v["height"])
            for v in contract["video"]] == [("v0", "encode", "prepared.mkv", 854, 480)]
    expected = _interval_keyframes(inbox / "prepared.mkv", 6)
    assert len(expected) == 2  # 10 s clip, an IDR every 6 s
    assert _keyframes(inbox / "prepared.mkv") == expected
    _passed_on(producer)


def test_extra_small_h264_needs_no_encode(tmp_path: Path) -> None:
    # 640x360 H.264 already fits both rungs: the packager packages the
    # original, so the inbox stays empty and the step is not_applicable.
    src = _make_clip(tmp_path / "small.mp4", ["-c:v", "libx264", "-preset", "ultrafast"],
                     seconds=2, size="640x360", extra=["-sn"])
    catalog, producer, inbox = _run_extra(tmp_path, src)
    assert [status for status, _ in catalog.steps] == ["in_progress", "not_applicable"]
    assert "reason=source_already_h264" in str(catalog.steps[-1][1]["details"])
    assert not inbox.exists() or not any(inbox.iterdir())
    _passed_on(producer)


# ------------------------------------------------------------- HEVC only
# LADDER=source:hevc (EXTRA_LADDER alike): one HEVC rendition at the
# source's own size — the source copied when it is HEVC, else one encode,
# here libx265 (the CPU encoders), where the default ladder would pass a
# browser-friendly H.264 source through.
HEVC_ONLY = "source:hevc"
ITEMS_TOPIC = "stube.catalog.item.transcoded"
needs_x265 = pytest.mark.skipif(not _ffmpeg_has("encoders", "libx265"), reason="no libx265")


# Wide-gamut SDR: BT.2020 primaries and matrix with the BT.2020 SDR
# transfer, the tags a 10-bit SDR source keeps through its encode.
BT2020_SDR = "setparams=color_primaries=bt2020:color_trc=bt2020-10:colorspace=bt2020nc"
BT2020_SDR_TAGS = {"color_primaries": "bt2020", "color_transfer": "bt2020-10",
                   "color_space": "bt2020nc"}


def _colours(path: Path) -> dict[str, str | None]:
    video = _streams(path)[0]
    return {k: video.get(k) for k in BT2020_SDR_TAGS}


def _one_hevc_encode(inbox: Path, item_id: str, *, size: tuple[int, int] = (1280, 720),
                     pix_fmt: str = "yuv420p", profile: str = "Main") -> dict:
    """The handoff of a single HEVC encode, checked; its contract."""
    assert sorted(p.name for p in inbox.iterdir()) == ["prepared.mkv", "renditions.json"]
    prepared = _streams(inbox / "prepared.mkv")
    assert [(s["codec_type"], s["codec_name"]) for s in prepared] == [
        ("video", "hevc"), ("audio", "aac"), ("subtitle", "subrip")]
    assert (prepared[0]["width"], prepared[0]["height"], prepared[0]["pix_fmt"],
            prepared[0]["profile"]) == (*size, pix_fmt, profile)
    assert prepared[1]["channels"] == 6  # audio copied untouched
    contract = json.loads((inbox / "renditions.json").read_text())
    assert (contract["version"], contract["itemId"], contract["keyframes"]) == (
        1, item_id, "interval")
    assert [(v["id"], v["mode"], v["file"], v["codec"], v["encoder"], v["width"], v["height"],
             v["carries"]) for v in contract["video"]] == [
        ("v0", "encode", "prepared.mkv", "hevc", "libx265", *size,
         ["video", "audio", "subtitles"])]
    return contract


@needs_x265
def test_hevc_only_encodes_browser_friendly_h264_once(tmp_path: Path, h264_clip: Path) -> None:
    # The same clip the default ladder passes through on a CPU
    # (test_cpu_default_passes_h264_through).
    ok, client, inbox = _run(tmp_path, h264_clip, HEVC_ONLY)
    assert ok and [status for status, _ in client.steps] == ["in_progress", "done"]
    details = str(client.steps[-1][1]["details"])
    assert "src_codec=h264" in details and "ladder=v0:libx265:1280x720" in details
    assert "kf=interval/6s" in details
    contract = _one_hevc_encode(inbox, ITEM_ID)
    assert contract["source"]["codec"] == "h264"
    # An IDR every 6 s on the file's own timeline: 0 and 6.006 in 10 s.
    expected = _interval_keyframes(inbox / "prepared.mkv", 6)
    assert len(expected) == 2
    assert _keyframes(inbox / "prepared.mkv") == expected


@pytest.mark.skipif(not (_encodes("libx264", "yuv420p10le") and _encodes("libx265", "yuv420p10le")),
                    reason="needs a 10-bit libx264 + libx265")
def test_hevc_only_encodes_hi10p_h264_once_to_main10_sdr(tmp_path: Path) -> None:
    # High 10 H.264 decodes almost nowhere in hardware: never a copy. Its
    # 10 bits are kept (Main 10), and so is its BT.2020 SDR tagging.
    src = _make_clip(tmp_path / "hi10p.mkv", ["-c:v", "libx264", "-preset", "ultrafast"],
                     seconds=2, vf=f"format=yuv420p10le,{BT2020_SDR}")
    assert _streams(src)[0]["profile"] == "High 10"
    assert _colours(src) == BT2020_SDR_TAGS
    ok, client, inbox = _run(tmp_path, src, HEVC_ONLY)
    assert ok and client.steps[-1][0] == "done"
    _one_hevc_encode(inbox, ITEM_ID, pix_fmt="yuv420p10le", profile="Main 10")
    assert _colours(inbox / "prepared.mkv") == BT2020_SDR_TAGS


@needs_x265
@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_hevc_only_copies_an_hevc_source(tmp_path: Path, pix_fmt: str) -> None:
    if not _encodes("libx265", pix_fmt):
        pytest.skip(f"libx265 without {pix_fmt}")
    src = _make_clip(tmp_path / "hevc.mkv",
                     ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error"],
                     seconds=2, vf=f"format={pix_fmt}")
    ok, client, inbox = _run(tmp_path, src, HEVC_ONLY)
    assert ok and [status for status, _ in client.steps] == ["in_progress", "not_applicable"]
    assert "reason=source_already_hevc:hevc" in str(client.steps[-1][1]["details"])
    # The packager packages the original's HEVC: no handoff.
    assert not inbox.exists() or not any(inbox.iterdir())


class StubV2Catalog:
    """An item's worker protocol on the v2 library layout: a record whose
    library block names the inbox, no step finished yet, step writes."""

    def __init__(self, src: Path, inbox: Path) -> None:
        self.item = ClaimedItem(id=ITEM_ID, type="movie", title="clip", year=None,
                                duration_ms=None, path=str(src),
                                library=LibraryRecord(contract=1, inbox_dir=str(inbox)))
        self.steps: list[tuple[str, dict]] = []

    def get_item(self, item_id: str) -> ClaimedItem | None:
        return self.item if item_id == ITEM_ID else None

    def get_steps(self, _item_id: str) -> dict[str, str]:
        return {}

    def upsert_step(self, _item_id: str, status: str, **kw: object) -> None:
        self.steps.append((status, kw))


def _tree(root: Path) -> list[str]:
    return [p.relative_to(root).as_posix() for p in sorted(root.rglob("*"))]


@needs_x265
def test_hevc_only_item_on_the_v2_layout_hands_off_into_its_records_inbox(
    tmp_path: Path, h264_clip: Path,
) -> None:
    work_inbox = tmp_path / "katalog" / ".work" / "inbox"
    work_inbox.mkdir(parents=True)          # the catalog makes the work tree
    catalog, producer = StubV2Catalog(h264_clip, work_inbox / ITEM_ID), StubProducer()
    cfg = EncodeSettings(ladder=tuple(parse_ladder(HEVC_ONLY)), encoders=CPU_ENCODERS,
                         x265_preset="ultrafast")
    worker._handle_item(ITEM_ID, "movie", catalog, producer, ITEMS_TOPIC,  # type: ignore[arg-type]
                        tmp_path / "packages", cfg)
    assert [status for status, _ in catalog.steps] == ["in_progress", "done"]
    # Only the record's inbox is written; nothing under the legacy root.
    assert not (tmp_path / "packages").exists()
    assert _tree(work_inbox) == [ITEM_ID, f"{ITEM_ID}/prepared.mkv",
                                 f"{ITEM_ID}/renditions.json"]
    _one_hevc_encode(work_inbox / ITEM_ID, ITEM_ID)
    [(topic, key, event)] = producer.produced
    assert (topic, key, event["itemId"], event["step"]) == (ITEMS_TOPIC, ITEM_ID, ITEM_ID,
                                                            "package")


@needs_x265
def test_hevc_only_extra_on_the_v2_layout_hands_off_into_its_records_inbox(
    tmp_path: Path, h264_clip: Path,
) -> None:
    work_inbox = tmp_path / "katalog" / ".work" / "inbox"
    catalog, producer, inbox = _run_extra(tmp_path, h264_clip, ladder=HEVC_ONLY,
                                          inbox=work_inbox / f"extra-{EXTRA_ID}")
    assert [status for status, _ in catalog.steps] == ["in_progress", "done"]
    assert "ladder=v0:libx265:1280x720" in str(catalog.steps[-1][1]["details"])
    assert not (tmp_path / "packages").exists()
    assert _tree(work_inbox) == [f"extra-{EXTRA_ID}", f"extra-{EXTRA_ID}/prepared.mkv",
                                 f"extra-{EXTRA_ID}/renditions.json"]
    # The unchanged contract, named after the extra.
    _one_hevc_encode(inbox, EXTRA_ID)
    _passed_on(producer)


# ----------------------------------- bit depth, the HEVC copy rule, Dolby Vision
X265 = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error"]
needs_10bit_x265 = pytest.mark.skipif(not _encodes("libx265", "yuv420p10le"),
                                      reason="needs a 10-bit libx265")


@pytest.mark.parametrize(("name", "vcodec", "encoder"), [
    ("av1-10.mkv", ["-c:v", "libsvtav1", "-preset", "12"], "libsvtav1"),
    ("vp9-10.mkv", ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8",
                    "-b:v", "300k"], "libvpx-vp9"),
])
def test_a_10bit_sdr_av1_or_vp9_becomes_main10_with_its_colour_tags(
    tmp_path: Path, name: str, vcodec: list[str], encoder: str,
) -> None:
    if not (_encodes(encoder, "yuv420p10le") and _encodes("libx265", "yuv420p10le")):
        pytest.skip(f"needs a 10-bit {encoder} + libx265")
    src = _make_clip(tmp_path / name, vcodec, seconds=2, size="320x240",
                     vf=f"format=yuv420p10le,{BT2020_SDR}")
    assert _colours(src) == BT2020_SDR_TAGS
    ok, client, inbox = _run(tmp_path, src, HEVC_ONLY)
    assert ok and client.steps[-1][0] == "done"
    _one_hevc_encode(inbox, ITEM_ID, size=(320, 240), pix_fmt="yuv420p10le", profile="Main 10")
    assert _colours(inbox / "prepared.mkv") == BT2020_SDR_TAGS


@pytest.mark.parametrize(("pix_fmt", "out_fmt", "out_profile"), [
    ("yuv422p10le", "yuv420p10le", "Main 10"),
    ("yuv420p12le", "yuv420p10le", "Main 10"),
    ("yuv444p", "yuv420p", "Main"),
])
def test_hevc_that_is_not_main_or_main10_420_is_reencoded(
    tmp_path: Path, pix_fmt: str, out_fmt: str, out_profile: str,
) -> None:
    # The default ladder, which copies HEVC Main and Main 10: a Rext 4:2:2,
    # 12-bit or 4:4:4 one is encoded to 4:2:0 at its size instead, its
    # bits kept up to 10 and its colour tags with it.
    if not (_encodes("libx265", pix_fmt) and _encodes("libx265", "yuv420p10le")):
        pytest.skip(f"needs libx265 with {pix_fmt}")
    src = _make_clip(tmp_path / "rext.mkv", X265, seconds=2, size="320x240",
                     vf=f"format={pix_fmt},{BT2020_SDR}")
    assert (_streams(src)[0]["profile"], _streams(src)[0]["pix_fmt"]) == ("Rext", pix_fmt)
    ok, client, inbox = _run(tmp_path, src, "")
    assert ok and [status for status, _ in client.steps] == ["in_progress", "done"]
    _one_hevc_encode(inbox, ITEM_ID, size=(320, 240), pix_fmt=out_fmt, profile=out_profile)
    assert _colours(inbox / "prepared.mkv") == BT2020_SDR_TAGS


def _dovi_record(profile: int, compat: int, level: int = 6, el: bool = False) -> bytes:
    """A Dolby Vision decoder configuration record (24 bytes: version 1.0,
    the RPU and the base layer present, the enhancement layer when `el`)."""
    flags = (profile << 9) | (level << 3) | 0b100 | (int(el) << 1) | 1
    return bytes([1, 0]) + struct.pack(">HI", flags, compat << 28) + bytes(16)


def _with_dolby_vision(src: Path, dst: Path, *, profile: int, compat: int,
                       entry: str | None = None, el: bool = False) -> Path:
    """`src`, an MP4 whose moov follows its mdat (as ffmpeg writes one),
    with a Dolby Vision configuration record in its video sample entry
    (dvcC up to profile 7, dvvC above), and that entry renamed to `entry`
    (dvh1 for profile 5). The boxes on the way grow by the record; mdat
    does not move, so no chunk offset changes."""
    data = bytearray(src.read_bytes())

    def boxes(start: int, end: int):
        pos = start
        while pos + 8 <= end:
            size, kind = struct.unpack(">I4s", data[pos:pos + 8])
            assert size >= 8, "no 64-bit or open-ended boxes here"
            yield kind, pos, size
            pos += size

    def child(box: tuple[int, int], kind: bytes) -> tuple[int, int]:
        return next((p, s) for k, p, s in boxes(box[0] + 8, sum(box)) if k == kind)

    top = {k: (p, s) for k, p, s in boxes(0, len(data))}
    moov = top[b"moov"]
    assert top[b"mdat"][0] < moov[0], "the moov must follow the mdat"
    for kind, start, size in boxes(moov[0] + 8, sum(moov)):
        mdia = child((start, size), b"mdia") if kind == b"trak" else None
        if mdia and data[child(mdia, b"hdlr")[0] + 16:child(mdia, b"hdlr")[0] + 20] == b"vide":
            trak = (start, size)
            break
    else:
        raise AssertionError("no video track")
    minf = child(mdia, b"minf")
    stbl = child(minf, b"stbl")
    stsd = child(stbl, b"stsd")
    sample_entry = (stsd[0] + 16, struct.unpack(">I", data[stsd[0] + 16:stsd[0] + 20])[0])
    record = _dovi_record(profile, compat, el=el)
    box = struct.pack(">I4s", 8 + len(record), b"dvcC" if profile <= 7 else b"dvvC") + record
    data[sum(sample_entry):sum(sample_entry)] = box
    for start, size in (moov, trak, mdia, minf, stbl, stsd, sample_entry):
        struct.pack_into(">I", data, start, size + len(box))
    if entry:
        data[sample_entry[0] + 4:sample_entry[0] + 8] = entry.encode()
    dst.write_bytes(data)
    return dst


def _dv_clip(tmp_path: Path, profile: int, compat: int, entry: str | None = None) -> Path:
    """A 2 s HEVC Main 10 PQ MP4 carrying a Dolby Vision record that the
    real ffprobe reads back."""
    base = _make_clip(tmp_path / "hevc10.mp4", [*X265, "-tag:v", "hvc1"], seconds=2,
                      size="320x240", extra=["-sn"],
                      vf="format=yuv420p10le,setparams=color_primaries=bt2020"
                         ":color_trc=smpte2084:colorspace=bt2020nc")
    dv = _with_dolby_vision(base, tmp_path / f"dv{profile}.{compat}.mp4", profile=profile,
                            compat=compat, entry=entry)
    video = _streams(dv)[0]
    [record] = [sd for sd in video.get("side_data_list", [])
                if sd.get("side_data_type") == "DOVI configuration record"]
    assert (record["dv_profile"], record["dv_bl_signal_compatibility_id"]) == (profile, compat)
    assert video["codec_tag_string"] == (entry or "hvc1")
    return dv


@needs_10bit_x265
@pytest.mark.parametrize("ladder", ["", HEVC_ONLY])
def test_dolby_vision_5_without_a_vulkan_device_fails_the_step_and_keeps_the_original(
    tmp_path: Path, ladder: str,
) -> None:
    src = _dv_clip(tmp_path, 5, 0, "dvh1")
    before = src.read_bytes()
    ok, client, inbox = _run(tmp_path, src, ladder)
    assert not ok
    assert [status for status, _ in client.steps] == ["in_progress", "failed"]
    # No Vulkan device (none given here): fail closed.
    assert client.steps[-1][1]["error"] == (
        "Dolby Vision profile 5 is reshaped to HDR10 on a Vulkan device, and this host has "
        "none (no Vulkan preflight was run); kept the original")
    assert not inbox.exists()
    assert src.read_bytes() == before


@needs_10bit_x265
@pytest.mark.parametrize("ladder", ["", HEVC_ONLY])
def test_dolby_vision_5_without_its_rpus_is_not_encoded(tmp_path: Path, ladder: str) -> None:
    # A host with a Vulkan device, and a profile 5 record over pictures
    # that carry no RPU: the real decoder hands on no Dolby Vision
    # metadata, so nothing is encoded (no device is ever opened).
    src = _dv_clip(tmp_path, 5, 0, "dvh1")
    before = src.read_bytes()
    device = VulkanDevice(index="0", name="a GPU", loader="1.3.204", error="")
    ok, client, inbox = _run(tmp_path, src, ladder, vulkan=device)
    assert not ok
    assert [status for status, _ in client.steps] == ["in_progress", "failed"]
    assert re.fullmatch(
        r"Dolby Vision profile 5: 0 of the first [1-8] decoded frames carry the RPU that "
        r"libplacebo reshapes them with; kept the original", client.steps[-1][1]["error"])
    assert not inbox.exists()
    assert src.read_bytes() == before


@needs_10bit_x265
def test_dolby_vision_8_1_is_copied(tmp_path: Path) -> None:
    src = _dv_clip(tmp_path, 8, 1)
    ok, client, inbox = _run(tmp_path, src, HEVC_ONLY)
    assert ok and [status for status, _ in client.steps] == ["in_progress", "not_applicable"]
    assert "reason=source_already_hevc:hevc" in str(client.steps[-1][1]["details"])
    assert not inbox.exists() or not any(inbox.iterdir())


@needs_10bit_x265
def test_dolby_vision_5_on_the_v2_layout_writes_nothing_and_sends_no_event(
    tmp_path: Path,
) -> None:
    src = _dv_clip(tmp_path, 5, 0, "dvh1")
    root = tmp_path / "katalog"
    (root / ".work").mkdir(parents=True)
    catalog, producer = StubV2Catalog(src, root / ".work" / "inbox" / ITEM_ID), StubProducer()
    cfg = EncodeSettings(ladder=tuple(parse_ladder(HEVC_ONLY)), encoders=CPU_ENCODERS,
                         x265_preset="ultrafast")
    worker._handle_item(ITEM_ID, "movie", catalog, producer, ITEMS_TOPIC,  # type: ignore[arg-type]
                        tmp_path / "packages", cfg)
    assert [status for status, _ in catalog.steps] == ["in_progress", "failed"]
    assert producer.produced == []
    assert _tree(root) == [".work"] and not (tmp_path / "packages").exists()


# ----------------------------------------- Dolby Vision 5, reshaped
DOVI5_SAMPLE = os.environ.get("TRANSCODER_DOVI5_SAMPLE", "")
# The pictures as an SDR screen would show them: tone-mapped (statically,
# so the same picture always gives the same frame) to BT.709.
VIEW = ("zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,"
        "zscale=p=709:t=709:m=709:r=full,format=gbrp")
# And as a device without Dolby Vision shows the source's own pixels.
AS_IS = "zscale=pin=709:tin=709:min=709:rin=full:p=709:t=709:m=709:r=full,format=gbrp"


@pytest.fixture(scope="module")
def vulkan() -> VulkanDevice:
    if not (_ffmpeg_has("filters", "libplacebo") and _ffmpeg_has("filters", "zscale")):
        pytest.skip("needs an ffmpeg with the libplacebo and zscale filters")
    device = vulkan_preflight(allow_software=True)
    if not device.ok:
        pytest.skip(f"no Vulkan device: {device.error}")
    return device


@pytest.fixture(scope="module")
def dv5_clip(tmp_path_factory) -> Path:
    """2 s of the Dolby Vision 5 file TRANSCODER_DOVI5_SAMPLE names, its
    video and first audio track copied (the record and the RPUs with
    them)."""
    if not DOVI5_SAMPLE:
        pytest.skip("TRANSCODER_DOVI5_SAMPLE names no Dolby Vision 5 file")
    clip = tmp_path_factory.mktemp("dv5") / "dv5.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", DOVI5_SAMPLE, "-map", "0:v:0", "-map", "0:a:0?", "-t", "2",
                    "-c", "copy", str(clip)], check=True, stdin=subprocess.DEVNULL)
    assert SourceInfo.from_probe(ffprobe(clip)).dovi_reshape
    return clip


def _frame(path: Path, vf: str, out: Path, *, vulkan: VulkanDevice | None = None) -> Path:
    """Frame 24 of `path`'s video through `vf`, as a PNG."""
    device = ["-init_hw_device", f"vulkan=vk:{vulkan.index}" if vulkan.index else "vulkan=vk",
              "-filter_hw_device", "vk"] if vulkan else []
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *device,
                    "-i", str(path), "-map", "0:v:0", "-vf", f"select=eq(n\\,24),{vf}",
                    "-frames:v", "1", "-update", "1", str(out)],
                   check=True, stdin=subprocess.DEVNULL)
    return out


def _psnr(a: Path, b: Path) -> float:
    err = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(a), "-i", str(b),
                          "-lavfi", "[0][1]psnr", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stderr
    return float(re.findall(r"average:([\d.]+|inf)", err)[-1])


@needs_10bit_x265
@pytest.mark.parametrize("ladder", ["", "source,360p"])
def test_dolby_vision_5_is_reshaped_to_hdr10(
    tmp_path: Path, vulkan: VulkanDevice, dv5_clip: Path, ladder: str,
) -> None:
    ok, client, inbox = _run(tmp_path, dv5_clip, ladder, item_type="episode", vulkan=vulkan)
    assert ok and [status for status, _ in client.steps] == ["in_progress", "done"]
    assert "reshape=dolby_vision_5:hdr10" in str(client.steps[-1][1]["details"])
    video = _streams(inbox / "prepared.mkv")[0]
    assert (video["codec_name"], video["profile"], video["pix_fmt"]) == (
        "hevc", "Main 10", "yuv420p10le")
    assert {k: video.get(k) for k in ("color_primaries", "color_transfer", "color_space",
                                      "color_range")} == {
        "color_primaries": "bt2020", "color_transfer": "smpte2084", "color_space": "bt2020nc",
        "color_range": "tv"}
    assert not [sd for sd in video.get("side_data_list", [])
                if "DOVI" in sd.get("side_data_type", "")]
    contract = json.loads((inbox / "renditions.json").read_text())
    assert contract["source"]["hdr"] is True
    if ladder:
        low = _streams(inbox / "v1.mkv")[0]
        assert (low["codec_name"], low.get("color_transfer")) == ("h264", "bt709")
        assert [v["hdr"] for v in contract["video"]] == [True, False]
    # The colours: a frame of the encode is the source's own picture with
    # its RPU applied (an encode's loss away) and nothing like the source's
    # pixels as they are, which is how the wrong colours looked.
    ref = _frame(dv5_clip, f"{DOVI_RESHAPE_CHAIN.format(fmt='yuv420p10le')},{VIEW}",
                 tmp_path / "ref.png", vulkan=vulkan)
    after = _frame(inbox / "prepared.mkv", VIEW, tmp_path / "after.png")
    as_is = _frame(dv5_clip, AS_IS, tmp_path / "as_is.png")
    assert _psnr(after, ref) > 30
    assert _psnr(as_is, ref) < 20


# ------------------------------------------- HDR10 static metadata
MASTER_DISPLAY = "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)"
HDR10_X265 = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
              f"log-level=error:hdr10=1:repeat-headers=1:master-display={MASTER_DISPLAY}"
              ":max-cll=1000,400:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
              "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc"]
MASTERING, LIGHT_LEVEL = "Mastering display metadata", "Content light level metadata"
# The SEI payload types of the two, in HEVC.
SEI_MASTERING, SEI_LIGHT_LEVEL = 137, 144


def _nal_units(path: Path) -> list[bytes]:
    """The video's HEVC NAL units, as ffmpeg writes them out of the file in
    Annex B (start codes between them; a 4-byte one's first zero stripped
    from the unit before it)."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
                          "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", "-"],
                         capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return [unit.rstrip(b"\0") for unit in raw.split(b"\0\0\1")[1:] if unit]


def _nal_type(unit: bytes) -> int:
    return unit[0] >> 1 & 0x3F


def _sei_payload_types(units: list[bytes]) -> set[int]:
    """The payload types of the SEI messages (prefix and suffix SEI units)."""
    types: set[int] = set()
    for unit in units:
        if len(unit) < 3 or _nal_type(unit) not in (39, 40):
            continue
        rbsp, zeros = bytearray(), 0
        for byte in unit[2:]:
            if zeros >= 2 and byte == 3:  # emulation prevention
                zeros = 0
                continue
            rbsp.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        i = 0
        while i < len(rbsp) and rbsp[i] != 0x80:
            payload_type = size = 0
            while rbsp[i] == 0xFF:
                payload_type, i = payload_type + 255, i + 1
            payload_type, i = payload_type + rbsp[i], i + 1
            while rbsp[i] == 0xFF:
                size, i = size + 255, i + 1
            size, i = size + rbsp[i], i + 1
            types.add(payload_type)
            i += size
    return types


def _stream_side_data(path: Path) -> dict[str, dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream_side_data", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    return {sd["side_data_type"]: {k: v for k, v in sd.items() if k != "side_data_type"}
            for sd in stream.get("side_data_list", [])}


def _hdr10_clip(tmp_path: Path) -> Path:
    """2 s of HDR10 HEVC Main 10 with its static metadata in both places, as
    a remux of a disc has it: the two SEI messages in the bitstream, and the
    track's Colour element (an encode of an encode, which ffmpeg hands the
    first one's on to)."""
    sei = _make_clip(tmp_path / "sei.mkv", HDR10_X265, seconds=2, size="320x240",
                     vf="format=yuv420p10le")
    src = tmp_path / "hdr10.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(sei), "-map", "0", "-c", "copy", *HDR10_X265, str(src)],
                   check=True, stdin=subprocess.DEVNULL)
    assert _sei_payload_types(_nal_units(src)) >= {SEI_MASTERING, SEI_LIGHT_LEVEL}
    assert set(_stream_side_data(src)) == {MASTERING, LIGHT_LEVEL}
    return src


@needs_10bit_x265
def test_an_hdr10_encode_keeps_the_static_metadata(tmp_path: Path) -> None:
    # Above its cap, encoded at its size by libx265 (a host without NVENC):
    # the source's values in the MKV's Colour element and as the two SEI
    # messages in the bitstream. (An NVENC encode carries them in the MKV
    # only: ffmpeg 7.1's hevc_nvenc writes neither SEI; README "Sources".)
    src = _hdr10_clip(tmp_path)
    ok, client, inbox = _run(tmp_path, src, "", caps=Caps(movie_1080=100_000))
    assert ok and client.steps[-1][0] == "done"
    prepared = inbox / "prepared.mkv"
    assert _stream_side_data(prepared) == _stream_side_data(src)
    assert _stream_side_data(prepared)[LIGHT_LEVEL] == {"max_content": 1000, "max_average": 400}
    assert {SEI_MASTERING, SEI_LIGHT_LEVEL} <= _sei_payload_types(_nal_units(prepared))


# ------------------------------------------------------- Dolby Vision 7
# A dual-layer stream of a UHD Blu-ray: an HDR10 base layer, an enhancement
# layer (NAL units of type 63) and an RPU (type 62) after every picture.
# Here the base layer is libx265's (its static metadata in its SEI), without
# B-frames so that its timestamps survive a remux of its Annex B as they
# are, and the two layers are units with payloads no decoder reads.
EL, RPU = 63, 62
BASE_LAYER = [*HDR10_X265[:5], HDR10_X265[5] + ":bframes=0", *HDR10_X265[6:]]


def _with_dovi_units(src: Path, dst: Path, types: tuple[int, ...]) -> Path:
    """`src`'s video as Annex B, with a NAL unit of each of `types` after
    every picture's slices, the last of its access unit."""
    out = bytearray()
    in_picture = False
    for unit in _nal_units(src):
        vcl = _nal_type(unit) < 32
        if in_picture and (not vcl or unit[2] & 0x80):  # first_slice_segment_in_pic
            out += b"".join(b"\0\0\0\1" + bytes([t << 1, 1, 0x19 if t == RPU else 0x01])
                            + b"\x55" * 16 + b"\x80" for t in types)
            in_picture = False
        out += b"\0\0\0\1" + unit
        in_picture = in_picture or vcl
    if in_picture:
        out += b"".join(b"\0\0\0\1" + bytes([t << 1, 1, 0x01]) + b"\x55" * 16 + b"\x80"
                        for t in types)
    dst.write_bytes(out)
    return dst


def _dovi_clip(tmp_path: Path, *, profile: int = 7, compat: int = 6,
               types: tuple[int, ...] = (EL, RPU)) -> Path:
    """2 s of Dolby Vision `profile` in Matroska, with 5.1 audio and a
    SubRip track: the base layer, the units of `types`, the record (an
    enhancement layer's for profile 7)."""
    bl = _make_clip(tmp_path / "bl.mkv", BASE_LAYER, seconds=2, size="320x240",
                    vf="format=yuv420p10le")
    raw = _with_dovi_units(bl, tmp_path / "dv.hevc", types)
    mp4 = tmp_path / "dv.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "hevc", "-framerate", "24000/1001", "-i", str(raw), "-i", str(bl),
                    "-map", "0:v", "-map", "1:a", "-c", "copy", "-tag:v", "hvc1", str(mp4)],
                   check=True, stdin=subprocess.DEVNULL)
    dv = _with_dolby_vision(mp4, tmp_path / f"dv{profile}.mp4", profile=profile, compat=compat,
                            el=EL in types)
    mkv = tmp_path / f"dv{profile}.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(dv), "-i", str(bl), "-map", "0:v", "-map", "0:a", "-map", "1:s",
                    "-c", "copy", str(mkv)], check=True, stdin=subprocess.DEVNULL)
    video = _streams(mkv)[0]
    [record] = [sd for sd in video.get("side_data_list", [])
                if sd.get("side_data_type") == "DOVI configuration record"]
    assert (record["dv_profile"], record["dv_bl_signal_compatibility_id"],
            record["el_present_flag"]) == (profile, compat, int(EL in types))
    assert {_nal_type(u) for u in _nal_units(mkv)} >= set(types)
    return mkv


def _base_layer_of(path: Path) -> None:
    """`path`'s video reads as HDR10 and nothing else: Main 10 tagged PQ,
    BT.2020, limited range, no Dolby Vision record, and in its whole
    bitstream no unit of the enhancement layer or the RPU."""
    video = _streams(path)[0]
    assert (video["codec_name"], video["profile"], video["pix_fmt"]) == (
        "hevc", "Main 10", "yuv420p10le")
    assert {k: video.get(k) for k in ("color_primaries", "color_transfer", "color_space",
                                      "color_range")} == {
        "color_primaries": "bt2020", "color_transfer": "smpte2084", "color_space": "bt2020nc",
        "color_range": "tv"}
    assert "DOVI configuration record" not in _stream_side_data(path)
    assert not {_nal_type(u) for u in _nal_units(path)} & {EL, RPU}


@needs_10bit_x265
@pytest.mark.parametrize("ladder", ["", HEVC_ONLY])
def test_dolby_vision_7_within_its_cap_is_its_base_layer_copied(
    tmp_path: Path, ladder: str,
) -> None:
    src = _dovi_clip(tmp_path)
    ok, client, inbox = _run(tmp_path, src, ladder)
    assert ok and [status for status, _ in client.steps] == ["in_progress", "done"]
    details = str(client.steps[-1][1]["details"])
    assert "base_layer=dolby_vision_7:hdr10" in details and " decode=none " in details
    prepared = inbox / "prepared.mkv"
    _base_layer_of(prepared)
    # The base layer as it is: its static metadata, in its SEI and in the
    # container, its frames and their timestamps, the tracks beside it.
    assert {SEI_MASTERING, SEI_LIGHT_LEVEL} <= _sei_payload_types(_nal_units(prepared))
    assert _stream_side_data(prepared) == {
        k: v for k, v in _stream_side_data(src).items() if k != "DOVI configuration record"}
    contract = json.loads((inbox / "renditions.json").read_text())
    [v0] = contract["video"]
    assert (v0["mode"], v0["encoder"], v0["file"], v0["hdr"]) == ("copy", "copy",
                                                                  "prepared.mkv", True)
    offset = contract["timestampOffset"]
    assert [t for t, _ in _packets(prepared)] == pytest.approx(
        [round(t + offset, 3) for t, _ in _packets(src)], abs=0.002)
    assert _keyframes(prepared) == pytest.approx(
        [round(t + offset, 3) for t in _keyframes(src)], abs=0.002)
    assert [(s["codec_type"], s["codec_name"]) for s in _streams(prepared)] == [
        ("video", "hevc"), ("audio", "aac"), ("subtitle", "subrip")]


@needs_10bit_x265
def test_dolby_vision_7_above_its_cap_is_its_base_layer_encoded(tmp_path: Path) -> None:
    # libx265 here (NVENC on a GPU host): an encode of the base layer alone,
    # its static metadata kept, as any HDR10 encode's.
    src = _dovi_clip(tmp_path)
    ok, client, inbox = _run(tmp_path, src, "", caps=Caps(movie_1080=100_000))
    assert ok and client.steps[-1][0] == "done"
    assert "ladder=v0:libx265:320x240" in str(client.steps[-1][1]["details"])
    prepared = inbox / "prepared.mkv"
    _base_layer_of(prepared)
    assert {SEI_MASTERING, SEI_LIGHT_LEVEL} <= _sei_payload_types(_nal_units(prepared))
    assert len(_packets(prepared)) == len(_packets(src))


@needs_10bit_x265
def test_dolby_vision_8_1_is_its_own_copy_within_its_cap_and_an_hdr10_encode_above(
    tmp_path: Path,
) -> None:
    # Its RPU fits its base layer: the original, as before. Above its cap
    # the encode carries none of it (and no record): HDR10.
    src = _dovi_clip(tmp_path, profile=8, compat=1, types=(RPU,))
    ok, client, inbox = _run(tmp_path / "copy", src, "")
    assert ok and client.steps[-1][0] == "not_applicable"
    ok, client, inbox = _run(tmp_path / "encode", src, "", caps=Caps(movie_1080=100_000))
    assert ok and client.steps[-1][0] == "done"
    _base_layer_of(inbox / "prepared.mkv")


# ------------------------------------------------------------ captions
def _with_captions(tmp_path: Path, *, seconds: int = 2) -> Path:
    """An H.264 clip whose every frame carries an EIA-608 caption in its
    video (an A53 "GA94" cc_data SEI before each slice, as broadcast and
    disc sources have them), in a Matroska file."""
    plain = tmp_path / "plain.h264"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"testsrc2=size=640x360:rate=25:duration={seconds}", "-c:v", "libx264",
         "-preset", "ultrafast", "-x264-params", "slices=1", "-f", "h264", str(plain)],
        check=True, stdin=subprocess.DEVNULL)
    # cc_data: process_cc_data_flag, two field-1 byte pairs (odd parity).
    cc = bytes([0x40 | 2, 0xFF, 0xFC, 0x94, 0x2C, 0xFC, 0xC8, 0x49, 0xFF])
    payload = bytes([0xB5, 0x00, 0x31]) + b"GA94" + bytes([0x03]) + cc
    sei = b"\x00\x00\x00\x01" + bytes([0x06, 0x04, len(payload)]) + payload + b"\x80"
    data, out, pos = plain.read_bytes(), bytearray(), 0
    for m in re.finditer(rb"\x00\x00\x01(.)", data, re.DOTALL):
        start = m.start() - 1 if m.start() and data[m.start() - 1] == 0 else m.start()
        if m.group(1)[0] & 0x1F in (1, 5):  # a slice: one per picture
            out += data[pos:start] + sei
            pos = start
    out += data[pos:]
    raw = tmp_path / "captioned.h264"
    raw.write_bytes(bytes(out))
    clip = tmp_path / "captioned.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-framerate", "25", "-i", str(raw), "-c", "copy", str(clip)],
                   check=True, stdin=subprocess.DEVNULL)
    return clip


def _captioned_frames(path: Path) -> tuple[int, int]:
    """(video frames, those with A53 closed captions)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
         "frame=pts:frame_side_data=side_data_type", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    frames = json.loads(out)["frames"]
    with_cc = [f for f in frames if any("A53" in sd.get("side_data_type", "")
                                        for sd in f.get("side_data_list", []))]
    return len(frames), len(with_cc)


@needs_x265
def test_every_encode_keeps_the_closed_captions_in_the_video(tmp_path: Path) -> None:
    # HEVC only plus a 240p H.264 rung, on the CPU: libx265 (whose -a53cc
    # is off unless named) and libx264, through the split and the scale.
    src = _with_captions(tmp_path)
    frames, with_cc = _captioned_frames(src)
    assert frames == with_cc == 50
    ok, client, inbox = _run(tmp_path, src, "source:hevc,240p")
    assert ok and client.steps[-1][0] == "done"
    for rung, codec in (("prepared.mkv", "hevc"), ("v1.mkv", "h264")):
        assert _streams(inbox / rung)[0]["codec_name"] == codec
        assert _captioned_frames(inbox / rung) == (50, 50), rung


# ------------------------------------------------------------ the cap
LOSSLESS = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error:qp=0"]
LOW = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error:crf=30"]


def _video_mbps(path: Path) -> float:
    """The video stream's average rate in a file, from its packets."""
    sizes = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    duration = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout)["format"]["duration"]
    return sum(int(s) for s in sizes.split()) * 8 / float(duration) / 1_000_000


def _own_mbps(path: Path) -> float:
    """The video stream's own average rate: its packets' bytes over its own
    time, from its first frame to the end of its last."""
    packets = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,duration_time,size", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout)["packets"]
    pts = [float(p["pts_time"]) for p in packets]
    end = max(pts) + max(float(p.get("duration_time") or 0) for p in packets)
    return sum(int(p["size"]) for p in packets) * 8 / (end - min(pts)) / 1_000_000


@pytest.fixture(scope="module")
def hevc_high(tmp_path_factory) -> Path:
    """2 s of lossless 720p HEVC in a file of 3 (its subtitle runs to 3 s):
    about 19 Mbit/s of video over its own 2 s, 12 over the file's 3, above
    a 1080 movie's cap either way. A Matroska file ffmpeg wrote, so no BPS
    tag: its rate is read as the size less the audio, over the video's own
    DURATION."""
    d = tmp_path_factory.mktemp("cap")
    return _make_clip(d / "high.mkv", LOSSLESS, seconds=2)


@pytest.fixture(scope="module")
def hevc_low(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("cap")
    return _make_clip(d / "low.mkv", LOW, seconds=2)


@needs_x265
def test_a_high_bitrate_hevc_movie_is_reencoded_under_its_cap(
    tmp_path: Path, hevc_high: Path,
) -> None:
    assert _video_mbps(hevc_high) > 9
    ok, client, inbox = _run(tmp_path, hevc_high, "")
    assert ok and [status for status, _ in client.steps] == ["in_progress", "done"]
    details = str(client.steps[-1][1]["details"])
    assert "maxrate=8Mbps" in details
    assert re.search(r"rate=\d+\.\dMbps\(size-minus-audio\) cap=movie-1080:8Mbps over=bitrate$",
                     details), details
    _one_hevc_encode(inbox, ITEM_ID)
    assert _video_mbps(inbox / "prepared.mkv") < 8


@needs_x265
def test_a_low_bitrate_hevc_movie_is_copied(tmp_path: Path, hevc_low: Path) -> None:
    assert _video_mbps(hevc_low) < 4
    ok, client, inbox = _run(tmp_path, hevc_low, "source:hevc")
    assert ok and [status for status, _ in client.steps] == ["in_progress", "not_applicable"]
    details = str(client.steps[-1][1]["details"])
    assert "reason=source_already_hevc:hevc" in details and details.endswith("over=-")
    assert not inbox.exists() or not any(inbox.iterdir())


@needs_x265
def test_the_cap_reads_an_mp4_streams_own_bit_rate(tmp_path: Path) -> None:
    src = _make_clip(tmp_path / "high.mp4", [*LOSSLESS, "-tag:v", "hvc1"], seconds=2,
                     extra=["-sn"])
    ok, client, _inbox = _run(tmp_path, src, "")
    assert ok and client.steps[-1][0] == "done"
    assert re.search(r"rate=\d+\.\dMbps\(stream\) .* over=bitrate$",
                     str(client.steps[-1][1]["details"]))


def _tagged(src: Path, dst: Path, *metadata: str) -> Path:
    """`src` remuxed as it is, with the tags `metadata` names: ffmpeg
    keeps a stream's statistics tags as it is given them, and writes
    every stream's DURATION anew."""
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(src), "-map", "0", "-c", "copy", *metadata, str(dst)],
                   check=True, stdin=subprocess.DEVNULL)
    return dst


@needs_x265
def test_the_cap_reads_a_matroska_statistics_tag(tmp_path: Path, hevc_high: Path) -> None:
    # The high clip, its BPS tag saying 7 Mbit/s, which its video can run
    # at: the tag is what is judged, under the cap, so it is copied where
    # the size less the audio would have it encoded.
    tagged = _tagged(hevc_high, tmp_path / "tagged.mkv", "-metadata:s:v:0", "BPS=7000000")
    ok, client, _inbox = _run(tmp_path, tagged, "")
    assert ok and client.steps[-1][0] == "not_applicable"
    assert str(client.steps[-1][1]["details"]).endswith(
        "rate=7.0Mbps(tag:BPS) cap=movie-1080:8Mbps over=-")


@needs_x265
@pytest.mark.parametrize(("metadata", "stale"), [
    # The video's BPS tag saying 30 Mbit/s, where the whole file holds less
    # than 4: no stream of it runs that fast.
    (["-metadata:s:v:0", "BPS=30000000"], "tag:BPS 30.0Mbps"),
    # A rate the video could run at, with more bytes than the file has.
    (["-metadata:s:v:0", "BPS=100000", "-metadata:s:v:0", "NUMBER_OF_BYTES=36000000000"],
     "tag:BPS 0.1Mbps"),
    # The audio's, which counts 0 then, as an audio stream without a rate.
    (["-metadata:s:a:0", "BPS=30000000"], "a:0 tag:BPS 30.0Mbps"),
])
def test_a_stale_statistics_tag_is_left_out(
    tmp_path: Path, hevc_low: Path, metadata: list[str], stale: str,
) -> None:
    # The low clip with tags another stream left: not judged. The size
    # less the audio is, and the copy stands.
    tagged = _tagged(hevc_low, tmp_path / "stale.mkv", *metadata)
    ok, client, _inbox = _run(tmp_path, tagged, "")
    assert ok and client.steps[-1][0] == "not_applicable"
    details = str(client.steps[-1][1]["details"])
    assert re.search(rf"rate=\d+\.\dMbps\(size-minus-audio, stale {re.escape(stale)}\) "
                     r"cap=movie-1080:8Mbps over=-$", details), details


@needs_x265
def test_a_carried_audio_tag_takes_no_video_under_its_cap(tmp_path: Path, hevc_high: Path) -> None:
    # The high clip as a re-encode that kept its remux's tags: the video's
    # 60 Mbit/s, more than the file holds, and the AAC's 4.6, its source's
    # 5.1 PCM. Under a cap a whole Mbit/s below the video's own rate it is
    # encoded — where taking the AAC's tag off, or reading the size over
    # the file's 3 s rather than the video's 2, would copy it.
    cap = int(_own_mbps(hevc_high)) - 1
    tagged = _tagged(hevc_high, tmp_path / "carried.mkv",
                     "-metadata:s:v:0", "BPS=60000000", "-metadata:s:a:0", "BPS=4608000")
    ok, client, _inbox = _run(tmp_path, tagged, "", caps=Caps(movie_1080=cap * 1_000_000))
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    assert re.search(r"rate=\d+\.\dMbps\(size-minus-audio, stale tag:BPS 60.0Mbps, "
                     rf"a:0 tag:BPS 4.6Mbps\) cap=movie-1080:{cap}Mbps over=bitrate$",
                     details), details


@needs_x265
def test_an_audio_track_that_ends_early_takes_no_video_under_its_cap(
    tmp_path: Path, hevc_high: Path,
) -> None:
    # The high clip with a 5.1 PCM track (its bit_rate 4.6 Mbit/s) of 1 s,
    # half its video's 2 s. Taken off in full, it read the video 2.3 Mbit/s
    # low, under a cap a whole Mbit/s below the video's own rate, and
    # copied it; taken off over its own DURATION, the video is encoded.
    src = tmp_path / "pcm.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(hevc_high), "-f", "lavfi",
                    "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                    "-map", "0:v", "-map", "1:a", "-map", "0:s", "-c:v", "copy",
                    "-c:a", "pcm_s16le", "-ac", "6", "-c:s", "copy", str(src)],
                   check=True, stdin=subprocess.DEVNULL)
    [pcm] = ffprobe(src)["audio"]
    assert pcm["bit_rate"] == "4608000"
    assert pcm["tags"]["DURATION"].startswith("00:00:01.0")
    cap = int(_own_mbps(src)) - 1
    ok, client, _inbox = _run(tmp_path, src, "", caps=Caps(movie_1080=cap * 1_000_000))
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    assert re.search(rf"rate=\d+\.\dMbps\(size-minus-audio\) cap=movie-1080:{cap}Mbps "
                     r"over=bitrate$", details), details


@needs_x265
def test_a_right_tag_without_a_duration_of_its_own_is_judged(
    tmp_path: Path, hevc_high: Path,
) -> None:
    # The high clip written to a pipe, where ffmpeg writes no DURATION tags,
    # its video's BPS tag its own rate: above the file's average (the
    # subtitle runs a second past the video), and right. Judged on the
    # file's 3 s it would be stale, and the video read under a cap a whole
    # Mbit/s below its own rate; it is judged as it says, and encoded.
    rate = _own_mbps(hevc_high)
    cap = int(rate) - 1
    piped = tmp_path / "piped.mkv"
    with piped.open("wb") as out:
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-i", str(hevc_high), "-map", "0", "-c", "copy",
                        "-metadata:s:v:0", f"BPS={round(rate * 1_000_000)}",
                        "-f", "matroska", "pipe:1"],
                       check=True, stdout=out, stdin=subprocess.DEVNULL)
    probe = ffprobe(piped)
    assert not [k for k in probe["video"].get("tags", {}) if k.upper().startswith("DURATION")]
    assert probe["duration_ms"] == ffprobe(hevc_high)["duration_ms"]
    ok, client, _inbox = _run(tmp_path, piped, "", caps=Caps(movie_1080=cap * 1_000_000))
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    assert re.search(rf"rate=\d+\.\dMbps\(tag:BPS\) cap=movie-1080:{cap}Mbps over=bitrate$",
                     details), details


@needs_x265
def test_an_episodes_cap_is_its_own(tmp_path: Path, hevc_high: Path) -> None:
    # The same clip within a movie cap of twice its rate, above an
    # episode cap of half of it (whole Mbit/s).
    rate = _video_mbps(hevc_high)
    caps = Caps(movie_1080=round(rate * 2) * 1_000_000,
                episode_1080=max(1, round(rate / 2)) * 1_000_000)
    ok, client, _ = _run(tmp_path / "m", hevc_high, "", caps=caps)
    assert ok and client.steps[-1][0] == "not_applicable"
    ok, client, inbox = _run(tmp_path / "e", hevc_high, "", item_type="episode", caps=caps)
    assert ok and client.steps[-1][0] == "done"
    details = str(client.steps[-1][1]["details"])
    cap = caps.episode_1080 // 1_000_000
    assert f"maxrate={cap}Mbps" in details
    assert f"cap=episode-1080:{cap}Mbps over=bitrate" in details
    assert _video_mbps(inbox / "prepared.mkv") < cap


@needs_x265
def test_a_movie_above_the_size_rule_is_reencoded_an_episode_is_not(
    tmp_path: Path, hevc_low: Path,
) -> None:
    # The size rule, scaled down to half this small file.
    caps = Caps(movie_max_bytes=hevc_low.stat().st_size // 2)
    ok, client, _ = _run(tmp_path / "m", hevc_low, "", caps=caps)
    assert ok and client.steps[-1][0] == "done"
    assert str(client.steps[-1][1]["details"]).endswith("over=size")
    ok, client, _ = _run(tmp_path / "e", hevc_low, "", item_type="episode", caps=caps)
    assert ok and client.steps[-1][0] == "not_applicable"
