"""Whether what was made of a title is as long as its source: asked of every
output, a copy's too, before it takes its place (ffmpeg.run_encode's
`check`). An ffmpeg that went on after a failed read ends well with the part it
had.

What was made is first held against the source's video as its header says it,
which costs a probe. Only where it is shorter are both listed packet by packet
(ffprobe reads them, nothing decoded): a header may be wrong, and then the
source holds no more than was made."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import Any

from . import reasons, storage
from .decision import JUMPING_CONTAINERS, STATISTICS_DURATION_TAGS
from .ffmpeg import (
    PACKETS_TIMEOUT,
    PROBE_TIMEOUT,
    TranscodeError,
    decode_error,
    steps_back,
)

# Shorter is more than this short: a second, or for a long film its share (the
# packager's measure).
SLACK_SECONDS = 1.0
SLACK_SHARE = 0.0002
# A longer stretch without a picture is not covered.
HOLE_SECONDS = 0.5
# ffmpeg closes a jump of an MPEG stream's clock longer than 10 s, with one
# correction for the whole file; a little less is taken for one here, which only
# asks less of an output.
CLOSED_SECONDS = 9.0
# A packet's time farther than this from the times on both sides of it, which are
# no farther apart, is a wrong one: no clock goes away and back in one packet.
STRAY_SECONDS = 1.0
# What the reader of a container says of a file that ends early, and as well of
# some reads that failed.
EARLY_END_WORDS = ("file ended prematurely", "partial file", "truncat")
# decode_error's words that say no more than that: not a damaged picture.
_UNREAD = (*EARLY_END_WORDS, "error during demuxing")
# The containers whose header counts the video's packets, and how many more it
# may count than the file holds (an edit list's).
_COUNTING_CONTAINERS = ("mov", "mp4")
COUNT_TOLERANCE = 16
# A file that never got all of its bytes holds, after the last packet that can
# be read, more than an index, tags or attachments could be: more than this,
# and more than this share of it.
TAIL_BYTES = 1024 * 1024
TAIL_SHARE = 0.03
# Bytes that never came are zeros; fonts, an index or null packets at an end are
# not. Looked at: so many bytes at these shares of that part.
TAIL_LOOK = 64 * 1024
TAIL_LOOKS = (0.25, 0.5, 0.75)
# The containers whose reader goes through such bytes and ends well (an MP4's
# count tells instead, and an edit list drops packets of it), and what it says
# where it loses its place in one.
_TAILED_CONTAINERS = ("matroska", "mpegts")
_LOST_WORDS = ("invalid as first byte of an ebml number", "could not find sync byte")
_DURATION_TAGS = tuple(name.upper() for name in STATISTICS_DURATION_TAGS)
# ffprobe ends a TS's listing where it loses sync for more than this many bytes
# (65536 unless told), ffmpeg reads on: what is held against a run of it is
# listed as far as it reads.
_PAST_LOST_SYNC = ["-resync_size", str(2**31 - 1)]


def slack(length: float) -> float:
    return max(SLACK_SECONDS, SLACK_SHARE * length)


def _jumps(times: list[float]) -> float:
    """The seconds of the steps between `times`, in order, that are jumps of an
    MPEG stream's clock."""
    return sum(b - a for a, b in pairwise(times) if b - a > CLOSED_SECONDS)


def _clock(times: list[float]) -> tuple[float, float, float]:
    """Of a stream's clock, its packets' times in the file's order: where it
    ends, its steps back made good; those steps; and its jumps forward, which
    are in that end. A time on its own, far from those on both sides of it, is
    a wrong one and not the clock's."""
    kept = [at for i, at in enumerate(times)
            if not (0 < i < len(times) - 1 and abs(at - times[i - 1]) > STRAY_SECONDS
                    and abs(times[i + 1] - times[i - 1]) <= STRAY_SECONDS)]
    back = steps_back(kept)
    return kept[-1] + back, back, _jumps(kept)


def _number(said: object) -> float | None:
    try:
        return float(str(said))
    except ValueError:
        return None


def _tag_seconds(value: object) -> float | None:
    """A DURATION tag's value ("00:01:00.021000000") in seconds."""
    parts = [_number(p) for p in str(value).split(":")]
    if len(parts) != 3 or None in parts:
        return None
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds or None  # type: ignore[operator]


def declared_end(probe: dict[str, Any]) -> float | None:
    """Where the source's header says its picture ends, seconds from the file's
    start: the longest claim of the video's own (its DURATION tags, its
    stream's start and duration), else the file's duration (which sound may run
    past the picture); None where it says nothing. A language-tagged tag
    (DURATION-eng) is often another length's, copied along: alone, it is not
    taken under the file's duration."""
    video = probe.get("video") or {}
    start = _number(probe.get("start_time")) or 0.0
    tags = video.get("tags")
    claims = {}
    for key, value in (tags.items() if isinstance(tags, dict) else ()):
        if key.upper() in _DURATION_TAGS and (seconds := _tag_seconds(value)):
            claims[key.upper()] = seconds - start
    if duration := _number(video.get("duration")):
        own = _number(video.get("start_time"))
        claims["stream"] = (start if own is None else own) + duration - start
    whole = (probe.get("duration_ms") or 0) / 1000
    if whole and not claims.keys() & {"DURATION", "stream"}:
        claims["file"] = whole
    return max(claims.values(), default=None)


def _ffprobe(path: Path, args: list[str], timeout: float,
             writes: Path | None) -> subprocess.CompletedProcess:
    """ffprobe over `path`, its words judged (storage.judge), however it
    ended."""
    command = ["ffprobe", "-v", "error", *args, str(path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        storage.judge("length check", None, path, failed=True, writes=writes)
        raise TranscodeError(f"length check: ffprobe gave no answer in {timeout:g} s",
                             reasons.TIMED_OUT) from None
    except OSError as e:
        storage.raise_if_storage("length check", e, reads=path, writes=writes)
        raise TranscodeError(f"length check: ffprobe: {e}", reasons.ENCODE_FAILED) from e
    storage.judge("length check", result.stderr, path, failed=result.returncode != 0,
                  writes=writes)
    if result.returncode != 0:
        # An output is read with the folder it lies in; the source is read alone.
        raise TranscodeError(f"length check: ffprobe exited {result.returncode}: "
                             f"{(result.stderr or '').strip()[:300] or '(no stderr)'}",
                             reasons.unread(path) if writes is None else reasons.ENCODE_FAILED)
    return result


def _header_ends(path: Path, streams: str, writes: Path) -> list[float]:
    """Where each of an output's `streams` ends, as its header says it: of its
    tags only DURATION, the one ffmpeg wrote itself (the source's others are
    copied onto it)."""
    result = _ffprobe(path, ["-select_streams", streams, "-show_entries",
                             "stream=start_time,duration:stream_tags", "-of", "json"],
                      PROBE_TIMEOUT, writes)
    try:
        said = json.loads(result.stdout)["streams"]
    except (ValueError, LookupError, TypeError):
        return []
    ends = []
    for stream in said:
        tags = stream.get("tags")
        if tag := _tag_seconds(tags.get("DURATION") if isinstance(tags, dict) else None):
            ends.append(tag)
        elif duration := _number(stream.get("duration")):
            ends.append((_number(stream.get("start_time")) or 0.0) + duration)
    return ends


def _made_end(path: Path, writes: Path) -> float | None:
    """Where the picture of an output ends (_header_ends)."""
    return next(iter(_header_ends(path, "v:0", writes)), None)


def _made_sound_end(path: Path, writes: Path) -> float | None:
    """Where the last of an output's sound ends (_header_ends)."""
    return max(_header_ends(path, "a", writes), default=None)


def _listed(path: Path, stream: str, writes: Path | None,
            reader: list[str] | None = None,
            clock: list[float] | None = None) -> tuple[list[float], int, str]:
    """The times of the pictures a stream's packets hold, in order, from the
    first keyframe on and without those a player drops (an edit list's) or the
    reader calls corrupt; how many packets there are in all; and what ffprobe
    said. `reader`: options of the container's reader. `clock`: filled with the
    decoding times of the same packets, in the file's order."""
    result = _ffprobe(path, [*(reader or []), "-select_streams", stream, "-show_entries",
                             "packet=pts_time,dts_time,flags", "-of", "compact"],
                      PACKETS_TIMEOUT, writes)
    times: list[float] = []
    count, keyed = 0, False
    for line in result.stdout.splitlines():
        kind, *pairs = line.split("|")
        if kind != "packet":
            continue
        said = dict(p.split("=", 1) for p in pairs if "=" in p)
        count += 1
        flags = said.get("flags", "")
        keyed = keyed or "K" in flags
        if not keyed or "D" in flags or "C" in flags:
            continue
        at, decoded = _number(said.get("pts_time")), _number(said.get("dts_time"))
        if at is None:
            at = decoded
        if at is not None:
            times.append(at)
        # A presentation time is out of order: it says nothing of the clock.
        if clock is not None and decoded is not None:
            clock.append(decoded)
    return sorted(times), count, result.stderr or ""


def _read_to(path: Path, reader: list[str] | None = None) -> int | None:
    """The byte at which the last of the packets ffprobe lists of the file at
    `path`, of any stream, ends; None where it names no position."""
    result = _ffprobe(path, [*(reader or []), "-show_entries", "packet=pos,size",
                             "-of", "compact"], PACKETS_TIMEOUT, None)
    end = None
    for line in result.stdout.splitlines():
        said = dict(p.split("=", 1) for p in line.split("|")[1:] if "=" in p)
        at, size = _number(said.get("pos")), _number(said.get("size"))
        if line.startswith("packet|") and at is not None and size is not None:
            end = max(end or 0, int(at + size))
    return end


def _zeros(path: Path, start: int, size: int) -> bool:
    """Whether every look (TAIL_LOOKS) at the bytes of `path` from `start` to
    `size`, more than TAIL_LOOK of them, finds zeros only."""
    try:
        with path.open("rb") as f:
            for share in TAIL_LOOKS:
                f.seek(start + int(share * (size - start - TAIL_LOOK)))
                if any(f.read(TAIL_LOOK)):
                    return False
    except OSError as e:
        storage.raise_if_storage("length check", e, reads=path)
        raise TranscodeError(f"length check: {e}", reasons.unread(path)) from e
    return True


def covered(times: list[float]) -> float:
    """The seconds pictures at these times, in order, cover: the steps between
    them, a longer one than HOLE_SECONDS left out."""
    return sum(b - a for a, b in pairwise(times) if b - a <= HOLE_SECONDS)


class _Source:
    """The title at `path`, `probe` its ffprobe(), against what was made or
    read of it."""

    def __init__(self, path: Path, probe: dict[str, Any]) -> None:
        self.path, self.probe = path, probe
        self.declared = declared_end(probe)
        self.containers = (probe.get("container") or "").split(",")
        self.reader = _PAST_LOST_SYNC if "mpegts" in self.containers else []
        self.jumping = any(c in self.containers for c in JUMPING_CONTAINERS)
        self.start = _number(probe.get("start_time")) or 0.0
        self._packets: tuple[list[float], int, str] | None = None
        self.clock: list[float] = []  # of packets(), in the file's order
        self._whole = False

    @cached_property
    def last_byte(self) -> int | None:
        """_read_to() of the source, listed once for every output."""
        return _read_to(self.path, self.reader)

    @cached_property
    def sound_ends(self) -> list[tuple[float, float]]:
        """Of each of the source's sound streams, as its packets say: where its
        clock ends, seconds from the file's start and its steps back made
        good, and the seconds of its jumps forward, which are in that."""
        result = _ffprobe(self.path, [*self.reader, "-select_streams", "a", "-show_entries",
                                      "packet=stream_index,pts_time,dts_time", "-of", "compact"],
                          PACKETS_TIMEOUT, None)
        heard: dict[str, list[float]] = {}
        for line in result.stdout.splitlines():
            kind, *pairs = line.split("|")
            said = dict(p.split("=", 1) for p in pairs if "=" in p)
            at = _number(said.get("dts_time"))
            if at is None:
                at = _number(said.get("pts_time"))
            if kind == "packet" and at is not None:
                heard.setdefault(said.get("stream_index", ""), []).append(at)
        if not self.jumping:
            return [(max(times) - self.start, 0.0) for times in heard.values()]
        return [(end - self.start, jumped)
                for end, _back, jumped in map(_clock, heard.values())]

    def reached(self, end: float | None) -> bool:
        """Whether a picture that ends at `end` is as long as the header says
        the source's is."""
        return (self.declared is not None and end is not None
                and end >= self.declared - slack(self.declared))

    def packets(self) -> tuple[list[float], int, str]:
        if self._packets is None:
            index = self.probe.get("video_index")
            self._packets = _listed(self.path, str(index) if index is not None else "v:0", None,
                                    self.reader, self.clock)
        return self._packets

    def _picture_end(self) -> tuple[float, float]:
        """Where the source's picture's clock ends, seconds from the file's
        start, and the seconds of its jumps forward, which are in that. A clock
        that is set back (recordings, or files, joined) is read in the file's
        order, as the sound's is: the latest of its times is the end of the
        longer part, not of the title."""
        times = self.packets()[0]
        if self.jumping and self.clock:
            end, back, jumped = _clock(self.clock)
            if back:
                return end - self.start, jumped
        return times[-1] - self.start, _jumps(times) if self.jumping else 0.0

    def whole(self) -> None:
        """Every byte of the source, read again, once: a listing that a failed
        read cut short would pass for the source's own end. StorageFailed where
        one does not come."""
        if self._whole:
            return
        found = storage.look(self.path)
        if found is not None:
            why, at = found
            raise storage.StorageFailed(f"length check: {why}", reads=self.path, at=at)
        self._whole = True

    def lost(self, stderr: str) -> bool:
        """Whether a run says its reader lost its place in the source."""
        words = "\n".join(storage.own_words(stderr, self.path)).lower()
        return any(w in words for w in _LOST_WORDS)

    def stops(self) -> str | None:
        """Why the source is damaged, where nothing can be read of a part at
        its end that is more than an end may hold, and that part is zeros; None
        where it is not so."""
        if not any(c in self.containers for c in _TAILED_CONTAINERS):
            return None
        end, size = self.last_byte, self.path.stat().st_size
        if end is None or size - end <= max(TAIL_BYTES, TAIL_SHARE * size):
            return None
        self.whole()
        if not _zeros(self.path, end, size):
            return None
        return reasons.Why(
            f"the file is damaged: nothing of its last {100 * (size - end) / size:.0f} % "
            f"can be read; replace it", reasons.FILE_UNREADABLE)

    def short(self, got_times: list[float], what: str, stderr: str) -> str | None:
        """`what` came out shorter than the header says (or either length is
        unknown), `got_times` its pictures and `stderr` what its run said: why
        it must not be taken for the title, None where the source holds no
        more. StorageFailed where the storage failed the run."""
        times, count, said = self.packets()
        self.whole()
        if not times or not got_times:
            return reasons.Why(f"{what}: its pictures, or the source's, could not be listed",
                               reasons.NOT_WHOLE)
        held, got = covered(times), covered(got_times)
        lengths = f"{what} holds {got:.1f} of {held:.1f} s of picture"
        # What the tools said, without the file's own name.
        ran, listed = ("\n".join(storage.own_words(text, self.path)) for text in (stderr, said))
        if held > got + slack(held):
            error = decode_error(ran)
            if error and error not in _UNREAD:
                return reasons.Why(f"{lengths}: the file is damaged ({error}); replace it",
                                   reasons.FILE_UNREADABLE)
            raise storage.StorageFailed(f"{lengths}, and the file reads whole", reads=self.path,
                                        moment=True, reason_code=reasons.NOT_WHOLE)
        words = f"{ran}\n{listed}".lower()
        declared_count = _number((self.probe.get("video") or {}).get("nb_frames"))
        if (any(w in words for w in EARLY_END_WORDS)
                or (declared_count is not None and declared_count > count + COUNT_TOLERANCE
                    and any(c in self.containers for c in _COUNTING_CONTAINERS))):
            of = f" of {self.declared:.1f} s" if self.declared is not None else ""
            at = times[-1] - (_number(self.probe.get("start_time")) or 0.0)
            return reasons.Why(
                f"the file ends before its end: its picture stops at {at:.1f}{of}; "
                f"replace the file", reasons.FILE_UNREADABLE)
        return self.stops()

    def apart(self, got_times: list[float], what: str) -> str | None:
        """Why the picture of `what`, `got_times` its pictures, would be apart
        from the sound: it ends before the source's does, so time the
        source's picture has was lost from it, which the sound (copied as it
        is) keeps. None where it ends where the source's does. Asked of an
        output that came out short of the header's length, both listed
        already: one that lost that much time is such a one."""
        end, jumped = self._picture_end()
        if end - got_times[-1] > slack(end):
            end = self._content_end(end, jumped)
        lost = end - got_times[-1]
        if lost <= slack(end):
            return None
        return reasons.Why(
            f"picture and sound would be {lost:.1f} s apart: the picture of {what} ends "
            f"at {got_times[-1]:.1f} s, the original's at {end:.1f} s; encoding it again "
            f"gives the same, so replace the file with one without gaps in its picture",
            reasons.NOT_WHOLE)

    def _content_end(self, end: float, jumped: float) -> float:
        """Where the source's picture, its clock ending at `end` with `jumped`
        seconds of jumps in that (_picture_end), ends as far as it can be held
        against its sound: with those jumps closed, and no later than the sound
        does."""
        if not self.probe.get("audio") or not self.sound_ends:
            return end - jumped
        # ffmpeg corrects a jump once for the whole file: one the sound makes
        # too is closed for both. One of the picture's clock alone is undone by
        # the sound's next packet, and the picture then ends past the sound by
        # the jump, which is no time of its own.
        heard, sound_jumped = max((at - jumps, jumps) for at, jumps in self.sound_ends)
        return min(end - min(jumped, sound_jumped), heard)

    def after(self, picture: float, sound: float, what: str) -> str | None:
        """Why the picture of `what`, which ends at `picture` and its sound at
        `sound`, would be apart from it: the picture ends clearly after the
        sound, and the source's clocks do not have it end as much after. None
        where it is not so. The source's jumps stay in both ends: one both
        clocks make moves both alike, and where its sound lost time, which
        ffmpeg closes like a jump, its clocks still end together."""
        if picture - sound <= slack(picture):
            return None
        if not self.packets()[0] or not self.sound_ends:
            return None
        heard = max(at for at, _jumped in self.sound_ends)
        apart = picture - sound - max(0.0, self._picture_end()[0] - heard)
        if apart <= slack(picture):
            return None
        return reasons.Why(
            f"picture and sound would be {apart:.1f} s apart: the picture of {what} ends "
            f"at {picture:.1f} s and its sound at {sound:.1f} s, which the original's do "
            f"not; encoding it again gives the same, so replace the file", reasons.NOT_WHOLE)


def check_of(source: Path, probe: dict[str, Any]) -> Callable[[list, str], str | None]:
    """run_encode's `check` for the title at `source`, `probe` its ffprobe():
    (the outputs, what the run said) -> why they must not be handed over, None
    where they may."""
    title = _Source(source, probe)

    def check(outputs: list, stderr: str) -> str | None:
        for out in outputs:
            folder = out.partial.parent
            made = _made_end(out.partial, folder)
            if title.reached(made):
                # A header may say no more than can be read (a TS's length
                # is taken from what is there).
                if title.lost(stderr) and (why := title.stops()) is not None:
                    return why
            else:
                got = _listed(out.partial, "v:0", folder)[0]
                why = title.short(got, out.rung.id, stderr)
                if (why := why or title.apart(got, out.rung.id)) is not None:
                    return why
            # The top rung carries the sound.
            if out.rung.id == "v0" and made is not None and probe.get("audio"):
                heard = _made_sound_end(out.partial, folder)
                if heard is not None and (why := title.after(made, heard, out.rung.id)):
                    return why
        return None

    return check


def read_of(source: Path, probe: dict[str, Any], fps: float,
            ) -> Callable[[list[float], str], str | None]:
    """verify_copy's `reached` for a copy of the title at `source`: (when each
    frame read is shown, what the read said) -> why the title was not read to
    its end, None where it was. `fps`: the source's frame rate."""
    title = _Source(source, probe)

    def reached(times: list[float], stderr: str) -> str | None:
        if times and title.reached(times[-1] + 1 / (fps or 25.0)):
            return title.stops() if title.lost(stderr) else None
        return title.short(sorted(times), "the read-through", stderr)

    return reached
