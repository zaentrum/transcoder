"""Whether each sound track of what was made lies to the picture as it does in
the source, over the whole length: the last question of a title's proof
(ffmpeg.read_verification). Asked of the packets' times alone, which are listed
for the proof anyway: the source's (ffmpeg.source_packets) and the top rung's
(ffmpeg.made_packets), each one read of its file.

Two things are asked. Whether the source's own clocks agree: a sound's clock
that steps where the picture's, at the same place of the file, does not (or by
another length) says that the two belong together otherwise from there on, and
which of them is right can't be known. And whether every sound packet, copied
as it is, was moved in time as the picture beside it was."""

from __future__ import annotations

import bisect
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median

from .decision import TS_BACK_SECONDS, TS_JUMP_SECONDS

# Of packets closer together than this (seconds) not every one is kept: some
# codecs write 1,200 a second.
KEEP_SECONDS = 0.02
# A sound packet farther than this from the end of the one before it, seconds:
# its clock stepped, or sound is missing.
STEP_SECONDS = 0.05
# How long a stretch on either side of a step says how the two clocks lie to
# each other there. Its median: a packet or a second of them lies in the file
# ahead of the other stream's.
BESIDE_SECONDS = 2.0
# How far the two clocks may move against each other at the steps, seconds: how
# far ahead of the sound a picture is written varies. However long the step: a
# proof too few keeps an original, one too many can cost it.
AGREE_SECONDS = 0.15
# How far a sound may lie from where its picture has it, seconds, and in frames
# of the source.
APART_SECONDS = 0.1
APART_FRAMES = 2.5
# A clock that is set back starts a new part of the file; the times of each are
# laid out this far from those of the one before.
PART_SECONDS = 1e7


@dataclass
class Sound:
    """One of the source's sound streams, as its packets lie in the file:
    `count` of them, and of those kept their `index`, their time (`at`, laid
    out part after part), how far that is from the picture's clock at that
    place (`beside`) and how much sound lies ahead of them (`played`,
    seconds). `steps`: (which of those kept, how long) for each step of either
    clock."""
    count: int = 0
    index: array = field(default_factory=lambda: array("L"))
    at: array = field(default_factory=lambda: array("d"))
    beside: array = field(default_factory=lambda: array("d"))
    played: array = field(default_factory=lambda: array("d"))
    steps: list[tuple[int, float]] = field(default_factory=list)
    part: int = 0
    _last: float | None = None
    _end: float = 0.0
    _played: float = 0.0

    def add(self, at: float | None, lasts: float, picture: float | None) -> None:
        """The next packet, shown at `at` for `lasts` seconds, the picture's
        clock at `picture`."""
        self.count += 1
        if at is None:
            return
        step = 0.0 if self._last is None else at - self._end
        if self._last is not None and at < self._last - TS_BACK_SECONDS:
            self.part += 1
        if abs(step) > STEP_SECONDS:
            self.steps.append((len(self.at), step))
        laid = self.part * PART_SECONDS + at
        if not self.at or laid - self.at[-1] >= KEEP_SECONDS:
            self.index.append(self.count - 1)
            self.at.append(laid)
            self.beside.append(0.0 if picture is None else at - picture)
            self.played.append(self._played)
        self._last, self._end = at, at + lasts
        self._played += lasts

    def picture_stepped(self, step: float) -> None:
        """The picture's clock was set back, by `step` seconds."""
        if self.at:
            self.steps.append((len(self.at), step))


def clock_time(laid: float) -> float:
    """The time on the file's clock of one that was laid out."""
    return laid - PART_SECONDS * round(laid / PART_SECONDS)


def _disagree(sound: Sound, name: str, start: float) -> str | None:
    """Why the source's clocks contradict each other, None where they don't.
    `start`: the file's own start."""
    moved, played = 0.0, sound.played
    # Steps close to each other are one: both clocks' where recordings are joined.
    together: list[list[tuple[int, float]]] = []
    for i, step in sound.steps:
        if 0 < i < len(played):
            if together and played[i] - played[together[-1][-1][0]] < BESIDE_SECONDS:
                together[-1].append((i, step))
            else:
                together.append([(i, step)])
    for steps in together:
        first, last = steps[0][0], steps[-1][0]
        before = bisect.bisect_left(played, played[first] - BESIDE_SECONDS)
        after = bisect.bisect_right(played, played[last] + BESIDE_SECONDS)
        moved += median(sound.beside[last:after]) - median(sound.beside[before:first])
        if abs(moved) > AGREE_SECONDS:
            return (f"the source's clocks contradict each other at "
                    f"{clock_time(sound.at[first]) - start:.2f} s: {name} moves "
                    f"{abs(moved):.2f} s against the picture")
    return None


def _closed(sound: Sound, name: str, start: float) -> str | None:
    """Why a copy of an MPEG stream, whose reader closes a jump of one stream's
    clock, would have its sound apart from its picture; None where it won't."""
    for i, step in sound.steps:
        if step > TS_JUMP_SECONDS and i < len(sound.at):
            return (f"{name} lacks {step:.2f} s before {clock_time(sound.at[i]) - start:.2f} s, "
                    f"which a reader of the file closes")
    return None


def _moved(sound: Sound, made: Sequence[float], pictures: Sequence[float],
           by: Sequence[float], frame: float, name: str, start: float) -> str | None:
    """Why the sound made, its packets shown at `made`, does not lie to the
    picture as the source's does, None where it does. `pictures`: when the
    source's are shown, in order, and `by` how far each was moved."""
    if len(made) != sound.count:
        return f"{name} has {len(made)} packets, the source's {sound.count}"
    worst, where = 0.0, 0.0
    for place, laid in zip(sound.index, sound.at, strict=True):
        at = made[place]
        n = min(max(bisect.bisect_right(pictures, laid) - 1, 0), len(pictures) - 1)
        apart = at - clock_time(laid) - by[n]
        if abs(apart) > abs(worst):
            worst, where = apart, clock_time(laid) - start
    if abs(worst) <= max(APART_SECONDS, APART_FRAMES * frame):
        return None
    return f"{name} is {abs(worst):.2f} s apart from the picture at {where:.2f} s"


def _moves(pictures: Sequence[float], shown: Sequence[float], rate: float) -> list[float]:
    """How far the picture was moved at each of the source's `pictures`, from
    when the frames made of them are `shown`: `rate` source frames to one."""
    by: list[float] = []
    for n, laid in enumerate(pictures):
        whole, rest = divmod(n / rate, 1)
        if whole + bool(rest) >= len(shown):      # past the last frame made
            by.append(by[-1])
            continue
        made = shown[int(whole)]
        if rest:                                  # between two of them
            made += rest * (shown[int(whole) + 1] - made)
        by.append(made - clock_time(laid))
    return by


def apart(sounds: Sequence[Sound], start: float, *, closes: bool,
          made: Sequence[Sequence[float]] | None = None,
          pictures: Sequence[float] = (), shown: Sequence[float] = (), rate: float = 1.0,
          frame: float = 0.04) -> str | None:
    """Why the proof of a title can't stand for its sound, None where it can.
    `sounds`: the source's, `start` its file's own; `made`: the top rung's, in
    the same order, None where that is a copy the packager reads off the
    source; `closes`: its reader closes a jump of the clock. `pictures`: when
    the source's pictures that were read are shown, laid out as the sounds'
    times are; `shown`: when those made of them are, `rate` of the former to
    one of the latter; `frame`: how long one of the source is."""
    if made is not None and len(made) != len(sounds):
        return f"{len(made)} of the source's {len(sounds)} sound tracks"
    by = _moves(pictures, shown, rate) if made is not None and pictures and shown else []
    for n, sound in enumerate(sounds):
        name = f"sound track {n + 1}"
        if not sound.at:
            if sound.count:
                return f"{name} has no times"
            continue
        why = _disagree(sound, name, start)
        if why is None and made is None and closes:
            why = _closed(sound, name, start)
        if why is None and made is not None:
            why = (_moved(sound, made[n], pictures, by, frame, name, start) if by
                   else "the pictures have no times")
        if why is not None:
            return why
    return None
