"""Whether each sound track of what was made lies to the picture as it does in
the source, over the whole length: the last question of a title's proof
(ffmpeg.read_verification). Asked of the packets' times alone, which are listed
for the proof anyway: the source's (ffmpeg.source_packets) and the top rung's
(ffmpeg.made_packets), each one read of its file.

Two things are asked. Whether the source's own clocks agree, and whether every
sound packet, copied as it is, was moved in time as the picture beside it was.

A sound whose packets follow each other without a step has moved against
nothing. Where its clock steps on, either sound is missing, and the picture's
clock went on with it, or the clock stepped alone, and the two belong together
otherwise from there on: which is right can't be known. The place in the file
tells the two apart: how far the sound's clock lies from the picture's beside it
(the lead) stays as it was in the one and moves by the step in the other. But a
file writes its streams ahead of each other by lengths that vary. So how much
the lead varies where nothing steps is measured in the file itself, over the
same windows, and a step it could hide is no proof. Steps too short to be told
one by one are told by how far the lead moved at all of them: at sound that is
missing now and then nowhere, with a clock that creeps all of the way."""

from __future__ import annotations

import bisect
import math
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import accumulate

from .decision import TS_BACK_SECONDS, TS_JUMP_SECONDS

# Of packets closer together than this (seconds) not every one is kept: some
# codecs write 1,200 a second.
KEEP_SECONDS = 0.02
# A sound packet this far from the end of the one before it, seconds: its clock
# stepped, or sound is missing. Smaller ones are added up until they come to it.
STEP_SECONDS = 0.05
# Closer than this two times are the same.
ROUNDING_SECONDS = 0.003
# A step up to this is how the times and lengths of packets are written: some
# files say whole milliseconds and eight packets at once.
WRITTEN_SECONDS = 0.01
# How far the clocks may have moved against each other in all, seconds, with
# nothing to say that sound is missing instead.
AGREE_SECONDS = 0.15
# The windows on either side of a step the lead is taken from, seconds; the one
# that varies least in this file decides. None is shorter than the least.
WINDOWS = (0.5, 1.0, 2.0, 4.0, 8.0)
LEAST_WINDOW = 0.4
# In how many places of a file its lead is held against itself, and how few of
# them say nothing.
PLACES = 200
FEW_PLACES = 20
# What the lead's own variation is taken for at least, seconds.
STEADY_SECONDS = 0.03
# A step is told from missing sound where it is this many times that.
TOLD = 3.0
# Where recordings are joined, one stream's clock may start over this much
# earlier in the file than the other's, seconds of sound.
JOIN_SECONDS = 3.0
# The two streams of a recording end together where the ends lie as far from
# each other as the beginnings, but for this, seconds. It is asked this near the
# first picture in the file and the last, seconds of sound: there a file writes
# its streams otherwise than in between, or the one alone.
TOGETHER_SECONDS = 0.08
EDGE_SECONDS = 2.0
# How far a sound may lie from where its picture has it, seconds, and in frames
# of the source.
APART_SECONDS = 0.1
APART_FRAMES = 2.5
# A clock that is set back starts a new part of the file; the times of each are
# laid out this far from those of the one before.
PART_SECONDS = 1e7


@dataclass
class Step:
    """Where a clock stepped: before which of the packets kept, by how much the
    sound's went on against the picture's, seconds, and whether a new part
    started: 1 the sound's, -1 the picture's, 0 neither. `small`: of several
    small steps that add up to it, each: before which packet, by how much."""
    before: int
    by: float
    part: int = 0
    small: Sequence[tuple[int, float]] = ()


@dataclass
class Sound:
    """One of the source's sound streams, as its packets lie in the file:
    `count` of them, and of those kept their `index`, their time (`at`, laid
    out part after part), how far that is from the picture's clock at that
    place (`beside`) and how much sound lies ahead of them (`played`,
    seconds). `steps`: of either clock. `first`, `fresh`: the first of those
    kept that has a picture beside it, and the first beside the last picture.
    `closed`: for each part, what brings its times on from the part before.
    `ahead`: how many parts the picture had begun anew before the first."""
    ahead: int = 0
    count: int = 0
    index: array = field(default_factory=lambda: array("L"))
    at: array = field(default_factory=lambda: array("d"))
    beside: array = field(default_factory=lambda: array("d"))
    played: array = field(default_factory=lambda: array("d"))
    steps: list[Step] = field(default_factory=list)
    first: int | None = None
    fresh: int = 0
    closed: list[float] = field(default_factory=lambda: [0.0])
    end: float = 0.0
    _last: float | None = None
    _played: float = 0.0
    _picture: float | None = None
    _usual: float = 0.0
    _off: float = 0.0
    _small: list[tuple[int, float]] = field(default_factory=list)
    _in_all: float = 0.0

    def add(self, at: float | None, lasts: float, picture: float | None) -> None:
        """The next packet, shown at `at` for `lasts` seconds (0: not said), the
        picture's clock at `picture`."""
        self.count += 1
        if at is None:
            self.end += lasts or self._usual
            self._played += lasts or self._usual
            return
        if self._last is not None:
            if not self._usual and self.end == self._last:
                # How long a packet is was not said: as long as to the next.
                self._usual = max(0.0, at - self._last)
                self.end, self._played = at, self._played + self._usual
            step = at - self.end
            if at < self._last - TS_BACK_SECONDS:
                self.closed.append(self.closed[-1] - step)
                self.steps.append(Step(len(self.at), step, 1))
            elif abs(step) > STEP_SECONDS:
                self.steps.append(Step(len(self.at), step))
            else:
                # The same again is how this stream writes its times.
                if abs(step - self._off) > ROUNDING_SECONDS and abs(step) > WRITTEN_SECONDS:
                    self._stepped_a_little(step)
                self._off = step
                self._usual = at - self._last
        lasts = lasts or self._usual
        laid = (len(self.closed) - 1) * PART_SECONDS + at
        if not self.at or laid - self.at[-1] >= KEEP_SECONDS:
            if picture is not None and self.first is None:
                self.first = len(self.at)
            if picture != self._picture:
                self._picture, self.fresh = picture, len(self.at)
            self.index.append(self.count - 1)
            self.at.append(laid)
            self.beside.append(0.0 if picture is None else at - picture)
            self.played.append(self._played)
        self._last, self.end = at, at + lasts
        self._played += lasts

    def picture_stepped(self, step: float, part: bool) -> None:
        """The picture's clock was set back, by `step` seconds, which starts a
        new `part` or not."""
        if not self.at:
            self.ahead += part
            return
        if part:
            self.steps.append(Step(len(self.at), -step, -1))
        else:
            self._stepped_a_little(-step)

    def _stepped_a_little(self, step: float) -> None:
        if abs(self._in_all) < ROUNDING_SECONDS:
            self._small, self._in_all = [], 0.0
        self._small.append((len(self.at), step))
        self._in_all += step
        if abs(self._in_all) > STEP_SECONDS:
            self.steps.append(Step(len(self.at), self._in_all, small=self._small))
            self._in_all = 0.0

    def place(self, i: int, start: float) -> float:
        """Where the packet kept `i` is, in seconds from the file's `start`, the
        clock brought on where it starts over."""
        part = round(self.at[i] / PART_SECONDS)
        return clock_time(self.at[i]) + self.closed[part] - start


def clock_time(laid: float) -> float:
    """The time on the file's clock of one that was laid out."""
    return laid - PART_SECONDS * round(laid / PART_SECONDS)


@dataclass
class _Moved:
    """The sound's clock against the picture's, from before the packet kept
    `first` to `last` on: `by` seconds, as the steps between add up. `joined`:
    both clocks start over there. `turned`: how many parts more the sound
    starts there than the picture. `among`: the picture's step and the sound's,
    where more sound is missing at a join than the clocks were set back by, so
    that the sound's goes on; it is the new part's from `anew`."""
    first: int
    last: int
    by: float
    joined: bool = False
    turned: int = 0
    among: tuple[float, ...] = ()
    anew: int = 0


def _moves_of(sound: Sound) -> list[_Moved]:
    """Each step of `sound`; where both clocks start over near each other, those
    of the one join are one, taken over the stretch between."""
    moves: list[_Moved] = []
    steps, n = sound.steps, 0
    while n < len(steps):
        step, apart, m, joined = steps[n], 0, n, False
        if step.part and step.before:
            while m < len(steps):
                apart += steps[m].part
                if apart == 0:
                    break
                m += 1
            joined = (m < len(steps) and steps[m].before < len(sound.at)
                      and sound.played[steps[m].before] - sound.played[step.before - 1]
                      <= JOIN_SECONDS)
            if not joined:
                m = n
        if step.small:
            moves += [_Moved(at, at, by) for at, by in step.small]
        else:
            moves.append(_Moved(step.before, steps[m].before, sum(s.by for s in steps[n:m + 1]),
                                joined, 0 if joined else step.part))
        n = m + 1
    # The small ones were met before the steps they are written behind; those
    # within a join are its.
    one_by_one: list[_Moved] = []
    for move in sorted(moves, key=lambda m: m.first):
        if one_by_one and move.first < one_by_one[-1].last:
            one_by_one[-1].by += move.by
        else:
            one_by_one.append(move)
    # Where about as much sound is missing at a join as the clocks were set back
    # by, or more, the picture's alone starts over, and the sound's goes on.
    for picture in [m for m in one_by_one if m.turned == -1 and m.first < len(sound.at)]:
        n = one_by_one.index(picture)
        far = {k: abs(sound.played[one_by_one[k].first] - sound.played[picture.first])
               for k in (n - 1, n + 1) if 0 <= k < len(one_by_one)
               and not one_by_one[k].turned and not one_by_one[k].joined
               and abs(one_by_one[k].by) > STEP_SECONDS}
        k = min(far, key=lambda k: far[k], default=n)
        if k != n and far[k] <= JOIN_SECONDS:
            heard, a = one_by_one[k], min(n, k)
            one_by_one[a:a + 2] = [_Moved(
                one_by_one[a].first, one_by_one[a + 1].last, picture.by + heard.by, joined=True,
                among=(picture.by, heard.by), anew=heard.first)]
    return one_by_one


class _Lead:
    """How far a sound's clock lies from the picture's beside it in the file,
    and how much that varies of itself."""

    def __init__(self, sound: Sound, moves: list[_Moved]) -> None:
        self.x, self.y = sound.played, sound.beside
        self.lo, self.hi = sound.first if sound.first is not None else len(self.x), sound.fresh
        xs, ys = self.x, self.y
        self.sums = [array("d", accumulate(v, initial=0.0)) for v in (
            xs, ys, (a * b for a, b in zip(xs, ys, strict=True)), (a * a for a in xs))]
        # The stretches in which nothing steps.
        self.clean: list[tuple[float, float]] = []
        since = self.lo
        for m in moves:
            if since < m.first - 1:
                self.clean.append((xs[since], xs[m.first - 1]))
            since = max(since, m.last)
        if since < self.hi - 1:
            self.clean.append((xs[since], xs[self.hi - 1]))
        self.known: dict[tuple, float | None] = {}
        self.spreads: dict[float, float | None] = {}

    def _level(self, i: int, j: int, edge: float | None) -> float | None:
        """The lead over the packets kept `i` to `j`: their mean, or where the
        line through them stands at `edge`."""
        n = j - i
        if n < 3:
            return None
        x, y, xy, xx = (s[j] - s[i] for s in self.sums)
        if edge is None:
            return y / n
        spread = xx - x * x / n
        slope = (xy - x * y / n) / spread if spread > 1e-9 else 0.0
        return y / n + slope * (edge - x / n)

    def _moved(self, left: tuple[int, int], right: tuple[int, int], line: bool) -> float | None:
        a = self._level(*left, self.x[left[1] - 1] if line else None)
        b = self._level(*right, self.x[right[0]] if line else None)
        return None if a is None or b is None else b - a

    def _varies(self, before: float, after: float, gap: float, line: bool) -> float | None:
        """How far the lead moves of itself between a window of `before` seconds
        and one of `after`, `gap` between them: nearly the most over the places
        where nothing steps; None where those are too few to say."""
        key = (round(before, 1), round(after, 1), round(gap, 1), line)
        if key not in self.known:
            long = before + gap + after
            free = [(a, b - long) for a, b in self.clean if b - long > a]
            room = sum(b - a for a, b in free)
            said: list[float] = []
            if room >= long / 2:
                for a, b in free:
                    places = max(1, round(PLACES * (b - a) / room))
                    for k in range(places):
                        at = a + (b - a) * (k + 0.5) / places
                        cuts = [bisect.bisect_left(self.x, v) for v in (
                            at, at + before, at + before + gap, at + long)]
                        moved = self._moved((cuts[0], cuts[1]), (cuts[2], cuts[3]), line)
                        if moved is not None:
                            said.append(abs(moved))
            said.sort()
            self.known[key] = (said[int(0.98 * (len(said) - 1))] if len(said) >= FEW_PLACES
                               else None)
        return self.known[key]

    def _spread(self, window: float) -> float | None:
        """How far the lead, over windows of that length, goes in the whole
        file, whatever steps in it."""
        key = round(window, 1)
        if key not in self.spreads:
            a, b = (self.x[self.lo], self.x[self.hi - 1] - window) if self.hi > self.lo else (0, -1)
            levels = [self._level(bisect.bisect_left(self.x, at),
                                  bisect.bisect_left(self.x, at + window), None)
                      for at in (a + (b - a) * k / PLACES for k in range(PLACES + 1))
                      ] if b > a else []
            levels = [v for v in levels if v is not None]
            self.spreads[key] = max(levels) - min(levels) if len(levels) >= FEW_PLACES else None
        return self.spreads[key]

    def edge(self, move: _Moved) -> bool:
        """Whether all of `move` lies ahead of the first picture in the file or
        behind the last, or near them."""
        lo, hi = min(self.lo, len(self.x) - 1), min(self.hi, len(self.x) - 1)
        return (self.x[move.last] - self.x[lo] < EDGE_SECONDS
                or self.x[hi] - self.x[move.first - 1] < EDGE_SECONDS)

    def at(self, move: _Moved, since: int, until: int) -> tuple[float, float] | None:
        """(how far the lead moved over `move`, how much it varies of itself)
        between the packets kept `since` and `until`, nothing else stepping
        there; None where no picture lies beside the sound on both sides."""
        since, until = max(since, self.lo), min(until, self.hi)
        if since >= move.first or until <= move.last:
            return None
        x = self.x
        ahead, behind = x[move.first - 1] - x[since], x[until - 1] - x[move.last]
        if min(ahead, behind) < LEAST_WINDOW:
            return None
        gap = max(0.0, move.by) + x[move.last] - x[move.first]
        best: tuple[float, float] | None = None
        for window in WINDOWS:
            before, after = min(window, ahead), min(window, behind)
            left = (bisect.bisect_left(x, x[move.first - 1] - before), move.first)
            right = (move.last, bisect.bisect_right(x, x[move.last] + after))
            for line in (False, True):
                moved = self._moved(left, right, line)
                varies = self._varies(before, after, gap, line)
                if varies is None and not line:
                    varies = self._spread(min(before, after))
                if moved is not None and varies is not None and (best is None or varies < best[1]):
                    best = moved, varies
        return best


@dataclass
class _Untold:
    """The moves `first` to `last`, close to each other, of which it isn't told
    what they are: by how much they go `on` and `back`, the `little` ones among
    them (STEP_SECONDS) as they add up, seconds; and how the lead moved over
    them (_Lead.at), once asked."""
    first: int
    last: int
    on: float = 0.0
    back: float = 0.0
    little: float = 0.0
    swung: tuple[float, float] | None = None

    def add(self, n: int, by: float) -> None:
        self.last, self.swung = n, None
        if abs(by) <= STEP_SECONDS:
            self.little += by
        elif by > 0:
            self.on += by
        else:
            self.back += by

    def furthest(self) -> tuple[float, float]:
        """How far the clocks may have moved on here, and back."""
        return self.on + max(self.little, 0.0), self.back + min(self.little, 0.0)


def _told(by: float, found: tuple[float, float] | None, least: float) -> str | None:
    """What a step of `by` seconds is, as the lead moved (_Lead.at): "lost", the
    sound there is missing; "moved", its clock stepped alone; "unlike", neither
    alone; None, not told. `least`: the shortest step that must not go unseen."""
    if found is None:
        return None
    moved, varies = found[0], max(found[1], STEADY_SECONDS)
    least = min(abs(by), abs(least))
    # As near to nothing as the lead comes, and as far from the step.
    if least >= TOLD * varies and abs(moved) <= min(2 * varies, least - TOLD / 2 * varies):
        return "lost"
    if abs(moved) <= max(AGREE_SECONDS, TOLD * varies):
        return None
    return "moved" if abs(moved - by) <= TOLD * varies else "unlike"


def _ends_together(sound: Sound, pictures: Sequence[float], frame: float) -> bool:
    """Whether a sound that was there from the first of the `pictures` to the
    last ends as far from them as it begins: nothing moved in between, though
    its clock stepped. Said of clocks that never start over."""
    if not pictures or len(sound.closed) > 1 or pictures[-1] >= PART_SECONDS / 2:
        return False
    return abs((sound.end - pictures[-1] - frame) - (sound.at[0] - pictures[0])
               ) <= TOGETHER_SECONDS


def _disagree(sound: Sound, name: str, start: float, pictures: Sequence[float] = (),
              frame: float = 0.04) -> str | None:
    """Why the source's clocks don't bear the proof out, None where they do.
    `start`: the file's own; `pictures`: when they are shown, `frame` how long
    one is."""
    moves = [m for m in _moves_of(sound) if 0 < m.first and m.last < len(sound.at)]
    if not moves:
        return None
    lead = _Lead(sound, moves)
    ends = _ends_together(sound, pictures, frame)

    def swung(first: int, last: int, by: float) -> tuple[float, float] | None:
        """How the lead moved over the moves `first` to `last`, `by` in all."""
        return lead.at(_Moved(moves[first].first, moves[last].last, by),
                       moves[first - 1].last if first else 0,
                       moves[last + 1].first if last + 1 < len(moves) else len(sound.at))

    def judged(first: int, last: int) -> tuple[str | None, tuple[float, float] | None]:
        """The moves `first` to `last` as one (_told)."""
        by = sum(m.by for m in moves[first:last + 1])
        if ends and by > 2 * TOGETHER_SECONDS and lead.edge(
                _Moved(moves[first].first, moves[last].last, by)):
            return "lost", None
        found = swung(first, last, by)
        # Of several, the shortest of note must not be able to hide among them.
        least = min((b for m in moves[first:last + 1] for b in m.among or (m.by,)
                     if abs(b) > AGREE_SECONDS), default=by, key=abs)
        told = _told(by, found, least)
        if moves[last].joined and told != "lost" and abs(by) <= AGREE_SECONDS:
            # The lead of a recording is its own, and begins anew.
            told = None
        return told, found

    def alone() -> float | None:
        """How far the lead moved at the `untold` in all, each by itself; None
        where this may be more than the clocks may have moved."""
        total = square = 0.0
        for u in untold:
            if u.swung is None and not moves[u.last].joined:
                u.swung = swung(u.first, u.last, u.on + u.back + u.little)
            # What can't be asked may be the clock's, all of it.
            most = max(u.furthest(), key=abs)
            moved, varies = u.swung or (most, 0.0)
            if abs(most) > AGREE_SECONDS and abs(moved) > 2 * max(varies, STEADY_SECONDS):
                return None
            total += moved
            square += varies ** 2
        varies = max(math.sqrt(square), STEADY_SECONDS)
        return total if abs(total) + TOLD / 2 * varies <= AGREE_SECONDS else None

    # The moves of which nothing says by itself that sound is missing there. Up
    # to the last `asked` of them the clocks moved by `so_far`.
    untold: list[_Untold] = []
    so_far, asked, n = 0.0, 0, -1
    while (n := n + 1) < len(moves):
        move = moves[n]
        if move.joined and abs(move.by) <= STEP_SECONDS:
            # Each recording starts anew, and its sound ends with a whole packet.
            continue
        told, found = judged(n, n)
        if told == "lost":
            continue
        if not (untold and untold[-1].last == n - 1 and not move.joined
                and not moves[n - 1].joined and sound.played[move.first]
                - sound.played[moves[n - 1].last] < WINDOWS[0]):
            untold.append(_Untold(n, n))
        untold[-1].add(n, move.by)
        asked = min(asked, len(untold) - 1)
        on, back = zip((max(so_far, 0.0), min(so_far, 0.0)),
                       *(u.furthest() for u in untold[asked:]), strict=True)
        in_all = max(sum(on), sum(back), key=abs)
        if told is None and abs(in_all) <= AGREE_SECONDS:
            continue
        if told is None and (much := alone()) is not None:
            so_far, asked = much, len(untold)
            continue
        # Sound missing here and again shortly after: both as one.
        first, m = untold[-1].first, n
        while (told is None and move.by > 0 and m + 1 < len(moves) and moves[m + 1].by > 0
               and sound.played[moves[m + 1].first] - sound.played[move.last] <= WINDOWS[-1]):
            m += 1
            if judged(first, m)[0] == "lost":
                told = "lost"
                break
        if told == "lost":
            untold.pop()
            n = m
            continue
        where = f"{sound.place(move.first - 1, start):.2f} s"
        if told == "moved" and found is not None:
            return (f"the source's clocks contradict each other at {where}: {name} moves "
                    f"{abs(found[0]):.2f} s against the picture")
        return (f"{name}'s clock steps by {in_all:+.2f} s up to {where}, and it can't be told "
                f"whether sound is missing there or lies apart from the picture")
    return None


def _closed(sound: Sound, name: str, start: float) -> str | None:
    """Why a copy of an MPEG stream, whose reader closes a jump of one stream's
    clock, would have its sound apart from its picture; None where it won't."""
    for step in sound.steps:
        if step.by > TS_JUMP_SECONDS and not step.part:
            at = sound.place(step.before - 1, start)
            return (f"{name} lacks {step.by:.2f} s after {at:.2f} s, "
                    f"which a reader of the file closes")
    return None


def _moved(sound: Sound, made: Sequence[float], pictures: Sequence[float],
           by: Sequence[float], frame: float, name: str, start: float) -> str | None:
    """Why the sound made, its packets shown at `made`, does not lie to the
    picture as the source's does, None where it does. `pictures`: when the
    source's are shown, in order, and `by` how far each was moved."""
    if len(made) != sound.count:
        return f"{name} has {len(made)} packets, the source's {sound.count}"
    worst, where, ahead = 0.0, 0, sound.ahead
    # Of each part of the file its own pictures: from which on, to which.
    parts: dict[int, tuple[int, int]] = {}
    turns = [m for m in _moves_of(sound) if m.turned or m.among]
    for i, (place, laid) in enumerate(zip(sound.index, sound.at, strict=True)):
        while turns and i >= (turns[0].anew or turns[0].first):
            turn = turns.pop(0)
            if turn.turned:
                return (f"{name if turn.turned > 0 else 'the picture'}'s clock starts over at "
                        f"{sound.place(i, start):.2f} s, and it can't be told which pictures "
                        f"belong to {'it' if turn.turned > 0 else name}")
            ahead += 1
        laid += ahead * PART_SECONDS
        part = round(laid / PART_SECONDS)
        if part not in parts:
            parts[part] = (bisect.bisect_left(pictures, (part - 0.5) * PART_SECONDS),
                           bisect.bisect_left(pictures, (part + 0.5) * PART_SECONDS))
        first, last = parts[part]
        if first == last:
            return (f"{name}'s clock starts over at {sound.place(i, start):.2f} s, and it can't "
                    f"be told which pictures belong to it")
        n = min(max(bisect.bisect_right(pictures, laid) - 1, first), last - 1)
        apart = made[place] - clock_time(laid) - by[n]
        if abs(apart) > abs(worst) + ROUNDING_SECONDS:
            worst, where = apart, i
    if abs(worst) <= max(APART_SECONDS, APART_FRAMES * frame):
        return None
    return (f"{name} is {abs(worst):.2f} s apart from the picture at "
            f"{sound.place(where, start):.2f} s")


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


def _reasons(sounds: Sequence[Sound], start: float, closes: bool,
             made: Sequence[Sequence[float]] | None, pictures: Sequence[float],
             shown: Sequence[float], rate: float, frame: float) -> Iterator[str | None]:
    by = _moves(pictures, shown, rate) if made is not None and pictures and shown else []
    for n, sound in enumerate(sounds):
        name = f"sound track {n + 1}"
        if not sound.at:
            if sound.count:
                yield f"{name} has no times"
            continue
        yield _disagree(sound, name, start, pictures, frame)
        if made is not None:
            yield (_moved(sound, made[n], pictures, by, frame, name, start) if by
                   else "the pictures have no times")
        elif closes:
            yield _closed(sound, name, start)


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
    return next((why for why in _reasons(sounds, start, closes, made, pictures, shown, rate, frame)
                 if why is not None), None)
