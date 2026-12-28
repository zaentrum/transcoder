"""A file's name and this container's paths: the one place a catalog's answer is turned
from the one into the other (zaentrum/zaentrum, spec/catalog/library.md, "How a file is
named").

Every request to the catalog asks for names (ASK). An answer that carries the header holds
names, "<volume>:/<path>", which this service turns into its own paths by its mount table,
MEDIA_VOLUMES (names.py); an answer without it holds full paths, used as they are. What goes
back has the form it had, and a log line writes a name where the record had one.

analyzer, packager and transcoder each keep this module: a name means the same in all three.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from . import names

HEADER = "Zaentrum-File-Names"
# What every request to the catalog carries.
ASK = {HEADER: "1"}
VARIABLE = "MEDIA_VOLUMES"
# Where the first volume is mounted with no table of its own.
_MEDIA_PLACE = names.default_table().places[names.MEDIA]


def table() -> names.Table:
    """This service's mount table: MEDIA_VOLUMES, else the default one. ValueError where
    MEDIA_VOLUMES is refused, set and empty included."""
    value = os.environ.get(VARIABLE)
    return names.default_table() if value is None else names.parse_table(value)


def media_place() -> str:
    """Where the first volume is mounted here. The default place where the table has none,
    or is refused: the start then stops with that (main)."""
    try:
        return table().places.get(names.MEDIA, _MEDIA_PLACE)
    except ValueError:
        return _MEDIA_PLACE


def own_places() -> dict[str, str] | None:
    """The further volumes of a table of this service's own, {name: place}. None with the
    default table, under which every folder of its `others` is one."""
    if os.environ.get(VARIABLE) is None:
        return None
    return {v: p for v, p in table().places.items() if v != names.MEDIA}


@dataclass(frozen=True)
class Record:
    """A catalog's answer, read."""

    # The answer with every place in it a path of this container. Where `fault` is set, a
    # name that could not be turned into one stands as it was: nothing may be opened.
    body: Any
    # Whether the answer holds names.
    named: bool = False
    # The names whose files a run opens, to check on the disk before it starts (check).
    opened: tuple[str, ...] = ()
    # Why a name of the record can't be used here; NOT_MOUNTED before MALFORMED.
    fault: names.NameFault | None = None


_said = threading.local()
_last = False    # for a thread that read no record itself


def read(body: Any, headers: Mapping[str, str] | None, places: Iterable[str],
         opened: Iterable[str] = ()) -> Record:
    """The answer `body` with `headers`. `places` are the fields of it that hold a place,
    "a.b" for a field of an object and "a.*.b" for one of each object of a list; `opened`
    those of them whose files a run opens. The answer's header alone says whether it holds
    names."""
    global _last
    named = headers is not None and headers.get(HEADER) == "1"
    _said.named = _last = named
    if not named:
        return Record(body)
    mount = table()
    check_these: list[str] = []
    faults: list[names.NameFault] = []
    opened = frozenset(opened)

    def place(value: Any, field: str) -> Any:
        if not isinstance(value, str) or not value or value.startswith("/"):
            return value
        try:
            path = mount.path(value)
            volume = value.partition(":")[0]
            if volume not in mount.places and not _mounted(mount, volume):
                raise names.NameFault(names.NOT_MOUNTED, volume)
        except names.NameFault as e:
            faults.append(e)
            return value
        if field in opened:
            check_these.append(value)
        return path

    def walk(node: Any, parts: list[str], field: str) -> Any:
        part, rest = parts[0], parts[1:]
        if part == "*":
            if not isinstance(node, list):
                return node
            return [walk(v, rest, field) if rest else place(v, field) for v in node]
        if not isinstance(node, dict) or part not in node:
            return node
        out = dict(node)
        out[part] = walk(node[part], rest, field) if rest else place(node[part], field)
        return out

    for field in places:
        body = walk(body, field.split("."), field)
    faults.sort(key=lambda f: f.answer != names.NOT_MOUNTED)
    return Record(body, True, tuple(check_these), faults[0] if faults else None)


def speaking(named: bool) -> None:
    """For a thread, or a process, that works on a record another one read: whether that
    record holds names, said before anything is said of it."""
    _said.named = named


def _mounted(mount: names.Table, volume: str) -> bool:
    """Whether a further volume of the default table is mounted: its folder is listed. The
    folder itself is not asked, which a share that is away would leave waiting."""
    try:
        return volume in os.listdir(mount.others)
    except OSError:
        return False


def check(opened: Iterable[str]) -> names.NameFault | None:
    """The disk's answer about the names a run is to open, before it starts: the volume's
    folder, and that no link leads out of the table's places. None where the run may go on:
    a file that is not there, and an error of the system, are the run's own to meet. Waits as
    long as the storage does, so it is called where the run's own accesses are."""
    mount = table()
    for name in opened:
        try:
            mount.check(name)
        except names.NameFault as e:
            if e.answer != names.NOT_THERE:
                return e
        except OSError:
            pass
    return None


def holds_names() -> bool:
    """Whether the record this thread speaks of holds names."""
    return getattr(_said, "named", _last)


def as_names(text: str) -> str:
    """`text` with every path on a volume of this container written as its name, where the
    record it speaks of holds names; else as it is."""
    if not holds_names():
        return text
    mount = table()
    # What ends a place in a sentence; "-" or a letter would be another folder.
    ends = r"(?=/|$|[\s'\"`),:;\]}>]|\.(?:\s|$))"
    for volume, place in mount.places.items():
        text = re.sub(rf"(?<![\w./-]){re.escape(place)}{ends}(/?)",
                      lambda m, v=volume: f"{v}:/", text)
    if mount.others:
        text = re.sub(rf"(?<![\w./-]){re.escape(mount.others)}/([a-z][a-z0-9-]{{0,29}}){ends}(/?)",
                      lambda m: f"{m.group(1)}:/", text)
    return text


def log_names(_logger: Any, _method: str, event: dict[str, Any]) -> dict[str, Any]:
    """A structlog processor: a name where the record had a name (as_names)."""
    if not holds_names():
        return event

    def turned(value: Any) -> Any:
        if isinstance(value, str):
            return as_names(value)
        if isinstance(value, os.PathLike):
            return as_names(os.fspath(value))
        if isinstance(value, dict):
            return {k: turned(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [turned(v) for v in value]
        return value

    return {k: turned(v) for k, v in event.items()}
