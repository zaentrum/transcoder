# zaentrum/schemas files/v1/python/names.py at fdaa92d, copied as it is below this line.
"""A file's name turned into a path of this container, and back. Between the platform's
services a file is named by its volume and the path from the volume's top,
"media:/movies/3f/3f0c…/versions/91ab…/original.mkv", and each service has a mount table
of its own, MEDIA_VOLUMES.

The rule: zaentrum/zaentrum, spec/catalog/library.md, "How a file is named".
How this file applies it, and its examples: zaentrum/schemas, files/v1.

A service copies this file, files/v1/python/names.py of zaentrum/schemas, as it is, and
names the commit it took it from in a line above this text. Python 3.10 or later.
"""

from __future__ import annotations

import errno
import os
import posixpath
import re
import stat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

# Why a name or a path gave no result.
MALFORMED = "malformed"  # not exactly a name, or not exactly a full path
NOT_MOUNTED = "not-mounted"  # the volume is not in this service's table
STORAGE_AWAY = "storage-away"  # the storage's mark, or the volume's folder, is not there
OUTSIDE = "outside"  # on no volume, or it leads out of the roots
NOT_THERE = "not-there"  # the one answer that says something about the file

# The first volume.
MEDIA = "media"

_VOLUME = re.compile(r"[a-z][a-z0-9-]{0,29}")

# Looks for the mark of the volume's storage at place, this service's own, as
# mark(volume, place): None where it is that storage's, or where the volume is no
# storage; else why not.
Mark = Callable[[str, str], "str | None"]


class NameFault(Exception):
    """One of the answers above, and with NOT_MOUNTED and STORAGE_AWAY the volume. Any
    other error of check is the system's own OSError and says nothing about the file."""

    def __init__(self, answer: str, volume: str = "", why: str = "") -> None:
        super().__init__(": ".join(part for part in (answer, volume, why) if part))
        self.answer = answer
        self.volume = volume


def is_name(value: str) -> bool:
    """Tell a name from a full path: a full path begins with "/", anything else has to be
    a name."""
    if value.startswith("/"):
        return False
    _split(value)
    return True


@dataclass(frozen=True)
class Table:
    """A service's mount table: each volume and the folder it is mounted at in this
    container. No place lies inside another. `others`: the default table only, the folder
    that holds every further volume. Made by parse_table, new_table or default_table."""

    places: Mapping[str, str]
    others: str = ""

    def place(self, volume: str) -> str | None:
        """Where the volume is mounted here."""
        if volume in self.places:
            return self.places[volume]
        if self.others and _VOLUME.fullmatch(volume):
            return f"{self.others}/{volume}"
        return None

    def path(self, name: str) -> str:
        """Where the file of the name lies in this container, by the text alone."""
        volume, rest = _split(name)
        place = self.place(volume)
        if place is None:
            raise NameFault(NOT_MOUNTED, volume)
        return f"{place}/{rest}" if rest else place

    def name(self, path: str) -> str:
        """The name of what lies at the full path, by the text alone."""
        if not _readable(path) or not _exact(path):
            raise NameFault(MALFORMED)
        # No place lies inside another, so at most one holds the path: the longest there is.
        for volume, place in self.places.items():
            if _within(place, path):
                return f"{volume}:/{path[len(place):].removeprefix('/')}"
        if self.others and _within(self.others, path):
            volume, _, rest = path[len(self.others) + 1 :].partition("/")
            if volume not in self.places and _VOLUME.fullmatch(volume):
                return f"{volume}:/{rest}"
        raise NameFault(OUTSIDE)

    def check(self, name: str, roots: Iterable[str] | None = None, mark: Mark | None = None) -> str:
        """path, and then the disk: the volume's folder, the mark, the links, the roots and
        the file. Returns where the links lead, which is what to open; where a path is kept
        or compared, use path's.

        `roots` are the folders this service may read, full paths; None is the places of
        the table. `mark` is None with one storage, and no mark is read. check waits as
        long as the storage does."""
        path = self.path(name)
        volume = name.partition(":")[0]
        place = self.place(volume)
        failed: OSError | None = None
        try:
            no_folder = not stat.S_ISDIR(os.stat(place).st_mode)
        except (FileNotFoundError, NotADirectoryError):
            no_folder = True
        except OSError as e:
            no_folder, failed = False, e
        if no_folder and volume not in self.places:
            raise NameFault(NOT_MOUNTED, volume)
        if mark is not None and (why := mark(volume, place)) is not None:
            raise NameFault(STORAGE_AWAY, volume, why)
        if no_folder:
            raise NameFault(STORAGE_AWAY, volume)
        if failed is not None:
            raise failed

        try:
            real, there = _follow(path)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise NameFault(OUTSIDE, why=str(e)) from e
            raise
        if roots is None:
            roots = [*self.places.values(), *([self.others] if self.others else [])]
        for root in roots:
            if not root.startswith("/"):
                continue  # no folder is named: it holds nothing
            try:
                at, root_there = _follow(root)
            except OSError as e:
                failed = e
                continue
            if root_there and _within(at, real):
                if not there:
                    raise NameFault(NOT_THERE)
                return real
        if failed is not None:
            raise failed
        raise NameFault(OUTSIDE)


def parse_table(value: str) -> Table:
    """A value of MEDIA_VOLUMES, such as
    "media=/var/lib/katalog,fast=/var/lib/katalog-volumes/fast". Nothing is trimmed.
    Raises ValueError."""
    places: dict[str, str] = {}
    for entry in value.split(","):
        volume, found, place = entry.partition("=")
        if not found:
            raise ValueError(f"MEDIA_VOLUMES: {entry!r} is not volume=place")
        if volume in places:
            raise ValueError(f"MEDIA_VOLUMES: the volume {volume!r} is named twice")
        places[volume] = place
    return new_table(places)


def new_table(places: Mapping[str, str]) -> Table:
    """The table of these places. Raises ValueError."""
    if not places:
        raise ValueError("mount table: no volume")
    for volume, place in places.items():
        if not _VOLUME.fullmatch(volume):
            raise ValueError(f"mount table: {volume!r} is no volume's name")
        if not _readable(place) or not _exact(place) or place.rstrip(" \t\r\n") != place:
            raise ValueError(f"mount table: volume {volume}: {place!r} is not an exact full path")
        for other, at in places.items():
            if other != volume and _within(at, place):
                raise ValueError(f"mount table: the place of {volume} lies in the place of {other}")
    return Table(dict(places))


def default_table() -> Table:
    """The table of a service other than katalog-manager that has no MEDIA_VOLUMES: media
    at /var/lib/katalog, every further volume at /var/lib/katalog-volumes/<name>."""
    return Table({MEDIA: "/var/lib/katalog"}, "/var/lib/katalog-volumes")


def _split(name: str) -> tuple[str, str]:
    """A name's volume, and the path from the volume's top without the "/" it begins with,
    "" for the top itself."""
    volume, found, rest = name.partition(":")
    exact = rest == "/" or _exact(rest)
    if not found or not _VOLUME.fullmatch(volume) or not _readable(name) or not exact:
        raise NameFault(MALFORMED)
    return volume, rest[1:]


def _readable(text: str) -> bool:
    """Whether text can be passed on as it is: UTF-8 without a zero byte, and without
    U+FFFD, which a JSON writer or reader puts where it could not keep what was there."""
    try:
        text.encode()
    except UnicodeEncodeError:  # bytes of a file's name that are not UTF-8
        return False
    return "\0" not in text and "\ufffd" not in text


def _exact(path: str) -> bool:
    """Whether path is a full path with nothing to clean up: it begins with "/" and has no
    empty part, no "." and no "..", so no "/" at its end either."""
    return path.startswith("/") and not any(p in ("", ".", "..") for p in path[1:].split("/"))


def _within(folder: str, path: str) -> bool:
    """Whether path is folder or lies inside it, by whole parts."""
    return path == folder or path.startswith(folder.rstrip("/") + "/")


def _follow(path: str) -> tuple[str, bool]:
    """Where a full path leads once every link of it is followed, and whether something is
    there. From the first part that is not there the rest is taken as written, so a link
    that leads nowhere still says where it leads: one that holds another container's path
    is outside, and no file that is gone."""
    parts = path.split("/")
    real, links = "/", 0
    while parts:
        # real holds no link, so ".." is the folder above
        step = posixpath.normpath(posixpath.join(real, parts.pop(0)))
        try:
            mode = os.lstat(step).st_mode
        except (FileNotFoundError, NotADirectoryError):
            mode = None
        # Not there: nothing by this name, or more is to follow what is no folder.
        if mode is None or parts and not (stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
            return posixpath.normpath(posixpath.join(step, *parts)), False
        if not stat.S_ISLNK(mode):
            real = step
            continue
        links += 1
        if links > 40:
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), path)
        target = os.readlink(step)
        if target.startswith("/"):
            real = "/"
        parts[:0] = target.split("/")
    return real, True
