"""Why a run of a step ended, as the code a report names in `reasonCode`
(the catalog's table of reasons). The code is set where the thing happens:
an argument of the report, or an attribute of what is raised or returned
there. No code is read out of a text; what has none is OTHER."""

from __future__ import annotations

import os
from pathlib import Path

COMPLETE = "complete"
COPIED = "copied"
NOT_VIDEO = "not-video"
FILE_MISSING = "file-missing"
FILE_UNREADABLE = "file-unreadable"
DISC_IMAGE = "disc-image"
REFUSED = "refused"
ENCODE_FAILED = "encode-failed"
NOT_WHOLE = "not-whole"
TIMED_OUT = "timed-out"
OTHER = "other"

# The codes a report may name, by the status that ends the run. A status that
# is none of these (in_progress, pending) ends nothing and names no code.
BY_STATUS: dict[str, frozenset[str]] = {
    "done": frozenset({COMPLETE}),
    "not_applicable": frozenset({COPIED}),
    "skipped": frozenset({NOT_VIDEO, OTHER}),
    "failed": frozenset({FILE_MISSING, FILE_UNREADABLE, DISC_IMAGE, REFUSED, ENCODE_FAILED,
                         NOT_WHOLE, TIMED_OUT, OTHER}),
}

# A disc image, by its file's extension, as the catalog tells one.
DISC_IMAGE_SUFFIXES = frozenset({".iso", ".img"})


def check(status: str, code: str | None) -> None:
    """TypeError where a report of `status` can't name `code`: a status that
    ends a run without one of its codes, any other with one."""
    allowed = BY_STATUS.get(status)
    if allowed is None:
        if code is not None:
            raise TypeError(f"a {status} report ends nothing: it names no reason code")
    elif code not in allowed:
        raise TypeError(f"a {status} report needs a reason code of its own, not {code!r}")


class Why(str):
    """A text that says why, and its code."""

    reason_code: str

    def __new__(cls, text: str, reason_code: str) -> Why:
        why = super().__new__(cls, text)
        why.reason_code = reason_code
        return why

    def __getnewargs__(self) -> tuple[str, str]:  # type: ignore[override]
        return str(self), self.reason_code


def code_of(said: object) -> str:
    """The code that what was raised or returned carries; OTHER for none."""
    return getattr(said, "reason_code", OTHER)


def gone(path: str | os.PathLike[str]) -> bool:
    """Whether no file is at `path`."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def unread(path: str | os.PathLike[str]) -> str:
    """The code of a source that could not be read."""
    if gone(path):
        return FILE_MISSING
    if Path(path).suffix.lower() in DISC_IMAGE_SUFFIXES:
        return DISC_IMAGE
    return FILE_UNREADABLE
