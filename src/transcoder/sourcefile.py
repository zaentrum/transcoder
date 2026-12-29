"""The file a run reads. renditions.json names it by its size and quick hash
(`source.sizeBytes`, `source.qh1`), so that the packager refuses a handoff
made from another file than the one the title has by then."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from . import reasons, storage
from .ffmpeg import TranscodeError

# How much of each end of a file its quick hash reads.
QH1_CHUNK = 64 * 1024


def qh1(path: Path) -> str:
    """The quick hash the catalog and the packager take of a file (qh1):
    sha256(first 64 KiB || last 64 KiB || uint64be(size)), the last 64 KiB
    only of a file larger than that. Two reads however large the file is."""
    size = os.path.getsize(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(QH1_CHUNK))
        if size > QH1_CHUNK:
            f.seek(size - QH1_CHUNK)
            h.update(f.read(QH1_CHUNK))
    h.update(size.to_bytes(8, "big"))
    return "sha256:" + h.hexdigest()


@dataclass(frozen=True)
class SourceFile:
    """A file as it was before a run read it."""
    path: Path
    size_bytes: int
    qh1: str
    mtime_ns: int

    def named_if_unchanged(self) -> dict[str, int | str]:
        """The keys renditions.json's `source` names it by, while its path
        still holds the file that was read: the same size, modification time
        and quick hash, taken again. Not the inode: some network file systems
        give an unchanged file another one. A run over a file replaced or
        written meanwhile fails (TranscodeError): what it made may be of
        neither."""
        try:
            now = read_source_file(self.path)
        except OSError as e:
            storage.raise_if_storage("source file", e, reads=self.path)
            raise TranscodeError(
                f"source file gone during the encode: {self.path}: {e.strerror}",
                reasons.unread(self.path)) from e
        if now != self:
            raise TranscodeError(f"source file changed during the encode: {self.path}")
        return {"sizeBytes": self.size_bytes, "qh1": self.qh1}


def read_source_file(path: Path) -> SourceFile:
    """`path` as it is now. Raises OSError when it can't be read."""
    st = os.stat(path)
    return SourceFile(path, st.st_size, qh1(path), st.st_mtime_ns)
