"""The rule of a file's name, as this service keeps it: names.py is a copy of the reference
implementation (zaentrum/schemas, files/v1/python/names.py), and fixtures/names.json a copy
of its examples (files/v1/names.json), both at commit
fdaa92d33041605e5c10bc4eb30de143da83a5ab. A copy is changed there first, then taken over
here with its commit and its digest."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from transcoder import names

COMMIT = "fdaa92d33041605e5c10bc4eb30de143da83a5ab"
RULE_SHA256 = "a73529009190a1344b8ab4467697c01b4a72ca78f8ed2d67d56de166ac5996d0"
EXAMPLES_SHA256 = "153614fd88ea1b40698b93dd918c2b265cbf8fc7390ec5791f2e90e56aa9fdab"
EXAMPLES = Path(__file__).parent / "fixtures" / "names.json"


def _cases(disk: str = "{disk}") -> list[dict]:
    return json.loads(EXAMPLES.read_text(encoding="utf-8").replace("{disk}", disk))["cases"]


def test_the_copies_are_the_commits() -> None:
    note, _, body = Path(names.__file__).read_bytes().partition(b"\n")
    assert COMMIT[:7].encode() in note
    assert hashlib.sha256(body).hexdigest() == RULE_SHA256
    assert hashlib.sha256(EXAMPLES.read_bytes()).hexdigest() == EXAMPLES_SHA256


def _table(of: object) -> names.Table:
    if isinstance(of, str):
        return names.parse_table(of)
    return names.default_table() if of is None else names.new_table(of)


def _build(disk: list[dict]) -> None:
    for entry in disk:
        at = Path(entry.get("dir") or entry.get("file") or entry["link"])
        if "dir" in entry:
            at.mkdir(parents=True, exist_ok=True)
            continue
        at.parent.mkdir(parents=True, exist_ok=True)
        if "file" in entry:
            at.write_text(entry.get("text", ""), encoding="utf-8")
        else:
            os.symlink(entry["to"], at)


def _mark(storages: dict | None) -> names.Mark | None:
    if storages is None:
        return None

    def read(volume: str, place: str) -> str | None:
        if volume not in storages:
            return None
        try:
            said = json.loads(Path(place, ".storage.json").read_bytes())["storage"]
        except (OSError, ValueError, KeyError) as e:
            return str(e)
        return None if said == storages[volume] else f"the mark is of storage {said!r}"

    return read


def _run(case: dict, disk: str) -> dict:
    op, value = case["op"], case.get("value")
    if "valueHex" in case:  # as Python reads a file's name
        value = bytes.fromhex(case["valueHex"]).decode("utf-8", "surrogateescape")
    if op == "table":
        try:
            return {"places": dict(_table(case["table"]).places)}
        except ValueError:
            return {"refused": True}
    try:
        if op == "kind":
            return {"is": "name" if names.is_name(value) else "path"}
        of = _table(case["table"])
        if op == "path":
            return {"path": of.path(value)}
        if op == "name":
            return {"name": of.name(value)}
        assert op == "check", op
        if case["table"] is None:  # the default table's two places, below the disk
            of = names.Table({names.MEDIA: disk + of.places[names.MEDIA]}, disk + of.others)
        _build(case["disk"])
        return {"path": of.check(value, case.get("roots"), _mark(case.get("storages")))}
    except names.NameFault as fault:
        volume = {"volume": fault.volume} if fault.volume else {}
        return {"answer": fault.answer} | volume


@pytest.mark.parametrize("number", range(len(_cases())), ids=[c["case"] for c in _cases()])
def test_every_example(number: int, tmp_path: Path) -> None:
    disk = os.path.realpath(tmp_path)
    case = _cases(disk)[number]
    assert _run(case, disk) == case["expect"]
