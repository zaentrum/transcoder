"""The catalog client's requests, against a fake catalog API (an httpx
mock transport): what the worker sends for an item's transcode step and
for an extra's, and how it reads the worker records, their `library`
block (the v2 library layout) included."""

from __future__ import annotations

import json

import httpx
import pytest

from transcoder.katalog import (
    ClaimedExtra,
    ClaimedItem,
    KatalogClient,
    LibraryRecord,
    Unavailable,
    Unrecorded,
)

BASE = "http://catalog.test"
ITEM = "7a1c0de0-0000-4000-8000-000000000001"
EXTRA = "1b5c2a8e-0000-4000-8000-0000000000e1"
PARENT = "ea886f9b-0d06-4f0f-babb-d2a1162f9b01"

RECORD = {
    "id": EXTRA, "type": "extra", "parentId": PARENT, "parentType": "movie",
    "parentTitle": "Big Buck Bunny", "kind": "trailer", "title": "Trailer", "language": "en",
    "seasonNumber": None, "path": "/var/lib/katalog/extras/big-buck-bunny/trailer.mov",
    "state": "queued",
}


def client_for(handler) -> tuple[KatalogClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 300})
        seen.append(request)
        return handler(request)

    client = KatalogClient(BASE, f"{BASE}/token", "worker", "not-a-secret")
    client._http = httpx.Client(transport=httpx.MockTransport(transport))
    return client, seen


def test_get_extra_reads_the_worker_record() -> None:
    client, seen = client_for(lambda _r: httpx.Response(200, json=RECORD))
    extra = client.get_extra(EXTRA)
    assert extra == ClaimedExtra(id=EXTRA, parent_id=PARENT, kind="trailer", title="Trailer",
                                 path=RECORD["path"], state="queued")
    assert extra.type == "extra"
    assert not extra.removed
    [request] = seen
    assert (request.method, request.url.path) == ("GET", f"/api/analyze/extras/{EXTRA}")
    assert request.headers["authorization"] == "Bearer t"


def test_get_extra_unknown_or_removed_is_none() -> None:
    client, _ = client_for(lambda _r: httpx.Response(404))
    assert client.get_extra(EXTRA) is None


def test_get_extra_that_says_it_was_removed() -> None:
    body = {**RECORD, "removedAt": "2026-10-05T08:00:00Z"}
    client, _ = client_for(lambda _r: httpx.Response(200, json=body))
    extra = client.get_extra(EXTRA)
    assert extra is not None and extra.removed


READS = [
    lambda client: client.get_item(ITEM),
    lambda client: client.get_steps(ITEM),
    lambda client: client.get_extra(EXTRA),
]
READ_IDS = ["item", "steps", "extra"]


@pytest.mark.parametrize("read", READS, ids=READ_IDS)
@pytest.mark.parametrize("answer", [
    httpx.Response(500), httpx.Response(503), httpx.ConnectError("down"),
    httpx.ReadTimeout("slow"),
], ids=["500", "503", "refused", "timeout"])
def test_a_read_the_catalog_cannot_answer_is_unavailable(read, answer) -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    client, _ = client_for(handler)
    with pytest.raises(Unavailable):
        read(client)


@pytest.mark.parametrize("read", READS, ids=READ_IDS)
@pytest.mark.parametrize(("status", "limited"), [
    (500, True), (501, False), (502, False), (503, False), (504, False),
])
def test_only_a_plain_500_is_not_waited_for_without_end(read, status, limited) -> None:
    client, _ = client_for(lambda _r: httpx.Response(status))
    with pytest.raises(Unavailable) as raised:
        read(client)
    assert (raised.value.reason, raised.value.limited) == (f"http {status}", limited)


@pytest.mark.parametrize("read", READS, ids=READ_IDS)
@pytest.mark.parametrize("answer", [
    httpx.Response(400), httpx.Response(401), httpx.Response(403), httpx.Response(500),
    httpx.Response(200, json={}), httpx.Response(200, text="<html>starting</html>"),
], ids=["400", "401", "403", "500", "no-token", "unreadable"])
def test_no_token_is_unavailable_whatever_its_endpoint_says(read, answer) -> None:
    client = KatalogClient(BASE, f"{BASE}/token", "worker", "not-a-secret")
    client._http = httpx.Client(transport=httpx.MockTransport(lambda _r: answer))
    with pytest.raises(Unavailable) as raised:
        read(client)
    assert not raised.value.limited


@pytest.mark.parametrize("read", READS, ids=READ_IDS)
@pytest.mark.parametrize("status", [401, 403, 408, 429])
def test_the_statuses_that_say_nothing_of_the_title_are_unavailable(read, status) -> None:
    client, _ = client_for(lambda _r: httpx.Response(status))
    with pytest.raises(Unavailable) as raised:
        read(client)
    assert (raised.value.reason, raised.value.limited) == (f"http {status}", False)


@pytest.mark.parametrize("read", [READS[0], READS[2]], ids=["item", "extra"])
def test_a_record_the_catalog_refuses_raises_as_before(read) -> None:
    client, _ = client_for(lambda _r: httpx.Response(400))
    with pytest.raises(httpx.HTTPStatusError):
        read(client)


def test_a_step_list_the_catalog_refuses_reads_as_none_as_before() -> None:
    client, _ = client_for(lambda _r: httpx.Response(400))
    assert client.get_steps(ITEM) == {}


def test_get_extra_keeps_the_id_it_asked_for() -> None:
    # The inbox is named after the id; the one the request named is it.
    client, _ = client_for(lambda _r: httpx.Response(200, json={**RECORD, "id": "other"}))
    assert client.get_extra(EXTRA).id == EXTRA


def test_extra_step_is_put_with_the_item_step_body() -> None:
    client, seen = client_for(lambda _r: httpx.Response(200, json={}))
    client.upsert_extra_step(EXTRA, "in_progress")
    client.upsert_extra_step(EXTRA, "done", details="profile=x264-720p", reason_code="complete")
    client.upsert_extra_step(EXTRA, "failed", error="e" * 600, reason_code="encode-failed")
    assert [(r.method, r.url.path) for r in seen] == [
        ("PUT", f"/api/analyze/extras/{EXTRA}/steps/transcode")] * 3
    assert [json.loads(r.content) for r in seen] == [
        {"status": "in_progress"},
        {"status": "done", "details": "profile=x264-720p", "reasonCode": "complete"},
        {"status": "failed", "error": "e" * 500, "reasonCode": "encode-failed"},
    ]


def test_item_step_is_put_where_it_always_was() -> None:
    client, seen = client_for(lambda _r: httpx.Response(200, json={}))
    client.upsert_step(ITEM, "not_applicable", details="skip codec=hevc", reason_code="copied")
    [request] = seen
    assert request.method == "PUT"
    assert request.url.path == f"/api/analyze/items/{ITEM}/steps/transcode"
    assert json.loads(request.content) == {"status": "not_applicable", "details": "skip codec=hevc",
                                           "reasonCode": "copied"}


# ------------------------------------------------------- the library block
# The worker records on the v2 library layout, as the catalog's contract
# (platform-library/1) shapes them.
ITEM_RECORD = {
    "id": ITEM, "type": "movie", "title": "Sintel", "year": 2010, "durationMs": 888000,
    "path": "/var/lib/katalog/.work/incoming/Sintel (2010).mkv", "seasonNumber": None,
    "episodeNumber": None, "seriesTmdbId": None, "movieTmdbId": 45745,
    "hasOwnPoster": False, "hasOwnBackdrop": False,
    "library": {
        "contract": 1, "root": "/var/lib/katalog",
        "itemDir": f"/var/lib/katalog/movies/7a/{ITEM}", "blocked": None,
        "source": {"sourceId": "0b6c", "recorded": False,
                   "recordDir": f"/var/lib/katalog/movies/7a/{ITEM}/sources/0b6c",
                   "libraryPath": "Sintel (2010).mkv", "sizeBytes": 1234567890,
                   "qh1": "sha256:" + "0" * 64},
        "inboxDir": f"/var/lib/katalog/.work/inbox/{ITEM}",
        "build": {"versionId": "9a2e", "stagingDir": "/var/lib/katalog/.work/staging/9a2e",
                  "versionDir": f"/var/lib/katalog/movies/7a/{ITEM}/versions/9a2e",
                  "createdBy": "katalog-manager", "chapters": None, "chaptersFrom": None,
                  "segments": []},
        "current": None,
    },
}
EXTRA_LIBRARY = {
    "contract": 1, "itemDir": f"/var/lib/katalog/movies/ea/{PARENT}",
    "inboxDir": f"/var/lib/katalog/.work/inbox/extra-{EXTRA}",
    "stagingDir": f"/var/lib/katalog/.work/staging/extra-{EXTRA}",
    "extraDir": f"/var/lib/katalog/movies/ea/{PARENT}/extras/{EXTRA}", "recorded": False,
    "record": {"kind": "trailer", "title": "Trailer", "localizedTitles": {}, "language": "zxx",
               "seasonNumber": None, "origin": None, "createdAt": "2026-10-06T08:00:00Z",
               "createdBy": "katalog-manager/api"},
    "original": {"name": "trailer.mov", "sizeBytes": 123456789, "qh1": "sha256:" + "0" * 64},
}


def test_get_item_reads_the_library_block() -> None:
    client, seen = client_for(lambda _r: httpx.Response(200, json=ITEM_RECORD))
    item = client.get_item(ITEM)
    assert item.library == LibraryRecord(contract=1,
                                         inbox_dir=f"/var/lib/katalog/.work/inbox/{ITEM}")
    assert item.path == ITEM_RECORD["path"]
    [request] = seen
    assert (request.method, request.url.path) == ("GET", f"/api/analyze/items/{ITEM}")


def test_get_extra_reads_the_library_block() -> None:
    client, _ = client_for(lambda _r: httpx.Response(200, json={**RECORD,
                                                                 "library": EXTRA_LIBRARY}))
    assert client.get_extra(EXTRA).library == LibraryRecord(
        contract=1, inbox_dir=f"/var/lib/katalog/.work/inbox/extra-{EXTRA}")


@pytest.mark.parametrize("body", [{}, {"library": None}])
def test_a_record_without_a_library_block_is_the_legacy_layout(body: dict) -> None:
    item_body = {k: v for k, v in ITEM_RECORD.items() if k != "library"}
    client, _ = client_for(lambda _r: httpx.Response(200, json={**item_body, **body}))
    assert client.get_item(ITEM).library is None
    client, _ = client_for(lambda _r: httpx.Response(200, json={**RECORD, **body}))
    assert client.get_extra(EXTRA).library is None
    assert ClaimedItem.from_json({**item_body, **body}).library is None


@pytest.mark.parametrize(("block", "expected"), [
    ({"contract": 1}, LibraryRecord(contract=1, inbox_dir=None)),
    ({"contract": 1, "inboxDir": ""}, LibraryRecord(contract=1, inbox_dir=None)),
    ({"contract": 1, "inboxDir": 7}, LibraryRecord(contract=1, inbox_dir=None)),
    ({"inboxDir": "/w/inbox/x"}, LibraryRecord(contract=None, inbox_dir="/w/inbox/x")),
    ({"contract": 2, "inboxDir": "/w/inbox/x"}, LibraryRecord(contract=2, inbox_dir="/w/inbox/x")),
    ("v2", LibraryRecord(contract=None, inbox_dir=None)),
    ([], LibraryRecord(contract=None, inbox_dir=None)),
])
def test_a_library_block_says_v2_even_when_it_is_unusable(block: object,
                                                          expected: LibraryRecord) -> None:
    # Kept as it reads, never dropped: the worker refuses it, rather than
    # falling back to the legacy inbox, where a v2 packager never looks.
    assert LibraryRecord.from_json(block) == expected


def answering(answer):
    """A client whose every call meets `answer`."""
    def handler(_r: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, text="boom")

    return client_for(handler)[0]


# Every write that records what became of a title.
RECORDS = [
    lambda client: client.upsert_step(ITEM, "done", reason_code="complete"),
    lambda client: client.upsert_step(ITEM, "not_applicable", reason_code="copied"),
    lambda client: client.upsert_step(ITEM, "failed", error="boom", reason_code="other"),
    lambda client: client.upsert_extra_step(EXTRA, "done", reason_code="complete"),
    lambda client: client.upsert_extra_step(EXTRA, "failed", error="boom", reason_code="other"),
    lambda client: client.fail(ITEM, "boom", reason_code="other"),
]
RECORD_IDS = ["done", "not-applicable", "failed", "extra-done", "extra-failed", "fail"]
NOT_TAKEN = [500, 502, 401, 403, 408, 429, httpx.ConnectError("down")]
NOT_TAKEN_IDS = ["500", "502", "401", "403", "408", "429", "refused"]


@pytest.mark.parametrize("record", RECORDS, ids=RECORD_IDS)
@pytest.mark.parametrize("answer", NOT_TAKEN, ids=NOT_TAKEN_IDS)
def test_a_record_that_is_not_taken_raises_and_can_be_sent_again(record, answer) -> None:
    client = answering(answer)
    with pytest.raises(Unrecorded) as raised:
        record(client)
    with pytest.raises(Unrecorded):
        raised.value.again()


@pytest.mark.parametrize("record", RECORDS, ids=RECORD_IDS)
@pytest.mark.parametrize("status", [200, 404, 409])
def test_a_record_taken_or_of_an_unknown_title_is_done_with(record, status) -> None:
    record(answering(status))


def test_a_refusal_of_a_result_is_done_with_and_one_of_a_failure_is_not() -> None:
    client = answering(400)
    client.upsert_step(ITEM, "done", reason_code="complete")
    with pytest.raises(Unrecorded):
        client.upsert_step(ITEM, "failed", error="boom", reason_code="other")
    with pytest.raises(Unrecorded):
        client.fail(ITEM, "boom", reason_code="other")


@pytest.mark.parametrize("answer", NOT_TAKEN, ids=NOT_TAKEN_IDS)
def test_the_heartbeat_is_best_effort(answer) -> None:
    client = answering(answer)
    client.upsert_extra_step(EXTRA, "in_progress")  # logged, never raised
    client.upsert_step(ITEM, "in_progress")
