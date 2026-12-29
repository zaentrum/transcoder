"""HTTP client for the katalog Spring app.

The transcoder is a pure Kafka consumer now; the katalog HTTP calls it
still makes are all state reads + step writes (the DB step rows are the
state the Activity monitor reads — the worker never claims over HTTP):
  * `GET  /api/analyze/items/{id}` — resolve one item to its full detail
    (id, type, title, year, durationMs, path, season/episode, tmdb ids).
    Driven by the itemId in the consumed `stube.catalog.item.analyzed`
    event. Returns None on 404 / no primary path. On the v2 library
    layout the record carries a `library` block, whose `inboxDir` is
    where the handoff goes (LibraryRecord).
  * `GET  /api/analyze/items/{id}/steps` — read the current status of
    every step. The event loop uses this as the idempotency guard: if
    `transcode` is already finished (done / not_applicable / skipped),
    skip the encode but still emit the next event so the chain isn't
    stuck.
  * `PUT  /api/analyze/items/{id}/steps/transcode` — flip the step to
    in_progress / done / skipped / not_applicable / failed as the
    worker progresses. Setting transcode to a terminal state on the
    Java side will also push the chain forward by inserting
    `package=pending` for the next worker.
  * `POST /api/analyze/items/{id}/fail` — last-resort hard fail when
    the loop cannot even attribute the error to the transcode step (a
    record it cannot read, an error of its own). The catalog records it
    on the `scan` step.

The extras mode (extras.py) makes the same two kinds of call for an
extra — a trailer, a featurette — which the catalog keeps and packages
apart from its title:
  * `GET  /api/analyze/extras/{id}` — the extra's worker record (its
    title, parent, kind, source path and state, and on the v2 library
    layout its `library` block, as an item's). 404 when the catalog
    doesn't know it or has removed it.
  * `PUT  /api/analyze/extras/{id}/steps/transcode` — the extra's
    transcode step, with the body an item's step takes.

And one call of its own (rules.py): `PUT /api/analyze/rules/transcoder`,
the rules this transcoder runs with, at its start and every ten minutes.

Token refresh on 401 is handled here so the worker loop stays
straightforward. Same shape as packager/katalog.py — the two clients
are intentionally parallel so anyone reading both sees the same
shape.

Every request asks for names (mounts.ASK). Where a record's answer holds
them, each place in it is made a path of this container here, where the
record is read; what a report says of a path is the name again.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import structlog

from . import mounts, reasons

log = structlog.get_logger(__name__)

# The fields of an item's and of an extra's worker record that hold a place this
# transcoder reads, and of them those whose files a run opens (mounts.read).
RECORD_PLACES = ("path", "library.inboxDir", "library.storage.root")
RECORD_OPENED = ("path", "library.inboxDir")

# Keycloak default for client_credentials is 300 s; refresh 30 s ahead
# so we never send a token within seconds of expiry.
TOKEN_REFRESH_LEAD_SECONDS = 30

# The contract of the worker records' `library` block this transcoder
# reads (`"contract": 1`).
LIBRARY_CONTRACT = 1

# Statuses that say nothing about the title asked for: the catalog takes no
# call from this worker (401, 403), or none just now (408, 429).
AWAY_STATUSES = frozenset({401, 403, 408, 429})

# What a write is answered when nothing is left to record: the catalog does
# not know the title, or (an extra's step) its file is gone.
GONE_STATUSES = frozenset({404, 409})

# What a title waits for, in the catalog's words: its storage is away, or has
# no room. A step reported `pending` with details "waits_for=<one>" says so,
# and so does a 503 to a record's read, in its `reason`.
WAITS_AWAY = "storage-away"
WAITS_NO_ROOM = "no-room"
WAITS = frozenset({WAITS_AWAY, WAITS_NO_ROOM})


class Waits(Exception):
    """The catalog answers that a title waits for its storage: its step says
    so already, no attempt is counted, and the catalog sends the message
    again. Nothing is reported."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _waits_for(resp: httpx.Response) -> str | None:
    """What a 503 says the title waits for; None for any other."""
    try:
        reason = resp.json()["reason"]
    except (ValueError, KeyError, TypeError):
        return None
    return reason if isinstance(reason, str) and reason in WAITS else None


class Unavailable(Exception):
    """The catalog cannot answer a read: it is not reached, does not answer
    in time, answers 5xx or one of AWAY_STATUSES; no token can be had,
    whatever its endpoint says; for a step list also an answer that cannot
    be read. Nothing is known about the work then, so its message must not
    be committed. A catalog's other 4xx is not this.

    `limited`: the catalog answered, and it may be this one title it cannot
    answer for (a plain 500, a step list that cannot be read), so the loops
    do not wait for it for ever."""

    def __init__(self, reason: str, *, limited: bool = False) -> None:
        super().__init__(reason)
        # The error's class name or the status: never an address.
        self.reason = reason
        self.limited = limited


class Unrecorded(Exception):
    """The catalog has not taken what became of a title, so its message must
    not be committed. `again` sends that record and does nothing else.

    `failure`: the record says the title failed, and is never given up.
    `limited`: a result met a plain 500, and is waited for as long as a read
    that does."""

    def __init__(self, reason: str, again: Callable[[], None], *, failure: bool,
                 limited: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.again = again
        self.failure = failure
        self.limited = limited

    def followed_by(self, then: Callable[[], None]) -> Unrecorded:
        """The same, with `then` to be done once the record is taken."""
        first = self.again

        def both() -> None:
            first()
            then()

        return Unrecorded(self.reason, both, failure=self.failure, limited=self.limited)


@dataclass(frozen=True)
class LibraryRecord:
    """A worker record's `library` block. The catalog adds it to an item's
    and to an extra's record once it runs the v2 library layout; without
    it (absent, or null) the workers keep their legacy behaviour.

    The transcoder reads one path from it, `inboxDir`: the directory its
    handoff goes to, `<work root>/inbox/<itemId>` for an item and
    `<work root>/inbox/extra-<extraId>` for an extra. The catalog decides
    it, and the packager reads it back from the same record; the block's
    other keys (the title's folder, the version being built, ...) are the
    packager's. With several storages it also reads `storage`, the one the
    title is on (storage.parse, worker.storage_of)."""
    contract: object
    inbox_dir: str | None
    # library.storage as it came; None with one storage.
    storage: object = None

    @classmethod
    def from_json(cls, block: object) -> LibraryRecord | None:
        """None for the legacy layout (no block, or null). A block that is
        not an object, or names no inboxDir, still says v2: the worker
        refuses it (worker.handoff_inbox) rather than guess a place."""
        if block is None:
            return None
        if not isinstance(block, dict):
            return cls(contract=None, inbox_dir=None)
        inbox = block.get("inboxDir")
        return cls(
            contract=block.get("contract"),
            inbox_dir=inbox if isinstance(inbox, str) and inbox else None,
            storage=block.get("storage"),
        )


@dataclass
class ClaimedItem:
    id: str
    type: str
    title: str
    year: int | None
    duration_ms: int | None
    path: str
    # The record's `library` block (v2 layout): where the handoff goes.
    # None on the legacy layout.
    library: LibraryRecord | None = None
    # The source's field order as its stored source record says it
    # (`sourceFieldOrder`, "tb" say), where the record gives one: it stands in
    # for the stream's own when the file is a copy that lost the container's
    # mark. None: the stream's.
    field_order: str | None = None
    # Whether the record named its files, why a name of it can't be used here
    # (answer, volume: nothing is opened then), and the names to ask the disk
    # about before a run (mounts.check).
    named: bool = False
    fault: tuple[str, str] | None = None
    opened: tuple[str, ...] = ()

    @classmethod
    def from_json(
        cls, body: dict[str, Any], record: mounts.Record | None = None
    ) -> ClaimedItem:
        """The record of `body`; `record` is what reading its answer found
        (mounts.read), None for a body as it stands."""
        record = record or mounts.Record(body)
        body = record.body
        order = body.get("sourceFieldOrder")
        return cls(
            named=record.named,
            fault=_fault(record),
            opened=record.opened,
            id=body["id"],
            type=body["type"],
            title=body.get("title") or "",
            year=body.get("year"),
            duration_ms=body.get("durationMs"),
            path=body["path"],
            library=LibraryRecord.from_json(body.get("library")),
            field_order=str(order).strip().lower() if isinstance(order, str) and order.strip()
            else None,
        )


@dataclass
class ClaimedExtra:
    """One extra of a title, as its worker record names it: its own
    source file, encoded and packaged on its own, never inside its
    title's package. The encode path reads `id`, `type`, `title` and
    `path` as it reads an item's."""
    id: str
    parent_id: str
    kind: str
    title: str
    path: str
    state: str
    # The catalog answers 404 for a removed extra; a record that says it
    # was removed all the same is treated as gone.
    removed: bool = False
    # The record's `library` block (v2 layout), as an item's.
    library: LibraryRecord | None = None
    # As an item's.
    named: bool = False
    fault: tuple[str, str] | None = None
    opened: tuple[str, ...] = ()
    type: str = field(default="extra", init=False)

    @classmethod
    def from_json(
        cls, extra_id: str, body: dict[str, Any], record: mounts.Record | None = None
    ) -> ClaimedExtra:
        """The record of `extra_id`, the id the request named; `record` as an
        item's."""
        record = record or mounts.Record(body)
        body = record.body
        return cls(
            named=record.named,
            fault=_fault(record),
            opened=record.opened,
            id=extra_id,
            parent_id=str(body.get("parentId") or ""),
            kind=str(body.get("kind") or ""),
            title=str(body.get("title") or ""),
            path=str(body.get("path") or ""),
            state=str(body.get("state") or "").lower(),
            removed=bool(body.get("removedAt") or body.get("removed")),
            library=LibraryRecord.from_json(body.get("library")),
        )


def _fault(record: mounts.Record) -> tuple[str, str] | None:
    """Why a name of a record can't be used here, as plain data: the record goes
    into a run's own process (apart.py)."""
    return None if record.fault is None else (record.fault.answer, record.fault.volume)


class KatalogClient:
    def __init__(
        self,
        base_url: str,
        token_url: str,
        client_id: str,
        client_secret: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._token_url = token_url
        self._client_id = client_id
        self._client_secret = client_secret
        self._http = httpx.Client(timeout=timeout_seconds)
        self._token: str | None = None
        self._token_expires_at: float = 0.0

    def close(self) -> None:
        self._http.close()

    # ---------------------------------------------------------------- auth
    def _ensure_token(self) -> str:
        if self._token and time.time() < self._token_expires_at:
            return self._token
        resp = self._http.post(
            self._token_url,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        self._token = body["access_token"]
        ttl = int(body.get("expires_in", 60))
        self._token_expires_at = time.time() + ttl - TOKEN_REFRESH_LEAD_SECONDS
        log.debug("oidc.token_refreshed", expires_in=ttl)
        return self._token

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._ensure_token()}", **mounts.ASK}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self._base}{path}"
        for attempt in range(2):
            resp = self._http.request(method, url, headers=self._headers(), **kwargs)
            if resp.status_code == 401 and attempt == 0:
                # Token revoked or rotated; refresh and retry once.
                self._token = None
                self._token_expires_at = 0
                continue
            return resp
        return resp  # type: ignore[return-value]

    def _read(self, path: str) -> httpx.Response:
        """A GET the worker's next step depends on. Raises Unavailable when
        no token can be had, no answer comes, or it is a 5xx or one of
        AWAY_STATUSES; any other status is the caller's to read."""
        try:
            resp = self._request("GET", path)
        except httpx.HTTPStatusError as e:  # the token endpoint's answer
            raise Unavailable(f"http {e.response.status_code}") from e
        except Exception as e:  # nothing reached or answered, or no token
            raise Unavailable(type(e).__name__) from e
        if resp.status_code == 503 and (waits := _waits_for(resp)) is not None:
            raise Waits(waits)
        if resp.status_code >= 500 or resp.status_code in AWAY_STATUSES:
            raise Unavailable(f"http {resp.status_code}", limited=resp.status_code == 500)
        return resp

    # -------------------------------------------------------------- reads
    def get_item(self, item_id: str) -> ClaimedItem | None:
        """Fetch one item with its full detail + primary playback path.
        Driven by the itemId carried in the consumed Kafka event. Returns
        None when the item is unknown (404) or carries no primary path
        (the event loop then logs + commits + skips — no next event).

        The katalog endpoint returns the FULL detail shape
        ({id,type,title,year,durationMs,path,seasonNumber,episodeNumber,
        seriesTitle,seriesTmdbId,movieTmdbId}); ClaimedItem.from_json
        reads only the fields the encode path needs and tolerates the
        rest."""
        resp = self._read(f"/api/analyze/items/{item_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        body = resp.json()
        if not body.get("path"):
            # Item exists but has no primary asset (e.g. metadata-only
            # row). Nothing for the transcoder to encode.
            return None
        return ClaimedItem.from_json(
            body, mounts.read(body, resp.headers, RECORD_PLACES, RECORD_OPENED)
        )

    def get_steps(self, item_id: str) -> dict[str, str]:
        """Return the current status of every step on `item_id`. The
        event loop uses this as the pre-work idempotency guard: if the
        `transcode` step is already finished, skip the encode (but still
        emit the next event). A list that cannot be had is unknown, not
        empty: Unavailable, or the guard would encode finished work again
        and clear its inbox. A 4xx that _read passes on returns {}, so the
        guard falls through to doing the work."""
        try:
            resp = self._read(f"/api/analyze/items/{item_id}/steps")
            if 400 <= resp.status_code < 500:
                log.warning(
                    "steps.get_failed",
                    item_id=item_id,
                    status=resp.status_code,
                    body=resp.text[:200],
                )
                return {}
            body = resp.json()
            steps = body.get("steps") or {}
            return {str(k): str(v) for k, v in steps.items()}
        except (Unavailable, Waits):
            raise
        except Exception as e:  # an answer nothing can be read from
            raise Unavailable(type(e).__name__, limited=True) from e

    def get_extra(self, extra_id: str) -> ClaimedExtra | None:
        """Fetch one extra's worker record, driven by the extraId on a
        consumed `catalog.extra.queued` event. None when the catalog
        doesn't know the extra or has removed it (404): the extras loop
        then logs, commits and skips. Any other error raises, like
        get_item (Unavailable when the catalog cannot answer)."""
        resp = self._read(f"/api/analyze/extras/{extra_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        body = resp.json()
        return ClaimedExtra.from_json(
            extra_id, body, mounts.read(body, resp.headers, RECORD_PLACES, RECORD_OPENED)
        )

    # ------------------------------------------------------------- steps
    def upsert_step(
        self,
        item_id: str,
        status: str,
        *,
        error: str | None = None,
        details: str | None = None,
        reason_code: str | None = None,
    ) -> None:
        """Move the transcode step to `status`. The endpoint is idempotent
        via ON CONFLICT (item_id, step). `in_progress` is best-effort:
        logged and swallowed. Any other status records what became of the
        title, and raises Unrecorded while the catalog has not taken it.
        A status that ends the run names its `reason_code`, any other none
        (reasons.check)."""
        self._put_step(f"/api/analyze/items/{item_id}/steps/transcode", status, error, details,
                       reason_code, item_id=item_id)

    def upsert_extra_step(
        self,
        extra_id: str,
        status: str,
        *,
        error: str | None = None,
        details: str | None = None,
        reason_code: str | None = None,
    ) -> None:
        """Move an extra's transcode step to `status` (in_progress, done,
        not_applicable or failed), with the body an item's step takes; the
        catalog moves the extra's state with it. Raises as upsert_step."""
        self._put_step(f"/api/analyze/extras/{extra_id}/steps/transcode", status, error, details,
                       reason_code, extra_id=extra_id)

    def _put_step(
        self,
        path: str,
        status: str,
        error: str | None,
        details: str | None,
        reason_code: str | None,
        **ids: str,
    ) -> None:
        reasons.check(status, reason_code)
        body: dict[str, Any] = {"status": status}
        if reason_code is not None:
            body["reasonCode"] = reason_code
        if error is not None:
            body["error"] = mounts.as_names(error)[:500]
        if details is not None:
            body["details"] = mounts.as_names(details)
        self._record(
            lambda: self._request("PUT", path, json=body),
            lambda: self._put_step(path, status, error, details, reason_code, **ids),
            status,
            ("transcode.step.upsert_failed", "transcode.step.upsert_exception"),
            **ids,
        )

    def _record(
        self,
        send: Callable[[], httpx.Response],
        again: Callable[[], None],
        status: str,
        events: tuple[str, str],
        **ids: str,
    ) -> None:
        """Send a write of a title's `status`, logging what was not taken
        (`events`: for an answer, for none). Returns when the catalog has
        taken it or knows nothing to record it on, and for a heartbeat
        (`in_progress`) whatever happens. A failure otherwise raises
        Unrecorded until it is taken; so does a result, unless the catalog
        refuses it (a 4xx outside AWAY_STATUSES), which is only logged."""
        code = None
        try:
            resp = send()
        except Exception as e:
            log.warning(events[1], **ids, status=status, error=str(e)[:200])
            reason = (f"http {e.response.status_code}"  # the token endpoint's answer
                      if isinstance(e, httpx.HTTPStatusError) else type(e).__name__)
        else:
            code = resp.status_code
            if 200 <= code < 300:
                return
            log.warning(events[0], **ids, status=status, http=code, body=resp.text[:300])
            reason = f"http {code}"
        if status == "in_progress" or code in GONE_STATUSES:
            return
        failure = status == "failed"
        refused = code is not None and 400 <= code < 500 and code not in AWAY_STATUSES
        if refused and not failure:
            return
        raise Unrecorded(reason, again, failure=failure, limited=code == 500 and not failure)

    def put_rules(self, worker: str, payload: dict[str, Any]) -> httpx.Response:
        """Report the rules `worker` runs with (rules.py), and answer the
        catalog's response as it is: the reporter tells an older catalog's
        404 from a refusal. Raises on a transport error."""
        return self._request("PUT", f"/api/analyze/rules/{worker}", json=payload)

    def fail(self, item_id: str, reason: str, *, reason_code: str) -> None:
        """Report that `item_id` could not be worked on at all. The catalog
        records it as the `scan` step failed and skips the analyzer steps
        still waiting; the transcode step is left as it is. Raises
        Unrecorded until the catalog has taken it."""
        reasons.check("failed", reason_code)
        reason = mounts.as_names(reason)
        self._record(
            lambda: self._request("POST", f"/api/analyze/items/{item_id}/fail",
                                  json={"reason": reason, "reasonCode": reason_code}),
            lambda: self.fail(item_id, reason, reason_code=reason_code),
            "failed",
            ("transcode.fail.report_failed", "transcode.fail.exception"),
            item_id=item_id,
        )
