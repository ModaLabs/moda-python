"""Sending to Moda's ingest from background threads.

Three parts, each usable on its own:

- `Background` runs jobs on a few daemon threads and can be flushed;
- `Ingest` makes requests to one endpoint with one set of credentials;
- `Ingest.upload` stores a file once per SHA-256 (`PUT /v1/files/<sha256>`) and
  keeps what failed so it can be sent again.

Nothing here raises into the caller. Failures go to the `report` function that
came with the work.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from typing import Callable, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import httpx

from moda.experiments._rules import USER_AGENT, _suppress_instrumentation
from moda.turn_snapshot._inputs import one_line

Report = Callable[[Exception], None]

THREAD_NAME = "moda-turn-snapshot"
WORKERS = 4
#: An idle worker thread ends after this long; the next job starts another.
IDLE_SECONDS = 10.0
#: Content waiting to be sent, and separately content that waiting jobs share, and content kept for a retry, at most.
MAX_WAITING_BYTES = 64 * 1024 * 1024
MAX_WAITING_JOBS = 10_000
#: How long a script that never calls flush may be held at exit.
EXIT_SECONDS = 5.0
FLUSH_SECONDS = 30.0

RETRY_DELAY_SECONDS = 0.5
MAX_RESPONSE_BYTES = 64 * 1024
#: Answers to requests that can never succeed; any other failed upload is kept for a retry.
PERMANENT_STATUSES = frozenset({410, 413, 422})
MAX_REMEMBERED_FILES = 10_000
#: A file is sent again after this long, in case Moda no longer has it.
REFRESH_SECONDS = 15 * 86_400.0
KEEP_FAILED_SECONDS = 86_400.0
#: A file that just failed is not tried again by the next turn, only after this long or by a flush.
RETRY_INTERVAL_SECONDS = 30.0
MAX_RETRIES_PER_PASS = 20


# ------------------------------------------------------------------ background


class Shared:
    """Content that many jobs can refer to. It is counted once while any of them waits."""

    size = 0


class _Job(NamedTuple):
    run: Callable[[], None]
    size: int
    ticket: int
    shared: Sequence[Shared]


class Background:
    """A few daemon threads, started when there is work.

    Each job has a ticket. Work a job starts carries the same ticket, so
    `flush` waits for everything handed over before it was called, and not for
    what other threads keep adding.

    What a flush waits for goes first. Then urgent jobs go before the others, but
    cannot hold them up: those get every other turn.
    """

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._changed = threading.Condition()
        self._urgent: Deque[_Job] = deque()
        self._ordinary: Deque[_Job] = deque()
        self._threads = 0
        self._idle = 0
        self._bytes = 0
        self._shared: Dict[Shared, int] = {}  # -> jobs that refer to it
        self._last_ticket = 0
        self._flushes: List[int] = []  # of each flush now waiting, the last ticket it waits for
        self._took_urgent = False
        self._open: Dict[int, int] = {}  # ticket -> jobs not finished
        self._current = threading.local()

    def submit(
        self, run: Callable[[], None], size: int, *, urgent: bool = False, shared: Sequence[Shared] = ()
    ) -> bool:
        """Queue a job. False when too much is waiting or no thread can be started."""
        with self._changed:
            waiting = len(self._urgent) + len(self._ordinary)
            if waiting >= MAX_WAITING_JOBS or self._bytes + size > MAX_WAITING_BYTES:
                return False
            # The first job always gets its shared content, or a large tool list would block every
            # snapshot. The limit is on how much more is kept, such as replaced versions of a list.
            added = sum(item.size for item in shared if item not in self._shared)
            if added and self._shared and added + sum(item.size for item in self._shared) > MAX_WAITING_BYTES:
                return False
            if self._idle <= waiting and self._threads < WORKERS:
                try:
                    threading.Thread(target=self._work, name=THREAD_NAME, daemon=True).start()
                    self._threads += 1
                except RuntimeError:  # out of threads, or the interpreter is exiting
                    if not self._threads:
                        return False
            ticket = getattr(self._current, "ticket", None)
            if ticket is None:
                self._last_ticket += 1
                ticket = self._last_ticket
            self._open[ticket] = self._open.get(ticket, 0) + 1
            self._bytes += size
            for item in shared:
                self._shared[item] = self._shared.get(item, 0) + 1
            (self._urgent if urgent else self._ordinary).append(_Job(run, size, ticket, shared))
            self._changed.notify_all()
            return True

    def flush(self, timeout: float) -> bool:
        """Wait for the work submitted so far. False when some is left after `timeout` seconds."""
        if getattr(self._current, "ticket", None) is not None:
            return False  # called from an error callback on a worker: it would wait for itself
        with self._changed:
            last = self._last_ticket
            self._flushes.append(last)
            try:
                return self._changed.wait_for(lambda: all(ticket > last for ticket in self._open), max(0.0, timeout))
            finally:
                self._flushes.remove(last)

    def _work(self) -> None:
        with _suppress_instrumentation():
            while True:
                with self._changed:
                    self._idle += 1
                    ready = self._changed.wait_for(lambda: self._urgent or self._ordinary, IDLE_SECONDS)
                    self._idle -= 1
                    if not ready:
                        self._threads -= 1
                        return
                    job = self._next()
                self._current.ticket = job.ticket
                try:
                    job.run()
                except Exception:
                    pass  # jobs report their own failures
                finally:
                    self._current.ticket = None
                    self._finish(job)
                    del job

    def _next(self) -> _Job:
        for last in sorted(set(self._flushes)):  # the earliest flush first
            for queue in (self._urgent, self._ordinary):
                for index, job in enumerate(queue):  # not in ticket order: an older job may have added it
                    if job.ticket <= last:
                        del queue[index]
                        return job
        urgent = bool(self._urgent) and not (self._ordinary and self._took_urgent)
        self._took_urgent = urgent
        return (self._urgent if urgent else self._ordinary).popleft()

    def _finish(self, job: _Job) -> None:
        with self._changed:
            self._bytes -= job.size
            for item in job.shared:
                self._shared[item] -= 1
                if not self._shared[item]:
                    del self._shared[item]
            self._open[job.ticket] -= 1
            if not self._open[job.ticket]:
                del self._open[job.ticket]
            self._changed.notify_all()


background = Background()


# --------------------------------------------------------------------- ingest


class Disabled(Exception):
    """Moda was turned off before the request left. What it carried is dropped."""


def disabled() -> bool:
    """Whether tracing is turned off, by `moda.init(enabled=False)` or TRACELOOP_TRACING_ENABLED."""
    from traceloop.sdk.config import is_tracing_enabled
    from traceloop.sdk.tracing.tracing import TracerWrapper

    return bool(getattr(TracerWrapper, "_TracerWrapper__disabled", False)) or not is_tracing_enabled()


def ingest_base(endpoint: str) -> str:
    """The ingest base URL for any http(s) endpoint `moda.init` takes, with or without `/v1/traces`."""
    parts = urlsplit(endpoint.strip())
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("Moda turn snapshots need an http or https endpoint; a gRPC endpoint cannot receive them")
    path = parts.path.rstrip("/")
    if path.endswith("/v1/traces"):
        path = path[: -len("/v1/traces")]
    return f"{parts.scheme.lower()}://{parts.netloc.rpartition('@')[2]}{path}"


class _File(NamedTuple):
    data: Optional[bytes]  # None when Moda refused the file for good
    content_type: str
    report: Report
    timeout: float
    created: float
    tried: float


class Ingest:
    """One ingest endpoint with one set of credentials, and the files sent to it."""

    def __init__(self, base: str, credentials: Mapping[str, str]) -> None:
        self._base = base
        self._credentials = credentials
        self._sent: "OrderedDict[str, float]" = OrderedDict()
        self._reset()

    def _reset(self) -> None:
        self._lock = threading.Lock()
        self._client: Optional[httpx.Client] = None
        self._sending: set[str] = set()
        self._failed: "OrderedDict[str, _File]" = OrderedDict()
        self._failed_bytes = 0

    # ---- requests, on a worker thread

    def request(
        self, method: str, path: str, body: bytes, headers: Mapping[str, str], timeout: float
    ) -> Tuple[int, str]:
        """The status and Moda's reason. Tries once more after a 5xx or a network error, then raises.

        Everything Moda is sent passes here, so this is where `Disabled` is raised.
        """
        with self._lock:
            if self._client is None:
                # Redirects are not followed: one would carry the credentials to another address.
                self._client = httpx.Client(follow_redirects=False)
            client = self._client
        sent = httpx.Headers(dict(self._credentials))
        sent.update({**headers, "User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
        for last_try in (False, True):
            if disabled():
                raise Disabled
            try:
                with client.stream(method, self._base + path, content=body, headers=sent, timeout=timeout) as response:
                    answer = _read_answer(response, time.monotonic() + timeout)
                    if last_try or response.status_code < 500:
                        return response.status_code, _reason(answer)
            except httpx.TransportError:
                if last_try:
                    raise
            time.sleep(RETRY_DELAY_SECONDS)
        raise AssertionError("unreachable")

    # ---- files

    def upload(self, sha256: str, data: bytes, content_type: str, report: Report, timeout: float) -> bool:
        """Send a file unless Moda has it already. True when it is stored, on its way, or kept for a retry."""
        now = time.monotonic()
        with self._lock:
            if sha256 in self._sending or now - self._sent.get(sha256, float("-inf")) < REFRESH_SECONDS:
                return True
            failed = self._failed.get(sha256)
            if failed is not None and now - failed.tried < RETRY_INTERVAL_SECONDS:
                return failed.data is not None
            created = failed.created if failed is not None and failed.data is not None else now
            self._claim(sha256)
        return self._start(sha256, _File(data, content_type, report, timeout, created, now))

    def retry(self, *, wait: bool = True, only: Optional[Sequence[str]] = None) -> None:
        """Send again what failed before, oldest first, a bounded number at a time.

        With `wait`, only files that have not been tried for a while. With `only`, those files.
        """
        now = time.monotonic()
        due: List[Tuple[str, _File]] = []
        with self._lock:
            for sha256 in list(self._failed) if only is None else only:
                failed = self._failed.get(sha256)
                if failed is None:
                    continue
                if now - failed.created > KEEP_FAILED_SECONDS:
                    self._drop(sha256)
                elif failed.data is not None and len(due) < MAX_RETRIES_PER_PASS:
                    if not wait or now - failed.tried >= RETRY_INTERVAL_SECONDS:
                        self._claim(sha256)
                        due.append((sha256, failed))
        for sha256, failed in due:
            self._start(sha256, failed)

    def failed_files(self) -> List[str]:
        """The files kept for a retry, oldest first."""
        with self._lock:
            return [sha256 for sha256, failed in self._failed.items() if failed.data is not None]

    def _claim(self, sha256: str) -> None:
        """Make a file this caller's to `_start`. Called under the lock that found it needs sending."""
        self._sending.add(sha256)
        self._drop(sha256)

    def _start(self, sha256: str, file: _File) -> bool:
        data = file.data or b""
        if background.submit(lambda: self._send(sha256, file), len(data)):
            return True
        file.report(RuntimeError("Moda has too many files waiting to upload; keeping this one for a retry"))
        return self._keep(sha256, file)

    def _send(self, sha256: str, file: _File) -> None:
        data = file.data or b""
        headers = {"Content-Type": file.content_type, "x-moda-content-size": str(len(data))}
        refused = False
        try:
            status, reason = self.request("PUT", f"/v1/files/{sha256}", data, headers, file.timeout)
            if 200 <= status < 300:
                with self._lock:
                    self._sending.discard(sha256)
                    self._sent.pop(sha256, None)
                    self._sent[sha256] = time.monotonic()
                    while len(self._sent) > MAX_REMEMBERED_FILES:
                        self._sent.popitem(last=False)
                return
            refused = status in PERMANENT_STATUSES
            error = RuntimeError(f"Moda file upload failed (HTTP {status}){reason and ': ' + reason}")
        except Disabled:
            with self._lock:
                self._sending.discard(sha256)
            return
        except Exception as cause:
            error = RuntimeError(f"Moda file upload failed: {_describe(cause)}")
            error.__cause__ = cause
        self._keep(sha256, file._replace(data=None if refused else data))
        file.report(error)

    def _keep(self, sha256: str, file: _File) -> bool:
        dropped = 0
        with self._lock:
            self._sending.discard(sha256)
            self._drop(sha256)
            self._failed[sha256] = file._replace(tried=time.monotonic())
            self._failed_bytes += len(file.data or b"")
            while self._failed_bytes > MAX_WAITING_BYTES or len(self._failed) > MAX_REMEMBERED_FILES:
                oldest = next(iter(self._failed))
                dropped += self._failed[oldest].data is not None
                self._drop(oldest)
            kept = sha256 in self._failed and file.data is not None
        if dropped:
            file.report(RuntimeError(f"Moda dropped {dropped} file(s) that failed to upload: too many are waiting"))
        return kept

    def _drop(self, sha256: str) -> None:
        failed = self._failed.pop(sha256, None)
        if failed is not None:
            self._failed_bytes -= len(failed.data or b"")


def _read_answer(response: httpx.Response, deadline: float) -> bytes:
    """The body, up to a limit in size and time. Reading it lets the connection be used again."""
    answer = b""
    for chunk in response.iter_raw():
        answer += chunk
        if len(answer) > MAX_RESPONSE_BYTES:
            break
        if time.monotonic() > deadline:
            raise httpx.ReadTimeout("the response took too long")
    return answer


def _reason(answer: bytes) -> str:
    try:
        return one_line(json.loads(answer).get("reason") or "")
    except Exception:
        return ""


def _describe(error: Exception) -> str:
    # Only a transport error's own message is known not to repeat a header.
    known = isinstance(error, httpx.TransportError) and not isinstance(error, httpx.ProtocolError)
    return f"{type(error).__name__}: {error}" if known and str(error) else type(error).__name__


# --------------------------------------------------------------- whole process

_ingests: Dict[Tuple[str, frozenset[Tuple[str, str]]], Ingest] = {}
_ingests_lock = threading.Lock()


def ingest_for(base: str, credentials: Mapping[str, str]) -> Ingest:
    """One `Ingest` per endpoint and credentials, so every snapshot recorder shares its uploads."""
    with _ingests_lock:
        return _ingests.setdefault((base, frozenset(credentials.items())), Ingest(base, credentials))


def flush(timeout: float = FLUSH_SECONDS) -> bool:
    """Wait for everything in progress, then try failed files once more.

    True means nothing is left to send or to retry, not that Moda accepted it
    all: what it refused, and a snapshot that failed twice, went to `report`.
    """
    deadline = time.monotonic() + timeout
    if not background.flush(timeout):
        return False
    with _ingests_lock:
        ingests = list(_ingests.values())
    failed = {ingest: ingest.failed_files() for ingest in ingests}
    # A few of each at a time, so that little is started that the deadline leaves unfinished.
    for start in range(0, max(map(len, failed.values()), default=0), MAX_RETRIES_PER_PASS):
        for ingest, files in failed.items():
            ingest.retry(wait=False, only=files[start : start + MAX_RETRIES_PER_PASS])
        if not background.flush(deadline - time.monotonic()):
            return False
    return not any(ingest.failed_files() for ingest in failed)


def _after_fork_in_child() -> None:
    # The parent still has its threads and sends what it queued. A lock may have
    # been held by a thread that does not exist here.
    global _ingests_lock
    _ingests_lock = threading.Lock()
    background._reset()
    for ingest in _ingests.values():
        ingest._reset()


def _not_ours(record: logging.LogRecord) -> bool:
    return record.threadName != THREAD_NAME


# httpx logs every request at INFO, which would add a line per turn to the app's log.
logging.getLogger("httpx").addFilter(_not_ours)
atexit.register(background.flush, EXIT_SECONDS)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
