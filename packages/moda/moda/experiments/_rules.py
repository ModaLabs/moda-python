"""Downloads the experiment rules document and keeps it fresh.

`GET /v1/rules?environment=...&schemaVersion=1` on the ingest origin, with the
ingest API key: once at start, then a conditional request (`If-None-Match`)
on a daemon thread, as often as the answer's `Cache-Control: max-age` says
(`refresh_interval` seconds when it does not say). A good document replaces the
current one in a single assignment. Anything else (no network, a timeout, an
error status, a body that is not a rules document this SDK reads) leaves the
last good document in place. Nothing here raises into the caller, and nothing
blocks unless the caller asks to wait.
"""

from __future__ import annotations

import asyncio
import atexit
import http.client
import json
import logging
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from concurrent.futures import Future
from contextvars import copy_context
from typing import Any, Callable, Dict, Mapping, Optional, Union

from moda.experiments._contract import SCHEMA_VERSION

logger = logging.getLogger("moda.experiments")



def _user_agent() -> str:
    try:
        from importlib.metadata import version

        return f"moda-ai-python/{version('moda-ai')}"
    except Exception:
        return "moda-ai-python"


USER_AGENT = _user_agent()
DEFAULT_REFRESH_INTERVAL = 30.0
DEFAULT_ENVIRONMENT = "production"
#: The server's `max-age` and `Retry-After` are followed within these bounds, in seconds.
MIN_MAX_AGE = 10.0
MAX_MAX_AGE = 3600.0
#: After a rejected key (401) or a deployment with no rules endpoint (404),
#: ask again no sooner than this.
SLOW_RETRY = 300.0
DEFAULT_TIMEOUT = 5.0
#: Wall-clock limit for one rules GET, including connect, headers, and body.
RULES_REQUEST_DEADLINE = 5.0
#: A rules document is kilobytes. Anything this large is not one.
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
#: After repeated failures, never wait longer than this between attempts.
MAX_BACKOFF = 300.0

RulesSource = Union[Mapping[str, Any], str, bytes, "os.PathLike[str]"]


def usable_document(document: Any) -> bool:
    """Whether `document` is a rules document this SDK can read.

    The wire contract's forward-compatibility rule: a `schemaVersion` this SDK
    does not read means the document is not used at all.
    """
    return (
        isinstance(document, dict)
        and document.get("schemaVersion") == SCHEMA_VERSION
        and isinstance(document.get("experiments"), dict)
    )


def load_document(source: Optional[RulesSource]) -> Optional[Dict[str, Any]]:
    """A rules document from a dict, a JSON string, or the path of a JSON file.

    Returns None, and logs why, when the source cannot be used. Never raises.
    """
    if source is None:
        return None
    try:
        document: Any
        if isinstance(source, Mapping):
            document = dict(source)
        elif isinstance(source, (str, bytes)) and source.lstrip()[:1] in ("{", b"{"):
            document = json.loads(source)
        else:
            with open(os.fspath(source), "rb") as file:
                document = json.loads(file.read())
    except Exception as error:
        logger.warning("Moda experiments: could not read the rules passed in (%s); ignoring them", error)
        return None
    if not usable_document(document):
        logger.warning(
            "Moda experiments: the rules passed in are not a schemaVersion %s rules document; ignoring them",
            SCHEMA_VERSION,
        )
        return None
    return document  # type: ignore[no-any-return]


def rules_url_for(endpoint: Optional[str]) -> Optional[str]:
    """The rules endpoint that belongs to a traces endpoint, or None.

    `https://host/v1/traces` and `https://host` both give `https://host/v1/rules`.
    A gRPC endpoint has no HTTP rules route, so it gives None.
    """
    if not endpoint:
        return None
    base = endpoint.strip().rstrip("/")
    if urllib.parse.urlparse(base).scheme.lower() not in ("http", "https"):
        return None
    if base.endswith("/v1/traces"):
        base = base[: -len("/v1/traces")]
    return f"{base}/v1/rules"


class Loaded:
    """One rules document, with what has been worked out about it so far."""

    __slots__ = ("document", "etag", "prepared")

    def __init__(self, document: Optional[Dict[str, Any]], etag: Optional[str] = None) -> None:
        self.document = document
        self.etag = etag
        # Per-experiment checks, filled in as experiments are first decided.
        # Lives and dies with this document.
        self.prepared: Dict[str, Any] = {}


_clients: "weakref.WeakSet[RulesClient]" = weakref.WeakSet()


class _RulesRequest:
    def __init__(self) -> None:
        self.owner: Optional[int] = None
        self.followup: Optional[_RulesRequest] = None
        self.done = threading.Event()
        self.ok = False


class RulesClient:
    """Holds the current rules document for one API key.

    `document` is safe to read from any thread or task at any time. The
    background thread is a daemon, is restarted in a forked child the first
    time the child asks for the document, and is told to stop at interpreter
    exit.
    """

    def __init__(
        self,
        url: Optional[str],
        headers: Optional[Mapping[str, str]] = None,
        *,
        refresh_interval: Optional[float] = DEFAULT_REFRESH_INTERVAL,
        timeout: float = DEFAULT_TIMEOUT,
        initial: Optional[Dict[str, Any]] = None,
        environment: Optional[str] = None,
    ) -> None:
        if url and urllib.parse.urlsplit(url).scheme.lower() not in ("http", "https"):
            logger.warning("Moda experiments: the rules URL must be http or https; not downloading rules")
            url = None
        self.url = _with_query(url, environment or DEFAULT_ENVIRONMENT) if url else None
        self._max_age: Optional[float] = None
        self._retry_after: Optional[float] = None
        self._status: Optional[int] = None
        self._retry_deadline = 0.0
        self._headers = {str(name): str(value) for name, value in (headers or {}).items()}
        self._interval = float(refresh_interval) if refresh_interval else 0.0
        self._timeout = float(timeout)
        self._loaded = Loaded(initial, None)
        self._lock = threading.Lock()
        self._in_flight: Optional[_RulesRequest] = None
        self._stop = threading.Event()
        self._attempted = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._wanted = False
        self._closed = False
        self._failures = 0
        self._warned = False
        _clients.add(self)

    # ------------------------------------------------------------------ state

    @property
    def document(self) -> Optional[Dict[str, Any]]:
        """The last good rules document, or None when there has never been one."""
        if self._wanted and self._thread is None:
            self._spawn()
        return self._loaded.document

    @property
    def loaded(self) -> Loaded:
        """The document together with its prepared checks. One consistent pair."""
        if self._wanted and self._thread is None:
            self._spawn()
        return self._loaded

    def set_document(self, document: Optional[Dict[str, Any]]) -> None:
        """Replace the document by hand. The next good download replaces it again."""
        with self._lock:
            self._loaded = Loaded(document, None)

    # --------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Start downloading in the background. Returns at once. Safe to call again."""
        if self.url is None or self._closed:
            self._attempted.set()
            return
        self._wanted = True
        if self._thread is None:
            self._spawn()

    def stop(self) -> None:
        """Stop refreshing. The document stays readable."""
        self._closed = True
        self._wanted = False
        self._stop.set()
        self._attempted.set()

    def wait(self, timeout: Optional[float]) -> bool:
        """Block until the first download attempt has finished, or `timeout` seconds.

        Returns whether there is a usable document. Returns at once when there
        already is one (a snapshot counts), so a caller never waits for a
        refresh, only for the very first rules.
        """
        if self._loaded.document is not None:
            return True
        if not timeout or timeout <= 0:
            return False
        self.start()
        self._attempted.wait(timeout)
        return self._loaded.document is not None

    async def wait_async(self, timeout: Optional[float]) -> bool:
        """`wait` for asyncio code: does not block the event loop."""
        if self._loaded.document is not None:
            return True
        if not timeout or timeout <= 0:
            return False
        self.start()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not self._attempted.is_set() and loop.time() < deadline:
            await asyncio.sleep(min(0.01, max(0.0, deadline - loop.time())))
        return self._loaded.document is not None

    def refresh(self) -> bool:
        """Wait for a fresh rules download and return whether it worked.

        May wait for two requests of up to five seconds each: the in-flight download and a shared fresh download.
        During backoff, keep the current rules and return False without sending a request.
        """
        if self.url is None:
            return False
        return self._fetch(fresh=True) is True

    # ---------------------------------------------------------------- internals

    def _spawn(self) -> None:
        with self._lock:
            if self._thread is not None or not self._wanted or self._closed:
                return
            thread = threading.Thread(target=self._run, name="moda-rules", daemon=True)
            self._thread = thread
            try:
                thread.start()
            except Exception:  # the interpreter is shutting down, or out of threads
                self._thread = None
                self._wanted = False
                self._attempted.set()

    def _run(self) -> None:
        stop = self._stop
        try:
            with _suppress_instrumentation():
                while not stop.is_set():
                    ok = self._fetch()
                    if ok and self._interval <= 0:
                        return  # fetch once: a script or a serverless function
                    if stop.wait(self._delay(ok)):
                        return
        except BaseException:
            # A daemon thread caught by interpreter shutdown. Say nothing.
            return

    def _delay(self, ok: Optional[bool]) -> float:
        """Seconds until the next request (the wire contract's rule 5).

        After a good answer: its `max-age`, or the configured interval when it
        does not say. After a failure: at least that same interval, doubling
        with each failure in a row up to five minutes, at least `Retry-After`
        when the answer carried one, and at least five minutes after a 401 or
        a 404. Never earlier; up to a tenth later, so a fleet started together
        does not ask together. A skipped poll waits only for the deadline.
        """
        with self._lock:
            remaining = self._retry_deadline - time.monotonic()
            if ok is None:
                return max(0.0, remaining)
            return max(self._backoff(ok) * random.uniform(1.0, 1.1), remaining)

    def _backoff(self, ok: bool) -> float:
        interval = self._max_age if self._max_age is not None else (self._interval or DEFAULT_REFRESH_INTERVAL)
        if not ok:
            ceiling = max(interval, MAX_BACKOFF)
            interval = min(ceiling, interval * 2.0 ** min(max(self._failures - 1, 0), 16))
            if self._retry_after is not None:
                interval = max(interval, self._retry_after)
            if self._status in (401, 404):
                interval = max(interval, SLOW_RETRY)
        return interval

    def _fetch(self, *, fresh: bool = False) -> Optional[bool]:
        owner = threading.get_ident()
        previous = None
        with self._lock:
            if time.monotonic() < self._retry_deadline:
                return None
            request = self._in_flight
            if request is None:
                self._in_flight = request = _RulesRequest()
            if request.owner == owner:
                # A synchronous logging handler may refresh recursively.
                return False
            if fresh and request.owner is not None:
                previous = request
                if previous.followup is None:
                    previous.followup = _RulesRequest()
                request = previous.followup
            elif request.owner is None:
                request.owner = owner

        if previous is not None:
            previous.done.wait()
            with self._lock:
                if self._in_flight is request and request.owner is None:
                    request.owner = owner

        if request.owner != owner:
            request.done.wait()
            return request.ok

        try:
            request.ok = self._download()
            return request.ok
        finally:
            with self._lock:
                if self._in_flight is request:
                    followup = request.followup
                    if followup is not None and time.monotonic() < self._retry_deadline:
                        followup.done.set()
                        followup = None
                    self._in_flight = followup
                    self._attempted.set()
                request.done.set()

    def _download(self) -> bool:
        status = None
        retry_after = None
        try:
            headers = dict(self._headers)
            headers.setdefault("Accept", "application/json")
            # Python's own "Python-urllib/3.x" is refused by Cloudflare, in front
            # of Moda's ingest, before the request reaches the rules endpoint.
            headers.setdefault("User-Agent", USER_AGENT)
            request = urllib.request.Request(self.url or "", headers=headers, method="GET")

            def prepare() -> Loaded:
                with self._lock:
                    loaded = self._loaded
                    if loaded.etag:
                        request.add_header("If-None-Match", loaded.etag)
                    return loaded

            loaded, status, etag, max_age, retry_after, body = _read_response(request, self._timeout, prepare)
            if status == 304:
                return self._accept(loaded, max_age)
            if status != 200:
                raise ValueError(f"status {status}")
            if len(body) > MAX_DOCUMENT_BYTES:
                raise ValueError("the response is too large to be a rules document")
            document = json.loads(body)
            if not usable_document(document):
                raise ValueError(f"the response is not a schemaVersion {SCHEMA_VERSION} rules document")
            return self._accept(loaded, max_age, document, etag)
        except Exception as error:
            arrived = time.monotonic()
            with self._lock:
                self._failures += 1
                self._status, self._retry_after = status, retry_after
                self._retry_deadline = max(self._retry_deadline, arrived + self._backoff(False))
                if self._stop.is_set():
                    return False
                kept = (
                    "keeping the last good rules" if self._loaded.document is not None else "using the defaults in code"
                )
                level = logging.DEBUG if self._warned else logging.WARNING
                self._warned = True
            logger.log(level, "Moda experiments: could not download rules (%s); %s", _describe(error), kept)
            return False

    def _accept(
        self, loaded: Loaded, max_age: Optional[float],
        document: Optional[Dict[str, Any]] = None, etag: Optional[str] = None,
    ) -> bool:
        # An answer belongs to one installed entry, never a version or tag.
        with self._lock:
            if self._loaded is not loaded:
                return True
            if document is not None:
                self._loaded = Loaded(document, etag)
            self._max_age = max_age
            recovered = self._warned
            self._failures = 0
            self._warned = False
        if recovered:
            logger.info("Moda experiments: rules download recovered")
        return True

    def _after_fork_in_child(self) -> None:
        # Threads do not survive a fork, and a lock may have been held by one.
        # The document does survive. The thread restarts on the next read.
        self._lock = threading.Lock()
        self._in_flight = None
        self._stop = threading.Event()
        attempted = threading.Event()
        if self._loaded.document is not None or self.url is None or self._closed:
            attempted.set()
        self._attempted = attempted
        self._thread = None
        if self._closed:
            self._stop.set()


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the API key to another address. Treat it as a failure."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class _DownloadSocket:
    """Shut down the active socket even if urllib is blocked reading it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._socket: Optional[socket.socket] = None
        self._closed = False

    def connect(self, address: tuple[str, int], timeout: float, source_address: Any) -> socket.socket:
        # urllib calls this in the download thread. DNS can finish after the
        # deadline, but the closed guard prevents any subsequent connection.
        error: OSError = OSError("no addresses for the rules endpoint")
        for family, kind, protocol, _, target in socket.getaddrinfo(*address, type=socket.SOCK_STREAM):
            sock = socket.socket(family, kind, protocol)
            try:
                with self._lock:
                    if self._closed:
                        raise TimeoutError("rules request deadline exceeded")
                    if self._socket is not None:
                        self._socket.close()
                    # TLS may take ownership of the original socket descriptor.
                    self._socket = sock.dup()
                sock.settimeout(timeout)
                if source_address:
                    sock.bind(source_address)
                sock.connect(target)
                with self._lock:
                    if self._closed:
                        raise TimeoutError("rules request deadline exceeded")
                return sock
            except OSError as exc:
                sock.close()
                error = exc
        raise error

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                finally:
                    self._socket.close()
                    self._socket = None


def _opener(transport: _DownloadSocket) -> urllib.request.OpenerDirector:
    # Preserve urllib's HTTP proxy and TLS behavior, and forbid redirects.
    def connection(kind: type[http.client.HTTPConnection], host: str, **kwargs: Any) -> http.client.HTTPConnection:
        conn = kind(host, **kwargs)
        setattr(conn, "_create_connection", transport.connect)
        return conn

    class HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, request: urllib.request.Request) -> Any:
            return self.do_open(lambda host, **kw: connection(http.client.HTTPConnection, host, **kw), request)

    class HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, request: urllib.request.Request) -> Any:
            return self.do_open(
                lambda host, **kw: connection(http.client.HTTPSConnection, host, **kw),
                request,
            )

    return urllib.request.build_opener(_NoRedirects(), HTTPHandler(), HTTPSHandler())


def _read_response(
    request: urllib.request.Request, timeout: float, prepare: Callable[[], Loaded],
) -> tuple[Loaded, int, Optional[str], Optional[float], Optional[float], bytes]:
    transport = _DownloadSocket()
    result: Future[tuple[Loaded, int, Optional[str], Optional[float], Optional[float], bytes]] = Future()

    def read() -> None:
        try:
            opener = _opener(transport)
            loaded = prepare()
            try:
                with opener.open(request, timeout=timeout) as response:
                    status = response.status
                    headers = response.headers or {}
                    body = response.read(MAX_DOCUMENT_BYTES + 1) if status == 200 else b""
            except urllib.error.HTTPError as error:
                with error:
                    status, headers, body = error.code, error.headers or {}, b""
            result.set_result((
                loaded, status, headers.get("ETag"), _max_age(headers.get("Cache-Control")),
                _seconds(headers.get("Retry-After")), body,
            ))
        except BaseException as error:
            result.set_exception(error)

    try:
        threading.Thread(target=copy_context().run, args=(read,), name="moda-rules-download", daemon=True).start()
        try:
            return result.result(timeout=RULES_REQUEST_DEADLINE)
        except TimeoutError as error:
            raise TimeoutError("rules request deadline exceeded") from error
    finally:
        transport.close()


def _describe(error: BaseException) -> str:
    if isinstance(error, urllib.error.HTTPError):
        return f"status {error.code}"
    if isinstance(error, urllib.error.URLError):
        return str(error.reason)
    return str(error) or type(error).__name__


def _with_query(url: str, environment: str) -> str:
    """Tell the endpoint which environment's rules to send and which schema this SDK reads."""
    parts = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    given = {name for name, _ in query}
    if "environment" not in given:
        query.append(("environment", environment))
    if "schemaVersion" not in given:
        query.append(("schemaVersion", str(SCHEMA_VERSION)))
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _seconds(value: Optional[str]) -> Optional[float]:
    """A number of seconds from a header, within bounds, or None when it is not one."""
    try:
        seconds = float((value or "").strip().strip('"'))
    except ValueError:
        return None
    if seconds != seconds or seconds < 0:
        return None
    return min(MAX_MAX_AGE, seconds)


def _max_age(cache_control: Optional[str]) -> Optional[float]:
    """The poll interval from a `Cache-Control: max-age=N` header, or None.

    Never less than ten seconds, whatever the header says.
    """
    for directive in (cache_control or "").split(","):
        name, _, value = directive.strip().partition("=")
        if name.strip().lower() == "max-age":
            seconds = _seconds(value)
            return None if seconds is None else max(MIN_MAX_AGE, seconds)
    return None


class _suppress_instrumentation:
    """Keep the rules request out of the customer's traces.

    If the customer has instrumented `urllib`, every refresh would otherwise
    become a span in their conversation data.
    """

    def __enter__(self) -> None:
        self._token = None
        try:
            from opentelemetry import context
            from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY

            current = context.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True)
            current = context.set_value("suppress_http_instrumentation", True, current)
            self._token = context.attach(current)
        except Exception:
            self._token = None

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            try:
                from opentelemetry import context

                context.detach(self._token)
            except Exception:
                pass


def _stop_all() -> None:
    for client in list(_clients):
        try:
            client.stop()
        except Exception:
            pass


def _after_fork_in_child() -> None:
    for client in list(_clients):
        try:
            client._after_fork_in_child()
        except Exception:
            pass


atexit.register(_stop_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
