"""Reported state writes: tell Moda when your agent changes its own stored state.

Report each write to a memory, file, calendar entry or setting where your code
makes it, and a replay rebuilds that state as it was at any turn.

    import moda

    moda.init("YOUR_MODA_API_KEY")
    moda.configure_state_writes(stores=["memories", "files"])

    moda.record_state_write(store="memories", op="upsert", key="m1", value={"text": "likes tea"}, user_id="u1")
    moda.flush()

`record_state_write` returns at once and never raises. Inside a span that Moda
exports, the write is a `moda.state_write` event on that span. Otherwise it is
queued and a daemon thread sends it, in batches, to `/v1/state-writes`.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import copy
import dataclasses
import functools
import http.client
import json
import logging
import math
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
from collections import deque
from datetime import date, datetime, timedelta, timezone
from datetime import time as clock_time
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Pattern,
    TypedDict,
    Union,
)

from opentelemetry import trace
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.trace import Span

from moda.experiments._rules import USER_AGENT, _suppress_instrumentation
from traceloop.sdk import DEFAULT_ENDPOINT
from traceloop.sdk.config import is_tracing_enabled
from traceloop.sdk.tracing.state_events import MAX_SPAN_STATE_BYTES, Route, SpanStateEvents, authorization_of

if TYPE_CHECKING:
    from typing_extensions import Unpack

__all__ = [
    "DEFAULT_SECRET_KEYS",
    "MAX_STATE_WRITE_VALUE_BYTES",
    "STATE_WRITES_SCHEMA",
    "STATE_WRITE_ATTRIBUTE",
    "STATE_WRITE_EVENT",
    "StateWrite",
    "StateWriteError",
    "StateWriter",
    "StateWriterOptions",
    "configure_state_writes",
    "disable_state_writes",
    "flush_state_writes",
    "flush_state_writes_async",
    "record_state_write",
    "redact_secrets",
]

logger = logging.getLogger("moda.state")

STATE_WRITES_SCHEMA = "moda_state_writes.v1"
STATE_WRITE_EVENT = "moda.state_write"
STATE_WRITE_ATTRIBUTE = "moda.state_write.json"
#: Largest `value`, `fields` and `before` of one write, together, as JSON.
MAX_STATE_WRITE_VALUE_BYTES = 64 * 1024
#: Credential-looking field names. ASCII case folding, as in the Node SDK.
DEFAULT_SECRET_KEYS: Pattern[str] = re.compile(
    r"token|secret|passw(or)?d|api[_-]?key|authorization|cookie|refresh|access[_-]?key|private[_-]?key"
    r"|client[_-]?secret|code[_-]?verifier|session[_-]?key|credential",
    re.IGNORECASE | re.ASCII,
)

_OPS = ("create", "update", "upsert", "delete")
_MAX_DEPTH = 32
_MAX_BATCH = 500
_MAX_BODY_BYTES = 480 * 1024
_MAX_QUEUED_WRITES = 5000
_MAX_QUEUED_BYTES = 64 * 1024 * 1024
_MAX_SEQUENCE = 2**31
_MAX_SAFE_INTEGER = 2**53 - 1
_ATTEMPTS = 3
_FLUSH_TIMEOUT = 30.0
_EXIT_TIMEOUT = 10.0
#: The sending thread ends after this long without a write; the next write starts another.
_IDLE_SECONDS = 5.0
_BODY_START = f'{{"schema":"{STATE_WRITES_SCHEMA}","writes":['.encode()
_BODY_END = b"]}"


class StateWrite(TypedDict, total=False):
    """One write. `store`, `op` and `key` are required."""

    #: The collection the row lives in, such as `memories` or `files`.
    store: str
    op: Literal["create", "update", "upsert", "delete"]
    #: The row's ID in the store: a memory ID, a file path.
    key: str
    #: The whole row after the write (`create`, `upsert`).
    value: Any
    #: Only the changed fields (`update`).
    fields: Mapping[str, Any]
    #: The row before an `update`, when known.
    before: Any
    #: The end user the row belongs to. Leave it out for state all users share.
    user_id: Optional[str]
    conversation_id: Optional[str]
    #: The turn's trace, when its span is not the current one here. An OpenTelemetry integer ID works too.
    trace_id: Union[str, int, None]
    #: When the write landed: a datetime, an ISO 8601 string, or a Unix time. Defaults to now.
    at: Union[datetime, str, float, None]
    #: Identifies the write. To report a write again, use the same `write_id` and `at`.
    write_id: Optional[str]


_FIELDS = frozenset(StateWrite.__annotations__)

RedactHook = Callable[[StateWrite], Union[StateWrite, None, Literal[False]]]


class StateWriterOptions(TypedDict, total=False):
    """What `StateWriter` and `configure_state_writes` take. See `StateWriter`."""

    api_key: Optional[str]
    endpoint: Optional[str]
    stores: Optional[Iterable[str]]
    redact: Optional[RedactHook]
    drop_keys: Union[Pattern[str], str, None, Literal[False]]
    max_value_bytes: int
    max_batch: int
    flush_delay: float
    span_events: Union[bool, Callable[[Span], bool], None]
    timeout: float
    on_error: Optional[Callable[[StateWriteError], None]]


class StateWriteError(Exception):
    """Why state writes were not stored. `dropped` is how many. The cause, if any, is in `__cause__`."""

    def __init__(self, message: str, dropped: int = 1) -> None:
        super().__init__(message)
        self.dropped = dropped


class _Retryable(Exception):
    """A request that failed in a way that can pass: no answer, a 429 or a 5xx."""


class _TooLarge(Exception):
    pass


# ------------------------------------------------------------------ the wire form


def _dumps(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    # A lone surrogate has no UTF-8 form. JSON can still carry it, escaped.
    return re.sub("[\ud800-\udfff]", lambda match: f"\\u{ord(match.group()):04x}", text)


def _clean(value: Any, pattern: Optional[Pattern[str]], budget: Optional[List[int]] = None, depth: int = 0) -> Any:
    """A detached JSON copy of `value`, without the fields whose names match `pattern`, at any depth.

    One pass: whatever an object turns into is filtered like everything else.
    `budget` is the bytes left: it stops a huge or self-referencing value early.
    """
    if budget is not None:
        budget[0] -= 1 + (len(value) if isinstance(value, str) else 0)
        if budget[0] < 0:
            raise _TooLarge
    if isinstance(value, Enum):
        value = value.value
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        # Moda reads JSON numbers as doubles, which would change a larger integer.
        return value if abs(value) <= _MAX_SAFE_INTEGER else str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        # As JavaScript writes it, so that Moda counts the same bytes: 1e20 has 21 digits there.
        return int(value) if value.is_integer() and abs(value) < 1e21 else value
    if isinstance(value, (datetime, date, clock_time)):
        return value.isoformat()
    if isinstance(value, (Decimal, uuid.UUID, PurePath)):
        return str(value)
    if depth > _MAX_DEPTH:
        raise StateWriteError(f"Moda state write is nested deeper than {_MAX_DEPTH} levels; dropped")
    if not isinstance(value, type):
        if dataclasses.is_dataclass(value):
            value = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
        elif isinstance(value, tuple) and hasattr(value, "_fields"):
            value = dict(zip(value._fields, value))  # a NamedTuple: a list would lose the names the filter checks
        elif callable(getattr(value, "model_dump", None)):  # pydantic
            value = value.model_dump(mode="json")
        elif hasattr(value, "__fields__") and callable(getattr(value, "dict", None)):  # pydantic 1
            value = value.dict()
        elif callable(getattr(value, "tolist", None)):  # numpy
            value = value.tolist()
            if not isinstance(value, list):
                return _clean(value, pattern, budget, depth + 1)
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for raw_key, child in list(value.items()):
            key = _clean(raw_key, None)
            if not isinstance(key, str):
                if isinstance(key, (dict, list)):
                    raise StateWriteError("Moda state write has a field name that is not text; dropped")
                key = _dumps(key)
            if pattern is None or not pattern.search(key):
                out[key] = _clean(child, pattern, budget, depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [_clean(item, pattern, budget, depth + 1) for item in list(value)]
    raise StateWriteError(f"Moda state write holds a {type(value).__name__}, which is not JSON; dropped")


def redact_secrets(value: Any, pattern: Pattern[str] = DEFAULT_SECRET_KEYS) -> Any:
    """A JSON copy of `value` without the fields whose names match `pattern`, at any depth.

    Raises `StateWriteError` for a value nested deeper than 32 levels, or one that is not JSON.
    """
    return _clean(value, pattern)


_ISO_8601 = re.compile(
    r"(\d{4})-(\d\d)-(\d\d)(?:T(\d\d):(\d\d)(?::(\d\d)(?:\.(\d{1,9}))?)?(Z|[+-]\d\d:?\d\d)?)?", re.IGNORECASE | re.ASCII
)


def _parse_time(text: str) -> datetime:
    match = _ISO_8601.fullmatch(text.strip())
    if not match:
        raise ValueError("not ISO 8601")
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    moment = datetime(
        int(year), int(month), int(day), int(hour or 0), int(minute or 0), int(second or 0),
        int((fraction or "").ljust(6, "0")[:6]),
    )  # fmt: skip
    if hour is None or (zone and zone.upper() == "Z"):
        return moment.replace(tzinfo=timezone.utc)
    if zone is None:
        return moment
    offset = timedelta(hours=int(zone[1:3]), minutes=int(zone[-2:]))
    return moment.replace(tzinfo=timezone(-offset if zone[0] == "-" else offset))


def _iso_time(at: Any) -> str:
    """UTC, to the millisecond. A time without a zone is local time, as it is to `datetime` and to JavaScript."""
    try:
        if at is None:
            at = time.time()
        if isinstance(at, str):
            at = _parse_time(at)
        if isinstance(at, (int, float)) and not isinstance(at, bool):
            # Seconds, or milliseconds as on the wire: as milliseconds, a current time in seconds would be in 1970.
            milliseconds = math.floor(at if abs(at) >= 1e11 else at * 1000)
            at = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=milliseconds)
        if isinstance(at, datetime):
            return at.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError, OSError):
        pass
    raise StateWriteError("Moda state write has an invalid `at`; dropped")


def _wire_write(write: Mapping[str, Any], drop_keys: Optional[Pattern[str]], max_value_bytes: int) -> Dict[str, Any]:
    """The write as it is sent, without its sequence. Raises on input that cannot be sent."""
    unknown = [str(name) for name in write if name not in _FIELDS]
    if unknown:
        # Ignoring a misspelt `user_id` would store one user's row as state all users share.
        raise StateWriteError(f"Moda state write has unknown fields ({', '.join(sorted(unknown))}); dropped")
    store, op, key = write.get("store"), write.get("op"), write.get("key")
    if not isinstance(store, str) or not store:
        raise StateWriteError("Moda state write needs a store; dropped")
    if not isinstance(key, str) or not key:
        raise StateWriteError("Moda state write needs a key, as text; dropped")
    if op not in _OPS:
        raise StateWriteError("Moda state write has an unknown op; dropped")
    trace_id = write.get("trace_id")
    if isinstance(trace_id, int):
        trace_id = trace.format_trace_id(trace_id)
    ids = {
        "userId": write.get("user_id"),
        "conversationId": write.get("conversation_id"),
        "traceId": trace_id,
        "writeId": write.get("write_id"),
    }
    for name, given in ids.items():
        if given is not None and not isinstance(given, str):
            raise StateWriteError(f"Moda state write has a {name} that is not text; dropped")

    budget = [max_value_bytes]
    content: Dict[str, Any] = {}
    try:
        for name in ("value", "fields", "before"):
            # An explicit None in `value` is a stored null. A deleted row has no content.
            if name in write and (name == "value" or write[name] is not None) and (op != "delete" or name == "before"):
                content[name] = _clean(write[name], drop_keys, budget)
        measured = _dumps([content.get("value"), content.get("fields"), content.get("before")])
        if len(measured.encode()) > max_value_bytes:
            raise _TooLarge
    except _TooLarge:
        message = f"Moda state write to {store} is over the {max_value_bytes}-byte limit; dropped"
        raise StateWriteError(message) from None

    write_id = ids.pop("writeId")
    wire: Dict[str, Any] = {
        "writeId": f"sw_{uuid.uuid4()}" if write_id is None else write_id,
        "store": store,
        "op": op,
        "key": key,
        **content,
    }
    wire.update({name: given for name, given in ids.items() if given is not None})
    wire["at"] = _iso_time(write.get("at"))
    return wire


# ---------------------------------------------------------------------- settings

#: What `moda.init` was given, so a writer needs no key or endpoint of its own.
_init_settings: Dict[str, Any] = {}


def _use_init_settings(
    api_key: Optional[str], endpoint: Optional[str], enabled: bool, headers: Optional[Mapping[str, str]] = None
) -> None:
    # Headers given to moda.init replace the key for traces, so they do here too.
    _init_settings.update(api_key=api_key, endpoint=endpoint, enabled=enabled, authorization=authorization_of(headers))


def _still_on(follows_init: bool) -> bool:
    """Whether a writer may send. One with a key of its own does not follow moda.init's switches."""
    return not follows_init or (bool(_init_settings.get("enabled", True)) and is_tracing_enabled())


def _state_writes_url(endpoint: str) -> str:
    """The state-writes route of an endpoint given to `moda.init`, with or without `/v1/traces`."""
    parts = urllib.parse.urlsplit(endpoint.strip())
    local = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
    if not parts.hostname or not (parts.scheme == "https" or local):
        raise StateWriteError("Moda state writes require an HTTPS endpoint (HTTP is allowed for localhost)", 0)
    path = parts.path.rstrip("/")
    for route in ("/v1/traces", "/v1/state-writes"):
        path = path.removesuffix(route)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, f"{path}/v1/state-writes", "", ""))


def _number(given: Any, default: float, low: float, high: float) -> float:
    """`given` within bounds, or the default when it is not a finite number."""
    try:
        number = float(given)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(number, high)) if math.isfinite(number) else default


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the API key and the writes to another address. It is a refusal."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


@functools.lru_cache(maxsize=1)
def _opener() -> urllib.request.OpenerDirector:
    # Kept, because loading the certificate store for each request is slow. Proxy settings are honoured.
    return urllib.request.build_opener(
        _NoRedirects(), urllib.request.HTTPSHandler(context=ssl.create_default_context())
    )


# ------------------------------------------------------------------- span events


_STORE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", re.ASCII)
_WRITE_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}", re.ASCII)


def _depth(value: Any) -> int:
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return max((1 + _depth(child) for child in children), default=0)


def _would_be_stored(wire: Mapping[str, Any]) -> bool:
    """Whether ingest is sure to accept the write. It says nothing about an event it refuses.

    A doubtful write goes over HTTP instead, where ingest decides and the refusal is reported.
    """
    op = wire["op"]
    if op == "update":
        has_content = isinstance(wire.get("fields", wire.get("value")), dict)
    else:
        has_content = op == "delete" or "value" in wire
    now = time.time()
    content = _dumps([wire.get(name) for name in ("value", "fields", "before")])
    # JavaScript writes 1.2e-06 as 0.0000012, up to 3 characters longer.
    size = len(content.encode()) + 3 * content.count("e-0")
    return (
        has_content
        and size <= MAX_STATE_WRITE_VALUE_BYTES
        and isinstance(wire.get("fields", {}), dict)
        and all(_depth(wire.get(name)) <= _MAX_DEPTH for name in ("value", "fields", "before"))
        and _STORE.fullmatch(wire["store"]) is not None
        and _WRITE_ID.fullmatch(wire["writeId"]) is not None
        and wire["key"] != "*"
        and all(len(wire.get(name, "")) <= 256 for name in ("key", "userId", "conversationId"))
        and _iso_time(now - 729 * 86400) <= wire["at"] <= _iso_time(now + 86000)
    )


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _give_owner(wire: Dict[str, Any], span: Any) -> None:
    """Moda gives an event without IDs those of its span. Do the same, so every write of a turn has one owner.

    Without one, a user's row would be stored as state that all users share.
    """
    attributes = getattr(span, "attributes", None) or {}
    for name, attribute in (("userId", "moda.user_id"), ("conversationId", "moda.conversation_id")):
        inherited = attributes.get(attribute)
        # Ingest ignores a longer one on a span. It counts as JavaScript does, in UTF-16 units.
        if not wire.get(name) and isinstance(inherited, str) and _utf16_length(inherited) <= 512 and inherited:
            wire[name] = inherited


def _has_room(span: Span, size: int) -> bool:
    """Whether the span itself keeps one more event of this size, whole.

    OpenTelemetry drops a span's oldest events past its limit and cuts long
    attributes, without an error. Half the events are left for others, so later
    ones do not push out a write. A span whose limits cannot be read has no room.
    """
    limits, events = getattr(span, "_limits", None), getattr(span, "events", None)
    if limits is None or events is None or not span.get_span_context().trace_flags.sampled:
        return False
    max_events = 128 if limits.max_events is None else limits.max_events
    if len(events) >= max_events // 2 or limits.max_event_attributes == 0:
        return False
    if limits.max_attribute_length is not None and size > limits.max_attribute_length:
        return False
    carried = sum(len(event.attributes.get(STATE_WRITE_ATTRIBUTE, "").encode()) for event in events if event.attributes)
    return bool(carried + size <= MAX_SPAN_STATE_BYTES)


# ------------------------------------------------------------------------ writer

_writers: "weakref.WeakSet[StateWriter]" = weakref.WeakSet()
_writers_lock = threading.Lock()


class StateWriter:
    """Sends state writes to Moda. Safe to use from any thread or task.

    Make one to pass around, or call `configure_state_writes` to set one for the process.

    Args:
        api_key: Defaults to the key given to `moda.init`, or MODA_API_KEY.
        endpoint: Any HTTPS endpoint `moda.init` accepts. Defaults to the one it uses.
        stores: Only these stores are sent. Writes to others are dropped silently.
        redact: Called with a copy of each write before it leaves. Return it,
            changed or not, or None to drop it. If the hook raises, the write is dropped.
        drop_keys: Fields whose names match are removed at any depth. False keeps every field.
        max_value_bytes: Largest `value`, `fields` and `before` of a write, together, as JSON.
            At most 65536, the default. Larger writes are dropped.
        max_batch: Most writes in one request, up to 500.
        flush_delay: Seconds that writes gather before they are sent.
        span_events: Which current spans carry writes as events. By default, those
            that Moda's exporter sends with this writer's key and endpoint; only Moda
            gets the event. False is none. True, or a function that returns true for
            a span, also adds events to other spans, where every exporter of the span
            gets them, and where later events can push them out of a span that
            fills up. Writes that a span cannot carry go over HTTP.
        timeout: Seconds each request may take to connect, or to answer.
        on_error: Called with each `StateWriteError`, on the calling or the sending
            thread. By default the first of each kind is logged as a warning.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        stores: Optional[Iterable[str]] = None,
        redact: Optional[RedactHook] = None,
        drop_keys: Union[Pattern[str], str, None, Literal[False]] = DEFAULT_SECRET_KEYS,
        max_value_bytes: int = MAX_STATE_WRITE_VALUE_BYTES,
        max_batch: int = 100,
        flush_delay: float = 0.05,
        span_events: Union[bool, Callable[[Span], bool], None] = None,
        timeout: float = 10.0,
        on_error: Optional[Callable[[StateWriteError], None]] = None,
    ) -> None:
        self._on_error = on_error
        self._warned: Dict[str, None] = {}
        self._stores = None if stores is None else frozenset([stores] if isinstance(stores, str) else stores)
        self._redact = redact
        if drop_keys is None:
            drop_keys = DEFAULT_SECRET_KEYS
        self._drop_keys = None if drop_keys is False else re.compile(drop_keys)
        self._max_value_bytes = int(
            _number(max_value_bytes, MAX_STATE_WRITE_VALUE_BYTES, 1, MAX_STATE_WRITE_VALUE_BYTES)
        )
        self._max_batch = int(_number(max_batch, 100, 1, _MAX_BATCH))
        self._flush_delay = _number(flush_delay, 0.05, 0, 3600)
        self._span_events = span_events
        self._timeout = _number(timeout, 10.0, 0.001, 3600)
        self._sequence = 0
        self._reset()

        self._url: Optional[str] = None
        self._authorization = ""
        # A writer with no key of its own is off whenever moda.init is.
        self._follows_init = not api_key
        # What the writer is given wins. The rest is as moda.init resolves it: MODA_BASE_URL wins over its endpoint.
        key = api_key or _init_settings.get("api_key") or os.getenv("MODA_API_KEY") or os.getenv("TRACELOOP_API_KEY")
        target = (
            endpoint
            or os.getenv("MODA_BASE_URL")
            or os.getenv("TRACELOOP_BASE_URL")
            or _init_settings.get("endpoint")
            or DEFAULT_ENDPOINT
        )
        if self._is_off():
            return
        try:
            inherited = None if api_key else _init_settings.get("authorization")
            if not inherited and (not isinstance(key, str) or not key.strip()):
                raise StateWriteError("Moda state writes need an API key: call moda.init first, or pass api_key", 0)
            self._authorization = inherited or f"Bearer {str(key).strip()}"
            self._url = _state_writes_url(target)
        except Exception as error:
            self._report(error, "Moda state writes have an endpoint that cannot be used", 0)
        with _writers_lock:
            _writers.add(self)

    def _is_off(self) -> bool:
        return not _still_on(self._follows_init)

    def _reset(self) -> None:
        # Reentrant, for a signal handler or a finalizer that reports a write on a thread already in here.
        self._changed = threading.Condition(threading.RLock())
        self._queue: Deque[bytes] = deque()
        self._queued_bytes = 0
        self._thread: Optional[threading.Thread] = None
        # Counts of writes queued and finished with, in order. A flush waits for one to reach the other.
        self._queued = self._finished = self._flush_to = 0

    # -------------------------------------------------------------- reporting

    def record_state_write(self, write: Optional[StateWrite] = None, /, **fields: Unpack[StateWrite]) -> None:
        """Report one write, after it has landed. Returns at once and never raises.

        Takes the fields of `StateWrite` as keywords, or as one dict.
        """
        try:
            if self._url is not None and not self._is_off():
                self._record({**(write or {}), **fields})
        except Exception as error:
            self._report(error, "Moda state write could not be read")

    def _record(self, write: Dict[str, Any]) -> None:
        if self._stores is not None and write.get("store") not in self._stores:
            return
        if self._redact is not None:
            # The hook gets a copy, so it can change the write without changing the app's own data.
            try:
                redacted: Any = self._redact(copy.deepcopy(write))  # type: ignore[arg-type]
            except Exception as error:
                # Its message can repeat what it was meant to remove.
                raise StateWriteError(f"Moda state write redaction failed ({type(error).__name__}); dropped") from error
            if redacted is None or redacted is False:
                return
            if not isinstance(redacted, Mapping):
                raise StateWriteError("Moda state write redact hook did not return a write; dropped")
            write = dict(redacted)
        wire = _wire_write(write, self._drop_keys, self._max_value_bytes)

        span = trace.get_current_span()
        context = span.get_span_context()
        current, named = trace.format_trace_id(context.trace_id), wire.get("traceId")
        if context.is_valid and (named is None or named.lower() == current):
            if named is None and span.is_recording() and self._add_event(span, wire):
                return
            if self._span_events is not False:
                _give_owner(wire, span)
            wire["traceId"] = current
        self._enqueue(wire)

    def _moda_events(self, span: Span) -> Optional[SpanStateEvents]:
        """Where this span's events go to Moda alone, with this writer's key and endpoint. None if nowhere."""
        processors = getattr(getattr(span, "_span_processor", None), "_span_processors", ())
        for processor in processors:
            events = getattr(processor, "_moda_state_events", None)
            if isinstance(events, SpanStateEvents) and events.authorization == self._authorization:
                try:
                    if _state_writes_url(events.endpoint) == self._url:
                        return events
                except Exception:
                    pass  # a gRPC endpoint, say
        return None

    def _add_event(self, span: Span, wire: Dict[str, Any]) -> bool:
        choice = self._span_events
        if callable(choice):
            try:
                choice = bool(choice(span))
            except Exception as error:
                self._report(error, "Moda state write span_events hook failed; sent over HTTP", 0)
                choice = False
        moda_events = None if choice is False else self._moda_events(span)
        if moda_events is None and not choice:
            return False
        if _would_be_stored(wire):
            with self._changed:
                text = self._stamp(_dumps(wire))
            if moda_events is not None:
                route = Route(wire["writeId"], functools.partial(_still_on, self._follows_init), self._send_instead)
                if moda_events.add(span, STATE_WRITE_EVENT, STATE_WRITE_ATTRIBUTE, text, route):  # type: ignore[arg-type]
                    return True
            elif _has_room(span, len(text.encode())):
                span.add_event(STATE_WRITE_EVENT, {STATE_WRITE_ATTRIBUTE: text})
                return True
        return False

    def _send_instead(self, event: Event, span: ReadableSpan) -> None:
        """Queue for HTTP a write whose span is too large to carry it. Runs as the span is exported."""
        try:
            wire = json.loads(str((event.attributes or {})[STATE_WRITE_ATTRIBUTE]))
            _give_owner(wire, span)
            wire["traceId"] = trace.format_trace_id(span.get_span_context().trace_id)
            self._enqueue(wire)
        except Exception as error:
            self._report(error, "Moda state write could not leave its span")

    def _stamp(self, text: str) -> str:
        """Add the write's place among this writer's writes: it orders those of one millisecond."""
        stamped = f'{text[:-1]},"sequence":{self._sequence}}}'
        self._sequence = (self._sequence + 1) % _MAX_SEQUENCE
        return stamped

    def _enqueue(self, wire: Dict[str, Any]) -> None:
        text = _dumps(wire)
        with self._changed:
            # Numbered and queued in one step, so the queue is in sequence order. One from a span has its number.
            body = (text if "sequence" in wire else self._stamp(text)).encode()
            if len(_BODY_START) + len(body) + len(_BODY_END) > _MAX_BODY_BYTES:
                raise StateWriteError(f"Moda state write is over the {_MAX_BODY_BYTES}-byte request limit; dropped")
            if len(self._queue) >= _MAX_QUEUED_WRITES or self._queued_bytes + len(body) > _MAX_QUEUED_BYTES:
                raise StateWriteError("Moda state write queue is full; dropped")
            self._queue.append(body)
            self._queued_bytes += len(body)
            self._queued += 1
            self._start_thread()
            if len(self._queue) == 1 or len(self._queue) >= self._max_batch:
                self._changed.notify_all()

    def _report(self, error: Exception, message: str, dropped: int = 1) -> None:
        """Hand a failure to `on_error`, or log it. Never raises."""
        try:
            if not isinstance(error, StateWriteError):
                # Another library's message can hold the write's content or the API key.
                cause = error
                error = StateWriteError(f"{message} ({type(cause).__name__})", dropped)
                error.__cause__ = cause
            if self._on_error is not None:
                self._on_error(error)
                return
            text = str(error)
            again = text in self._warned or len(self._warned) >= 100
            if not again:
                self._warned[text] = None
            level = logging.DEBUG if again else logging.WARNING
            logger.log(level, "%s (writes dropped: %d; repeats are logged at debug level)", text, error.dropped)
        except Exception:
            pass

    # ---------------------------------------------------------------- sending

    def flush(self, timeout: Optional[float] = _FLUSH_TIMEOUT) -> bool:
        """Wait until every write queued for HTTP so far has been sent, or dropped and reported.

        Writes on a span are not in this queue. `moda.flush` sends finished spans too.
        Never raises. False when `timeout` seconds pass first; sending goes on in the background.
        """
        deadline = None if timeout is None else time.monotonic() + _number(timeout, _FLUSH_TIMEOUT, 0, 86400)
        with self._changed:
            target = self._queued
            if self._finished >= target:
                return True
            if self._thread is threading.current_thread():
                return False  # called from on_error: waiting here would wait for itself
            self._flush_to = target
            started = self._start_thread()
            self._changed.notify_all()
            if started:
                left = None if deadline is None else deadline - time.monotonic()
                return self._changed.wait_for(lambda: self._finished >= target, left)
        # No new thread can start while the interpreter exits. Send from here.
        while self._queue and (deadline is None or time.monotonic() < deadline):
            self._deliver(self._take_batch(), deadline)
        return self._finished >= target

    async def flush_async(self, timeout: Optional[float] = _FLUSH_TIMEOUT) -> bool:
        """`flush` for asyncio code: does not block the event loop. For spans too, `asyncio.to_thread(moda.flush)`."""
        return await asyncio.to_thread(self.flush, timeout)

    def _start_thread(self) -> bool:
        """Make sure the sending thread runs. Call with the lock held."""
        if self._thread is not None:
            return True
        thread = threading.Thread(target=self._run, name="moda-state-writes", daemon=True)
        self._thread = thread
        try:
            # In an empty context: a long-lived thread must not keep the first caller's span and IDs.
            contextvars.Context().run(thread.start)
        except Exception:  # the interpreter is exiting, or out of threads
            self._thread = None
        return self._thread is not None

    def _run(self) -> None:
        while True:
            with self._changed:
                if not self._changed.wait_for(lambda: self._queue, _IDLE_SECONDS):
                    # In the same step as seeing no writes, so the next one starts a new thread.
                    self._thread = None
                    return
                self._changed.wait_for(
                    lambda: len(self._queue) >= self._max_batch or self._flush_to > self._finished,
                    self._flush_delay,
                )
                batch = self._take_batch()
            try:
                self._deliver(batch)
            except BaseException:
                pass  # on_error called sys.exit(): the writes behind this one still go

    def _take_batch(self) -> List[bytes]:
        batch: List[bytes] = []
        with self._changed:
            size = len(_BODY_START) + len(_BODY_END)
            while self._queue and len(batch) < self._max_batch:
                size += len(self._queue[0]) + (1 if batch else 0)
                if size > _MAX_BODY_BYTES:
                    break
                batch.append(self._queue.popleft())
                self._queued_bytes -= len(batch[-1])
        return batch

    def _deliver(self, batch: List[bytes], deadline: Optional[float] = None) -> None:
        if not batch:
            return
        try:
            # One body for every attempt: a repeat carries the same IDs, times and sequences.
            body = _BODY_START + b",".join(batch) + _BODY_END
            for attempt in range(_ATTEMPTS):
                if self._is_off():
                    return  # turned off since: what was waiting stays in the app too
                try:
                    left = self._timeout if deadline is None else deadline - time.monotonic()
                    self._post(body, len(batch), max(0.001, min(self._timeout, left)))
                    return
                except _Retryable as error:
                    delay = 0.2 * 2**attempt
                    late = deadline is not None and time.monotonic() + delay >= deadline
                    if attempt == _ATTEMPTS - 1 or late:
                        raise StateWriteError(f"Moda state writes failed ({error})", len(batch)) from error.__cause__
                    time.sleep(delay)
        except Exception as error:
            self._report(error, "Moda state writes failed", len(batch))
        finally:
            with self._changed:
                self._finished += len(batch)
                self._changed.notify_all()

    def _post(self, body: bytes, count: int, timeout: float) -> None:
        request = urllib.request.Request(
            self._url or "",
            data=body,
            method="POST",
            headers={
                "Authorization": self._authorization,
                "Content-Type": "application/json",
                # Cloudflare, in front of Moda's ingest, refuses Python's own user agent.
                "User-Agent": USER_AGENT,
            },
        )
        try:
            # Without this, an app that instruments urllib would trace each request.
            with _suppress_instrumentation():
                with _opener().open(request, timeout=timeout) as response:
                    answer = response.read()
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 429 or error.code >= 500:
                raise _Retryable(f"HTTP {error.code}") from error
            raise StateWriteError(f"Moda state writes were refused (HTTP {error.code})", count) from error
        except (OSError, http.client.HTTPException) as error:
            reason = getattr(error, "reason", error)
            raise _Retryable(type(reason).__name__ if isinstance(reason, Exception) else "no connection") from error
        try:
            result = json.loads(answer)
            rejected = result.get("rejected") or []
            reasons = sorted({str(item.get("reason")) for item in rejected})
            accepted, refused = result["accepted"], {item["index"] for item in rejected}
            if type(accepted) is not int or accepted < 0 or not refused <= set(range(count)):
                raise ValueError("not a count of these writes")
            missing = count - accepted - len(refused)
        except Exception as error:
            raise StateWriteError("Moda state writes got an answer that is not Moda's", count) from error
        if missing:
            message = "Moda's answer does not account for every state write"
            self._report(StateWriteError(message, max(0, missing)), message)
        if rejected:
            message = f"Moda rejected state writes: {', '.join(reasons)}"
            self._report(StateWriteError(message, len(rejected)), message)


# -------------------------------------------------------------- the process's writer

_default_writer: Optional[StateWriter] = None


def configure_state_writes(**options: Unpack[StateWriterOptions]) -> StateWriter:
    """Set the writer that `record_state_write` uses. Takes the arguments of `StateWriter`.

    Call it after `moda.init` to use the same key and endpoint. Writes already
    given to an earlier writer are still sent.
    """
    global _default_writer
    _default_writer = StateWriter(**options)
    return _default_writer


def disable_state_writes() -> None:
    """Make `record_state_write` do nothing again, as before `configure_state_writes`."""
    global _default_writer
    _default_writer = None


def record_state_write(write: Optional[StateWrite] = None, /, **fields: Unpack[StateWrite]) -> None:
    """Report one write through the writer set by `configure_state_writes`; does nothing until then.

    Call it after the write has landed. Returns at once and never raises. Takes
    the fields of `StateWrite` as keywords, or as one dict.

        moda.record_state_write(store="files", op="upsert", key="/USER.md", value=text, user_id=user_id)
        moda.record_state_write(store="posts", op="update", key=post_id, fields={"status": "sent"}, user_id=user_id)
        moda.record_state_write(store="memories", op="delete", key=memory_id, user_id=user_id)
    """
    writer = _default_writer
    if writer is not None:
        writer.record_state_write(write, **fields)


def flush_state_writes(timeout: Optional[float] = _FLUSH_TIMEOUT) -> bool:
    """Wait until every writer has sent the writes it queued for HTTP.

    Writes on a span are not in these queues. `moda.flush` does this and sends finished spans too.
    Never raises. False when `timeout` seconds pass first; sending goes on in the background.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    with _writers_lock:
        writers = list(_writers)
    return all([writer.flush(None if deadline is None else deadline - time.monotonic()) for writer in writers])


async def flush_state_writes_async(timeout: Optional[float] = _FLUSH_TIMEOUT) -> bool:
    """`flush_state_writes` for asyncio code: does not block the event loop.

    To send finished spans, and the writes they carry, too, use `await asyncio.to_thread(moda.flush)`.
    """
    return await asyncio.to_thread(flush_state_writes, timeout)


def _at_exit() -> None:
    if not flush_state_writes(_EXIT_TIMEOUT):
        logger.warning("Moda state writes were still waiting to be sent when the process exited")


def _after_fork_in_child() -> None:
    # Threads do not survive a fork, and one may have held a lock. The parent sends what was queued.
    global _writers_lock
    _writers_lock = threading.Lock()
    for writer in list(_writers):
        writer._reset()


atexit.register(_at_exit)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
