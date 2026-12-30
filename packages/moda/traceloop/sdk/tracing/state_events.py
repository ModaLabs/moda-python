"""Puts reported state writes (`moda.state`) on the copy of a span that Moda exports.

Not on the span itself: the app may export it to another backend, which must not
get the agent's state, and OpenTelemetry silently drops events past its limits.
"""

import copy
import weakref
from collections import deque
from typing import Callable, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import Event, ReadableSpan, Span
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import SpanContext

from traceloop.sdk.tracing.native_spans import NativeDuplicates

#: How much state one span carries, as UTF-8.
MAX_SPAN_STATE_BYTES = 256 * 1024
#: Ingest refuses a trace request over 5,000,000 bytes, traces and all.
MAX_REQUEST_BYTES = 4_000_000

Export = Callable[[Sequence[ReadableSpan]], SpanExportResult]


class Route(NamedTuple):
    """How the writer of a state write wants it handled once it waits for a span."""

    #: The write's ID, which finds the route of an event that a callback has copied or made anew.
    write_id: str
    #: Whether to send it still, asked when the span ends.
    wanted: Callable[[], bool]
    #: Sends an event that its span turned out to have no room for another way. Must not raise.
    instead: Callable[[Event, ReadableSpan], None]


class _Waiting(NamedTuple):
    event: Event
    size: int
    route: Route


#: Set on a copy that carries state writes: what it was given.
_ADDED = "_moda_state_writes"


def _separate(carrying: ReadableSpan, before: Sequence[Event]) -> Tuple[List[Event], List[Event]]:
    """The state writes on `carrying`, and its other events. Events the span had `before` are never state writes.

    By name, because a callback may have replaced the events with copies.
    """
    names = {write.event.name for write in getattr(carrying, _ADDED)}
    old = {id(event) for event in before}
    writes: List[Event] = []
    others: List[Event] = []
    for event in carrying.events:
        (writes if event.name in names and id(event) not in old else others).append(event)
    return writes, others


def _set_events(span: ReadableSpan, events: Sequence[Event], dropped: int) -> None:
    kept: "BoundedList[Event]" = BoundedList(None)
    kept.extend(events)
    kept.dropped = dropped
    span._events = kept


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


def authorization_of(headers: Optional[Mapping[str, str]]) -> Optional[str]:
    """The `Authorization` a request with these headers carries: of names that differ in case, the last."""
    found = [value for name, value in (headers or {}).items() if name.lower() == "authorization"]
    return found[-1] if found else None


class SpanStateEvents:
    """The state writes waiting for their spans to end, for one of Moda's span processors.

    Takes no lock, because a span can end in a forked child whose lock's owner is gone.
    The dict and deque operations used are atomic.
    """

    def __init__(self, endpoint: str, headers: Mapping[str, str], duplicates: NativeDuplicates) -> None:
        #: Where the processor's spans go, for a writer to compare with its own destination.
        self.endpoint = endpoint
        self.authorization = authorization_of(headers)
        self._duplicates = duplicates
        self._waiting: Dict[Tuple[int, int], Deque[_Waiting]] = {}

    def add(self, span: Span, name: str, attribute: str, text: str, route: Route) -> bool:
        """Send `text` with the span, if it is still wanted when the span ends.

        False when the span will not be exported, or carries enough already.
        """
        context = span.get_span_context()
        if context is None or not context.trace_flags.sampled or self._duplicates.skips(context):
            return False
        key = _key(context)
        if key not in self._waiting:
            weakref.finalize(span, self._waiting.pop, key, None).atexit = False
        waiting = self._waiting.setdefault(key, deque())
        size = len(text.encode())
        if size + sum(other.size for other in list(waiting)) > MAX_SPAN_STATE_BYTES:
            return False
        added = _Waiting(Event(name, {attribute: text}), size, route)
        waiting.append(added)
        if span.is_recording():
            return True
        # The span ended meanwhile, on another thread. Either its export took this write, or it is still
        # here. Take back only this one: the export may not have come for the others yet.
        try:
            waiting.remove(added)
        except ValueError:
            return True
        return False

    def attach(self, span: ReadableSpan) -> ReadableSpan:
        """The span to export: a copy with its state writes, or the span itself when it has none."""
        waiting = self._waiting.pop(_key(span.get_span_context()), None)
        added = []
        while waiting:
            try:
                write = waiting.popleft()
            except IndexError:  # `add`, on another thread, took back the last one
                break
            if write.route.wanted():
                added.append(write)
        if not added:
            return span
        carrying = copy.copy(span)
        _set_events(carrying, [*span.events, *(write.event for write in added)], span.dropped_events)
        setattr(carrying, _ADDED, added)
        return carrying

    @staticmethod
    def copy_back(carrying: ReadableSpan, span: ReadableSpan) -> None:
        """Give `span` what a callback changed on its copy, for later processors. Not the state writes."""
        _, events = _separate(carrying, span.events)
        dropped = span.dropped_events
        vars(span).update({name: value for name, value in vars(carrying).items() if name != _ADDED})
        _set_events(span, events, dropped)

    @staticmethod
    def split(export: Export) -> Export:
        """`export`, in more than one request when a batch with state writes is too large for one.

        A span that is too large on its own goes without its writes, which its writer sends another way.
        """

        def splitting(spans: Sequence[ReadableSpan]) -> SpanExportResult:
            if not any(hasattr(span, _ADDED) for span in spans) or encode_spans(spans).ByteSize() <= MAX_REQUEST_BYTES:
                return export(spans)
            if len(spans) == 1:
                return export([_without_writes(spans[0])])
            middle = len(spans) // 2
            results = [splitting(spans[:middle]), splitting(spans[middle:])]
            failed = any(result is not SpanExportResult.SUCCESS for result in results)
            return SpanExportResult.FAILURE if failed else SpanExportResult.SUCCESS

        return splitting


def _without_writes(carrying: ReadableSpan) -> ReadableSpan:
    writes, others = _separate(carrying, ())
    bare = copy.copy(carrying)
    delattr(bare, _ADDED)
    _set_events(bare, others, carrying.dropped_events)
    for event in writes:
        # Each through its own writer, which may be off or have its own `on_error`.
        text = str(event.attributes)
        routes: List[Route] = [write.route for write in getattr(carrying, _ADDED)]
        next((route for route in routes if f'"{route.write_id}"' in text), routes[0]).instead(event, bare)
    return bare
