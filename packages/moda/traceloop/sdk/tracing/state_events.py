"""Puts reported state writes (`moda.state`) on the copy of a span that Moda exports.

Not on the span itself: the app may export it to another backend, which must not
get the agent's state, and OpenTelemetry silently drops events past its limits.
"""

import copy
import weakref
from collections import deque
from typing import Callable, Deque, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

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


#: Set on a copy that carries state writes: the events it was given.
_ADDED = "_moda_state_writes"


class _Waiting(NamedTuple):
    event: Event
    size: int
    wanted: Callable[[], bool]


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

    def add(self, span: Span, name: str, attribute: str, text: str, wanted: Callable[[], bool]) -> bool:
        """Send `text` with the span, if it is still `wanted` when the span ends.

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
        added = _Waiting(Event(name, {attribute: text}), size, wanted)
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
            write = waiting.popleft()
            if write.wanted():
                added.append(write.event)
        if not added:
            return span
        carrying = copy.copy(span)
        _set_events(carrying, [*span.events, *added], span.dropped_events)
        setattr(carrying, _ADDED, added)
        return carrying

    @staticmethod
    def copy_back(carrying: ReadableSpan, span: ReadableSpan) -> None:
        """Give `span` what a callback changed on its copy, for later processors. Not the state writes."""
        added = {id(event) for event in getattr(carrying, _ADDED)}
        events = [event for event in carrying.events if id(event) not in added]
        dropped = span.dropped_events
        vars(span).update({name: value for name, value in vars(carrying).items() if name != _ADDED})
        _set_events(span, events, dropped)

    @staticmethod
    def split(export: Export) -> Export:
        """`export`, in more than one request when a batch with state writes is too large for one."""

        def splitting(spans: Sequence[ReadableSpan]) -> SpanExportResult:
            if len(spans) < 2 or not any(hasattr(span, _ADDED) for span in spans):
                return export(spans)
            if encode_spans(spans).ByteSize() <= MAX_REQUEST_BYTES:
                return export(spans)
            middle = len(spans) // 2
            results = [splitting(spans[:middle]), splitting(spans[middle:])]
            failed = any(result is not SpanExportResult.SUCCESS for result in results)
            return SpanExportResult.FAILURE if failed else SpanExportResult.SUCCESS

        return splitting
