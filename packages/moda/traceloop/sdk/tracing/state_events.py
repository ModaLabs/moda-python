"""Puts reported state writes (`moda.state`) on the copy of a span that Moda exports.

Not on the span itself: the app may export it to another backend, which must not
get the agent's state, and OpenTelemetry silently drops events past its limits.
"""

import copy
import weakref
from collections import deque
from typing import Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

from opentelemetry.sdk.trace import Event, ReadableSpan, Span
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import SpanContext

from traceloop.sdk.tracing.native_spans import NativeDuplicates

#: Ingest refuses a trace request over 5 MB, traces and all. So one span carries only
#: this much state, and one request only this much, which leaves room for the traces.
MAX_SPAN_STATE_CHARS = 256 * 1024
MAX_REQUEST_STATE_CHARS = 1024 * 1024

Export = Callable[[Sequence[ReadableSpan]], SpanExportResult]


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
        self._waiting: Dict[Tuple[int, int], Deque[Event]] = {}

    def add(self, span: Span, name: str, attribute: str, text: str) -> bool:
        """Send `text` with the span. False when the span will not be exported, or carries enough already."""
        context = span.get_span_context()
        if context is None or not context.trace_flags.sampled or self._duplicates.skips(context):
            return False
        key = _key(context)
        if key not in self._waiting:
            weakref.finalize(span, self._waiting.pop, key, None).atexit = False
        waiting = self._waiting.setdefault(key, deque())
        carried = sum(len(str((event.attributes or {}).get(attribute))) for event in list(waiting))
        if carried + len(text) > MAX_SPAN_STATE_CHARS:
            return False
        event = Event(name, {attribute: text})
        waiting.append(event)
        if span.is_recording():
            return True
        # The span ended meanwhile, on another thread. Either its export took the event, or it is still here.
        try:
            waiting.remove(event)
        except ValueError:
            return True
        self._waiting.pop(key, None)
        return False

    def attach(self, span: ReadableSpan) -> ReadableSpan:
        """The span to export: a copy with its state writes, or the span itself when it has none."""
        waiting = self._waiting.pop(_key(span.get_span_context()), None)
        added = []
        while waiting:
            added.append(waiting.popleft())
        if not added:
            return span
        events: "BoundedList[Event]" = BoundedList(None)
        events.extend([*span.events, *added])
        events.dropped = span.dropped_events
        carrying = copy.copy(span)
        carrying._events = events
        carrying._moda_state_chars = sum(  # type: ignore[attr-defined]
            len(str(value)) for event in added for value in (event.attributes or {}).values()
        )
        return carrying

    def split(self, export: Export) -> Export:
        """`export`, in more than one request when a batch carries much state. Other batches are unchanged."""

        def splitting(spans: Sequence[ReadableSpan]) -> SpanExportResult:
            requests: List[List[ReadableSpan]] = [[]]
            carried = 0
            for span in spans:
                size = getattr(span, "_moda_state_chars", 0)
                if size and carried and carried + size > MAX_REQUEST_STATE_CHARS:
                    requests.append([])
                    carried = 0
                requests[-1].append(span)
                carried += size
            if len(requests) == 1:
                return export(spans)
            results = [export(request) for request in requests]
            failed = any(result is not SpanExportResult.SUCCESS for result in results)
            return SpanExportResult.FAILURE if failed else SpanExportResult.SUCCESS

        return splitting
