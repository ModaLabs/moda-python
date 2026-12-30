"""Puts reported state writes (`moda.state`) on the copy of a span that Moda exports.

Not on the span itself: the app may export it to another backend, which must not
get the agent's state, and OpenTelemetry silently drops events past its limits.
"""

import copy
import weakref
from collections import deque
from typing import Deque, Dict, Mapping, Optional, Tuple

from opentelemetry.sdk.trace import Event, ReadableSpan, Span
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import SpanContext

from traceloop.sdk.tracing.native_spans import NativeDuplicates

#: Ingest refuses a trace request over 5 MB, so one span carries only this much state.
MAX_SPAN_STATE_CHARS = 256 * 1024


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


class SpanStateEvents:
    """The state writes waiting for their spans to end, for one of Moda's span processors.

    Takes no lock, because a span can end in a forked child whose lock's owner is gone.
    The dict and deque operations used are atomic.
    """

    def __init__(self, endpoint: str, headers: Mapping[str, str], duplicates: NativeDuplicates) -> None:
        #: Where the processor's spans go, for a writer to compare with its own destination.
        self.endpoint = endpoint
        self.authorization: Optional[str] = next(
            (value for name, value in (headers or {}).items() if name.lower() == "authorization"), None
        )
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
        return carrying
