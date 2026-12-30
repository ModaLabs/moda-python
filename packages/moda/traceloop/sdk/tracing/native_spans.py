"""Keeps a provider SDK's own span of a call out of Moda's export when Moda records that call.

Anthropic's SDK (from 1.14.0) traces its calls through the app's tracer provider, so Moda's
processor sees a second span for each one, without its conversation or content. Only Moda's
processor skips it: the app may send that span to another backend.
"""

import copy
import weakref
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

from opentelemetry.context import Context, get_value
from opentelemetry.sdk.trace import ReadableSpan, Span
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, SpanAttributes
from opentelemetry.trace import SpanContext, get_current_span

NATIVE_SCOPE = "com.anthropic.sdk.python"
NATIVE_SPAN_NAME = "anthropic.messages.create"
# Set by moda-anthropic while it sends the request of a call it records. The two packages can be
# installed at different versions, so the key is shared by name: an older one never sets it.
RECORDED_CALL_KEY = "moda_recorded_model_call"

OnStart = Callable[[Span, Optional[Context]], None]
OnEnd = Callable[[ReadableSpan], None]


class _Placement(NamedTuple):
    """What Moda's export does with a span: skips it, or puts it under `parent`, the span Moda recorded."""

    parent: SpanContext
    skipped: bool


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


def _is_native_model_span(span: Span) -> bool:
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    # A platform client (Bedrock, Vertex) adds its platform to the scope.
    return span.name == NATIVE_SPAN_NAME and (scope + ".").startswith(NATIVE_SCOPE + ".")


class NativeDuplicates:
    """The spans one processor skips, and the spans directly inside those, which it puts under Moda's span.

    Both are in one trace, because Moda's span is current while the native one starts. Trace IDs never
    change: the request may already have carried them to another service.
    A span ends as a copy of itself, so placements are kept by ID, for as long as the span exists.
    """

    def __init__(self) -> None:
        # The spans this processor gets. Moda's span can be in another provider, and then the native one is kept.
        self._started: "weakref.WeakSet[Span]" = weakref.WeakSet()
        self._placements: Dict[Tuple[int, int], _Placement] = {}

    def _recorded_by_framework(self, span: Span, parent_context: Optional[Context]) -> Optional[SpanContext]:
        """The model span of a framework such as LangChain, which turns moda-anthropic off for the call it records."""
        if not get_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY) or not _is_native_model_span(span):
            return None
        parent = get_current_span(parent_context)
        if isinstance(parent, Span) and parent in self._started and parent.is_recording() and parent.attributes:
            if SpanAttributes.LLM_REQUEST_TYPE in parent.attributes:
                return parent.get_span_context()
        return None

    def _place(self, span: Span, parent_context: Optional[Context]) -> None:
        context = span.get_span_context()
        call: Any = get_value(RECORDED_CALL_KEY)
        is_duplicate = False
        if call is not None and call.active and _is_native_model_span(span):
            # Only the first: a later one is of another call made during this one, as by HTTP middleware.
            if call.native_span is None:
                call.native_span = context
            is_duplicate = call.native_span == context and call.span in self._started
        if is_duplicate:
            placement = _Placement(call.span.get_span_context(), True)
        elif call is None and (recorded := self._recorded_by_framework(span, parent_context)):
            placement = _Placement(recorded, True)
        elif span.parent is not None and (inside := self._placements.get(_key(span.parent))) and inside.skipped:
            placement = _Placement(inside.parent, False)
        else:
            return
        self._placements[_key(context)] = placement
        weakref.finalize(span, self._placements.pop, _key(context), None).atexit = False

    def watch(self, on_start: OnStart) -> OnStart:
        def watched(span: Span, parent_context: Optional[Context] = None) -> None:
            self._started.add(span)
            self._place(span, parent_context)
            on_start(span, parent_context)

        return watched

    def skip(self, on_end: OnEnd) -> OnEnd:
        def skipping(span: ReadableSpan) -> None:
            placement = self._placements.get(_key(span.get_span_context()))
            if placement is None:
                on_end(span)
            elif not placement.skipped:
                # Other processors get the same object, so this one changes a copy.
                moved = copy.copy(span)
                moved._parent = placement.parent
                on_end(moved)

        return skipping
