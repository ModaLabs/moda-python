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
from opentelemetry.trace import SpanContext

NATIVE_SCOPE = "com.anthropic.sdk.python"
NATIVE_SPAN_NAME = "anthropic.messages.create"
# Set by moda-anthropic while it sends the request of a call it records. The two packages can be
# installed at different versions, so the key is shared by name: an older one never sets it.
RECORDED_CALL_KEY = "moda_recorded_model_call"

OnStart = Callable[[Span, Optional[Context]], None]
OnEnd = Callable[[ReadableSpan], None]


class _Placement(NamedTuple):
    """Where Moda's export puts a span: in place of a skipped one, `context` is that of Moda's span."""

    context: SpanContext
    parent: Optional[SpanContext]
    skipped: bool


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


def _is_native_model_span(span: Span) -> bool:
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    # A platform client (Bedrock, Vertex) adds its platform to the scope.
    return span.name == NATIVE_SPAN_NAME and (scope + ".").startswith(NATIVE_SCOPE + ".")


class NativeDuplicates:
    """The spans one processor skips, and the spans inside those, which it puts under Moda's span.

    The native span and Moda's can be in different traces, so the spans inside move to Moda's trace.
    A span ends as a copy of itself, so placements are kept by ID, for as long as the span exists.
    """

    def __init__(self) -> None:
        self._placements: Dict[Tuple[int, int], _Placement] = {}

    def _place(self, span: Span) -> None:
        context = span.get_span_context()
        call: Any = get_value(RECORDED_CALL_KEY)
        if call is not None and call.active and _is_native_model_span(span):
            call.native_span_skipped = True
            outer = self._placements.get(_key(call.span_context))
            placement = _Placement(outer.context if outer else call.span_context, None, True)
        elif span.parent is not None and (inside := self._placements.get(_key(span.parent))):
            moved = SpanContext(
                inside.context.trace_id, context.span_id, context.is_remote, context.trace_flags, context.trace_state
            )
            placement = _Placement(moved, inside.context, False)
        else:
            return
        self._placements[_key(context)] = placement
        weakref.finalize(span, self._placements.pop, _key(context), None).atexit = False

    def watch(self, on_start: OnStart) -> OnStart:
        def watched(span: Span, parent_context: Optional[Context] = None) -> None:
            self._place(span)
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
                moved._context, moved._parent = placement.context, placement.parent
                on_end(moved)

        return skipping
