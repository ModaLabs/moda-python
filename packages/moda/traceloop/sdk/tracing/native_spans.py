"""Keeps a provider SDK's own span of a call out of Moda's export when Moda records that call.

Anthropic's SDK (from 1.14.0) traces its calls through the app's tracer provider, so Moda's
processor sees a second span for each one, without its conversation or content. Only Moda's
processor skips it: the app may send that span to another backend.
"""

from typing import Callable, Optional, Set

from opentelemetry.context import Context, get_value
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

NATIVE_SCOPE = "com.anthropic.sdk.python"
NATIVE_SPAN_NAME = "anthropic.messages.create"
# Set by moda-anthropic while it sends the request of a call it records. The two packages can be
# installed at different versions, so the key is shared by name: an older one never sets it.
RECORDED_CALL_KEY = "moda_recorded_model_call"

OnStart = Callable[[Span, Optional[Context]], None]


def _is_native_model_span(span: Span) -> bool:
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    # A platform client (Bedrock, Vertex) adds its platform to the scope.
    return span.name == NATIVE_SPAN_NAME and (scope + ".").startswith(NATIVE_SCOPE + ".")


class NativeDuplicates:
    """The spans one processor skips. A span ends as a copy of itself, so they are kept by ID."""

    def __init__(self) -> None:
        self._span_ids: Set[int] = set()

    def watch(self, on_start: OnStart) -> OnStart:
        def watched(span: Span, parent_context: Optional[Context] = None) -> None:
            if get_value(RECORDED_CALL_KEY) and _is_native_model_span(span):
                self._span_ids.add(span.get_span_context().span_id)
            on_start(span, parent_context)

        return watched

    def skip(self, on_end: Callable[[ReadableSpan], None]) -> Callable[[ReadableSpan], None]:
        def skipping(span: ReadableSpan) -> None:
            span_id = span.get_span_context().span_id
            if span_id in self._span_ids:
                self._span_ids.discard(span_id)
                return
            on_end(span)

        return skipping


def native_duplicates_of(processor: SpanProcessor) -> NativeDuplicates:
    """The spans `processor` skips, from the first call on."""
    duplicates = getattr(processor, "_moda_native_duplicates", None)
    if duplicates is None:
        duplicates = NativeDuplicates()
        setattr(processor, "_moda_native_duplicates", duplicates)
        setattr(processor, "on_end", duplicates.skip(processor.on_end))
    return duplicates
