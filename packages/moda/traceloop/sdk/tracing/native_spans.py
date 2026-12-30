"""Keeps a provider SDK's own span of a call out of Moda's export when Moda records that call.

Anthropic's SDK (from 1.14.0) traces its calls through the app's tracer provider, so Moda's
processor sees a second span for each one, without its conversation or content. Only Moda's
processor skips it: the app may send that span to another backend.

LangChain's own Anthropic models are the same case: its instrumentation records the call, with content.
"""

import copy
import weakref
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

from opentelemetry.context import Context, get_value
from opentelemetry.sdk.trace import ReadableSpan, Span
from opentelemetry.trace import SpanContext, get_current_span

NATIVE_SCOPE = "com.anthropic.sdk.python"
NATIVE_SPAN_NAME = "anthropic.messages.create"
# Set by moda-anthropic while it sends the request of a call it records. The two packages can be
# installed at different versions, so the key is shared by name: an older one never sets it.
RECORDED_CALL_KEY = "moda_recorded_model_call"
# LangChain's spans of the models that send exactly one request per call (langchain_context.py). A custom model can
# send several, or answer from somewhere else, so its requests are not duplicates of its span.
# With the native span of that request: a later one is of another call, made while the app reads a stream.
SENDS_ONE_REQUEST: "weakref.WeakKeyDictionary[Any, Optional[SpanContext]]" = weakref.WeakKeyDictionary()
_USAGE = "gen_ai.usage."
# Anthropic's name for a counter that everybody else, ingest included, calls the other one.
_CACHE_WRITE = (_USAGE + "cache_write.input_tokens", _USAGE + "cache_creation.input_tokens")

OnStart = Callable[[Span, Optional[Context]], None]
OnEnd = Callable[[ReadableSpan], None]


class _Placement(NamedTuple):
    """What Moda's export does with a span: skips it, or puts it under `parent`, the span Moda recorded.
    `langchain_span` is that span if LangChain's instrumentation made it."""

    parent: SpanContext
    skipped: bool
    langchain_span: Optional[Span] = None


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


def _is_native_model_span(span: Span) -> bool:
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    # A platform client (Bedrock, Vertex) adds its platform to the scope.
    return span.name == NATIVE_SPAN_NAME and (scope + ".").startswith(NATIVE_SCOPE + ".")


def _is_counted(span: ReadableSpan, langchain_span: Span) -> bool:
    """Whether LangChain's span has the tokens of the native one. While it is open it is given them: LangChain leaves
    out reasoning and cache writes, and everything if the call fails after the response. It overwrites the others."""
    usage = {key: value for key, value in (span.attributes or {}).items() if key.startswith(_USAGE)}
    if langchain_span.is_recording():
        for key, value in usage.items():
            langchain_span.set_attribute(_CACHE_WRITE[1] if key == _CACHE_WRITE[0] else key, value)
        return True
    # A stream the app stopped reading can end after LangChain's span.
    return not usage or any(key.startswith(_USAGE) for key in langchain_span.attributes or {})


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

    def _recorded_by_langchain(self, span: Span, parent_context: Optional[Context]) -> Optional[Span]:
        model = get_current_span(parent_context)
        if not _is_native_model_span(span) or model not in SENDS_ONE_REQUEST:
            return None
        first = SENDS_ONE_REQUEST[model] = SENDS_ONE_REQUEST[model] or span.get_span_context()
        is_duplicate = first == span.get_span_context() and isinstance(model, Span) and model in self._started
        return model if is_duplicate else None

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
        elif model := self._recorded_by_langchain(span, parent_context):
            placement = _Placement(model.get_span_context(), True, model)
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
            elif placement.skipped:
                if placement.langchain_span and not _is_counted(span, placement.langchain_span):
                    on_end(span)
            else:
                # Other processors get the same object, so this one changes a copy.
                moved = copy.copy(span)
                moved._parent = placement.parent
                on_end(moved)

        return skipping
