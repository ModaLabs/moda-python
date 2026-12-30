"""Keeps a provider SDK's own span of a call out of Moda's export when Moda records that call.

Anthropic's SDK (from 1.14.0) traces its calls through the app's tracer provider, so Moda's
processor sees a second span for each one, without its conversation or content. Only Moda's
processor skips it: the app may send that span to another backend.
"""

import copy
import threading
import weakref
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from opentelemetry.context import Context, get_value
from opentelemetry.sdk.trace import ReadableSpan, Span
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_RESPONSE_ID
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, SpanAttributes
from opentelemetry.trace import SpanContext, get_current_span

NATIVE_SCOPE = "com.anthropic.sdk.python"
NATIVE_SPAN_NAME = "anthropic.messages.create"
# Set by moda-anthropic while it sends the request of a call it records. The two packages can be
# installed at different versions, so the key is shared by name: an older one never sets it.
RECORDED_CALL_KEY = "moda_recorded_model_call"

OnStart = Callable[[Span, Optional[Context]], None]
OnEnd = Callable[[ReadableSpan], None]


_Key = Tuple[int, int]


class _FrameworkCall:
    """A model span of a framework, and the native spans inside it. A custom model can send several requests in one
    call, and the framework records only what it returns. Which native span is that one is known when both have ended,
    so until then the native spans wait."""

    def __init__(self) -> None:
        self.response_id: Any = None
        self.native: Dict[_Key, Any] = {}  # the response ID of each native span, once it has ended
        self.waiting: List[Tuple[ReadableSpan, "_Placement"]] = []
        self.ended = False

    def records(self, native: _Key) -> bool:
        response_id = self.native.get(native)
        if self.response_id and response_id:
            return bool(self.response_id == response_id)
        return len(self.native) == 1  # a streamed call has no response ID in LangChain


class _Placement(NamedTuple):
    """What Moda's export does with a span: skips it, or puts it under `parent`, the span Moda recorded.
    In a framework's call, only if that call records the span `native`."""

    parent: SpanContext
    skipped: bool
    native: _Key
    call: Optional[_FrameworkCall] = None


def _key(context: SpanContext) -> _Key:
    return context.trace_id, context.span_id


def _placed(span: ReadableSpan, placement: Optional[_Placement]) -> Optional[ReadableSpan]:
    if placement is None or (placement.call and not placement.call.records(placement.native)):
        return span
    if placement.skipped:
        return None
    # Other processors get the same object, so this one changes a copy.
    moved = copy.copy(span)
    moved._parent = placement.parent
    return moved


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
        self._placements: Dict[_Key, _Placement] = {}
        self._framework_calls: Dict[_Key, _FrameworkCall] = {}
        self._lock = threading.Lock()

    def _recorded_by_framework(self, span: Span, parent_context: Optional[Context]) -> Optional[Span]:
        """The model span of a framework such as LangChain, which turns moda-anthropic off for the call it records."""
        if not get_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY) or not _is_native_model_span(span):
            return None
        parent = get_current_span(parent_context)
        if isinstance(parent, Span) and parent in self._started and parent.is_recording() and parent.attributes:
            if SpanAttributes.LLM_REQUEST_TYPE in parent.attributes:
                return parent
        return None

    def _join(self, native: _Key, framework_span: Span) -> _FrameworkCall:
        key = _key(framework_span.get_span_context())
        with self._lock:
            call = self._framework_calls.get(key)
            if call is None:
                call = self._framework_calls[key] = _FrameworkCall()
                weakref.finalize(framework_span, self._framework_calls.pop, key, None).atexit = False
            call.native[native] = None
        return call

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
            placement = _Placement(call.span.get_span_context(), True, _key(context))
        elif call is None and (recorded := self._recorded_by_framework(span, parent_context)):
            placement = _Placement(
                recorded.get_span_context(), True, _key(context), self._join(_key(context), recorded)
            )
        elif span.parent is not None and (inside := self._placements.get(_key(span.parent))) and inside.skipped:
            placement = _Placement(inside.parent, False, inside.native, inside.call)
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

    def skip(self, on_end: OnEnd, before_end: Optional[OnEnd] = None) -> OnEnd:
        """`before_end` gets each span at once, also one that has to wait, because other processors come after."""

        def skipping(span: ReadableSpan) -> None:
            key = _key(span.get_span_context())
            placement = self._placements.get(key)
            call = placement.call if placement else None
            framework_call = self._framework_calls.get(key)
            response_id = (span.attributes or {}).get(GEN_AI_RESPONSE_ID)
            if call is None:
                placed = _placed(span, placement)
                if placed is None:
                    return
                span = placed
            if before_end:
                before_end(span)

            ready = [(span, placement if call else None)]
            with self._lock:
                if call and placement:
                    if placement.skipped:
                        call.native[key] = response_id
                    if not call.ended:
                        call.waiting.append((span, placement))
                        ready = []
                if framework_call:
                    framework_call.response_id = response_id
                    framework_call.ended = True
                    ready = framework_call.waiting + ready
                    framework_call.waiting = []
            for each, its_placement in ready:
                exported = _placed(each, its_placement)
                if exported is not None:
                    on_end(exported)

        return skipping
