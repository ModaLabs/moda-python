"""Keeps a provider SDK's own span of a call out of Moda's export when Moda records that call.

Anthropic's SDK (from 1.14.0) traces its calls through the app's tracer provider, so Moda's
processor sees a second span for each one, without its conversation or content. Only Moda's
processor skips it: the app may send that span to another backend.
"""

import copy
import threading
import weakref
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.context import Context, get_value
from opentelemetry.sdk.trace import ReadableSpan, Span
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_RESPONSE_ID
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, SpanAttributes
from opentelemetry.trace import SpanContext, StatusCode, get_current_span

NATIVE_SCOPE = "com.anthropic.sdk.python"
NATIVE_SPAN_NAME = "anthropic.messages.create"
# Set by moda-anthropic while it sends the request of a call it records. The two packages can be
# installed at different versions, so the key is shared by name: an older one never sets it.
RECORDED_CALL_KEY = "moda_recorded_model_call"

OnStart = Callable[[Span, Optional[Context]], None]
OnEnd = Callable[[ReadableSpan], None]


_Key = Tuple[int, int]


_USAGE = ("gen_ai.usage.", "llm.usage.")
# Names of the same counter.
_COUNTERS = {
    "prompt_tokens": "input_tokens",
    "completion_tokens": "output_tokens",
    "cache_write_input_tokens": "cache_creation_input_tokens",
    "reasoning_output_tokens": "reasoning_tokens",
}
_TOTAL = "total_tokens"


def _counter(key: str) -> Optional[str]:
    """Which token counter an attribute is, if it is one."""
    if not key.startswith(_USAGE):
        return None
    name = key.split("usage.", 1)[1].replace(".", "_")
    return _COUNTERS.get(name, name)


class _Result(NamedTuple):
    """What a model span says about its response."""

    response_id: Any
    usage: Dict[str, Any]  # the attributes that count tokens
    failed: bool

    @classmethod
    def of(cls, span: ReadableSpan) -> "_Result":
        attributes = span.attributes or {}
        return cls(
            attributes.get(GEN_AI_RESPONSE_ID),
            {key: value for key, value in attributes.items() if value and _counter(key)},
            span.status.status_code is StatusCode.ERROR,
        )

    def counters(self) -> Set[Optional[str]]:
        return {_counter(key) for key in self.usage}


class _FrameworkCall:
    """A model span of a framework, and the native spans inside it. A custom model can send several requests in one
    call, and the framework records only what it returns. Which native span is that one is known when both have ended,
    so until then the native spans wait."""

    def __init__(self) -> None:
        self.result: Optional[_Result] = None  # once it has ended
        self.native: Dict[_Key, Optional[_Result]] = {}
        self.waiting: List[Tuple[ReadableSpan, "_Placement"]] = []
        self.released: Set[_Key] = set()  # sent before this was known

    def records(self, native: _Key) -> bool:
        call, request = self.result, self.native.get(native)
        if call is None:
            return False
        if request is None:
            return len(self.native) == 1
        if call.failed:  # it records the failure of a request, but not a response it got before it failed
            return len(self.native) == 1 and not request.response_id
        if call.response_id and request.response_id:
            return bool(call.response_id == request.response_id)
        return len(self.native) == 1  # a streamed call has no response ID in LangChain

    def is_duplicate(self, native: _Key) -> bool:
        return native not in self.released and self.records(native)

    def reconciled(self, span: ReadableSpan) -> ReadableSpan:
        """The framework's span, with the token counts that only its native span has, unless that one was sent. Then
        it is without those that were."""
        for key, request in self.native.items():
            if request and self.records(key):
                if key in self.released:
                    return _with_usage(span, request.counters(), {})
                own = _Result.of(span).counters()
                extra = {name: value for name, value in request.usage.items() if _counter(name) not in own}
                return _with_usage(span, {_counter(name) for name in extra}, extra) if extra else span
        return span

    def rest_of(self, span: ReadableSpan) -> Optional[ReadableSpan]:
        """A native span that ends after the framework's, if it counts tokens which that one was sent without."""
        sent = self.result.counters() if self.result else set()
        if _Result.of(span).counters() - sent - {_TOTAL}:
            return _with_usage(span, sent, {})
        return None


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
    if placement is None or (placement.call and not placement.call.is_duplicate(placement.native)):
        return span
    if placement.skipped:
        return None
    # Other processors get the same object, so this one changes a copy.
    moved = copy.copy(span)
    moved._parent = placement.parent
    return moved


def _with_usage(span: ReadableSpan, removed: Set[Optional[str]], added: Dict[str, Any]) -> ReadableSpan:
    """A copy without the counters `removed`, and with the attributes `added`."""
    if removed and not added:
        removed = removed | {_TOTAL}  # it includes them
    copied = copy.copy(span)
    attributes: Any = span._attributes or {}
    changed = BoundedAttributes(maxlen=getattr(attributes, "maxlen", None), immutable=False)
    changed.dropped = getattr(attributes, "dropped", 0)
    for key, value in attributes.items():
        if _counter(key) is None or _counter(key) not in removed:
            changed[key] = value
    for key, value in added.items():
        changed[key] = value
    copied._attributes = changed
    return copied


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
                        call.native[key] = _Result.of(span)
                    if call.result is None:
                        call.waiting.append((span, placement))
                        ready = []
                    elif placement.skipped and call.is_duplicate(key):
                        rest = call.rest_of(span)
                        ready = [(rest, None)] if rest else []
                if framework_call:
                    framework_call.result = _Result.of(span)
                    ready = framework_call.waiting + [
                        (framework_call.reconciled(each), its_placement) for each, its_placement in ready
                    ]
                    framework_call.waiting = []
            for each, its_placement in ready:
                exported = _placed(each, its_placement)
                if exported is not None:
                    on_end(exported)

        return skipping

    def release_before(self, action: Callable[..., Any], on_end: OnEnd, is_last: bool = False) -> Callable[..., Any]:
        """Sends the spans that wait before `action`, a flush or a shutdown. If a framework's span turns out to record
        one of them, it is sent without the token counts of that one, so that they count once.

        A span inside a native one that still runs goes on waiting for it, unless `action` is the last."""

        def releasing(*args: Any, **kwargs: Any) -> Any:
            spans = []
            with self._lock:
                for call in list(self._framework_calls.values()):
                    call.released |= {placement.native for _, placement in call.waiting if placement.skipped}
                    waiting, call.waiting = call.waiting, []
                    for span, placement in waiting:
                        if is_last or placement.native in call.released:
                            spans.append(span)
                        else:
                            call.waiting.append((span, placement))
            for span in spans:
                on_end(span)
            return action(*args, **kwargs)

        return releasing
