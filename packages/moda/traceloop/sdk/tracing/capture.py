"""Limits what the processors given to `init` export: embedding calls and web requests only when asked for, and URLs
without their query strings and credentials.

Embedding calls of OpenAI, Bedrock and Ollama are not instrumented at all, because those also have metrics. The spans
of the others are left out here. Other processors of the app's tracer provider still receive those as recorded.
"""

import contextvars
import copy
import functools
import inspect
import re
import weakref
from contextvars import ContextVar
from typing import AbstractSet, Any, Callable, Dict, NamedTuple, Optional, Tuple
from urllib.parse import urlsplit

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.context import Context, attach, detach, set_value
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.util import BoundedList
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_OPERATION_NAME
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    LLMRequestTypeValues,
    SpanAttributes,
)
from opentelemetry.trace import SpanContext, Status
from wrapt import wrap_function_wrapper

from traceloop.sdk.instruments import Instruments
from traceloop.sdk.tracing.web_spans import WebSpans, is_app_data

_SCOPES = "opentelemetry.instrumentation."
_EMBEDDING_SCOPES = tuple(_SCOPES + name for name in ("openai", "cohere", "mistralai", "ollama"))
_URL_ATTRIBUTES = ("http.url", "http.target", "http.path", "url.full", "url.original", "url.path")
_QUERY_ATTRIBUTES = ("url.query", "url.fragment")
_URL_CREDENTIALS = re.compile(r"^([\s<\"']*(?:[a-z][a-z0-9+.-]*:)?)//[^/?#]*@", re.IGNORECASE)
# In a text, `//` starts a URL after a colon, a quote, a space or `<`. Elsewhere it is part of a path.
_TEXT_CREDENTIALS = re.compile(r"(?:^|(?<=[\s<\"':]))//[^/?#\s]*@")
_URL_HEADER = re.compile(r"\.header\.(location|content[-_]location|referer)$")
_TRACEBACK_FRAME = re.compile(r'((?: *\| )?)  File "')
# amazon.titan-embed-text-v2:0, cohere.embed-english-v3, amazon.nova-2-multimodal-embeddings-v1:0
_BEDROCK_EMBEDDING_MODEL = re.compile(r"(^|[.-])embed(dings?)?([-:]|$)")
# Set while LlamaIndex's instrumentation starts the span of an embedding call.
_starting_embedding: ContextVar[bool] = ContextVar("moda_starting_embedding", default=False)


def _in_scope(span: ReadableSpan, *scopes: str) -> bool:
    name = span.instrumentation_scope.name if span.instrumentation_scope else ""
    return any(name == scope or name.startswith(scope + ".") for scope in scopes)


def _is_embedding_call(span: ReadableSpan) -> bool:
    """Whether a model instrument, or Mistral's SDK, starts this span for an embedding call. An app's own is kept."""
    attributes = span.attributes or {}
    if _in_scope(span, "mistralai_sdk_tracer"):  # the SDK's own span, which has no attributes yet
        return span.name.startswith("embeddings_")
    if _in_scope(span, *_EMBEDDING_SCOPES):
        return (
            attributes.get(SpanAttributes.LLM_REQUEST_TYPE) == LLMRequestTypeValues.EMBEDDING.value
            or attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
        )
    # See mark_llama_index_embeddings. The name is the one before llama-index-core 0.10.20.
    return _in_scope(span, _SCOPES + "llamaindex") and (
        _starting_embedding.get() or span.name == "get_query_embedding.task")


def skip_openai_embeddings() -> None:
    """Takes the instrumentation off OpenAI's embedding calls. Call it after `instrument()`."""
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings
    from opentelemetry.instrumentation.utils import unwrap

    unwrap(Embeddings, "create")
    unwrap(AsyncEmbeddings, "create")


def _call_unrecorded(call: Callable, *args: Any, **kwargs: Any) -> Any:
    """Calls a sync or async function whose instrumentation skips calls made with the suppression key."""

    async def awaited(result: Any) -> Any:
        token = attach(set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
        try:
            return await result
        finally:
            detach(token)

    token = attach(set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
    try:
        result = call(*args, **kwargs)
    finally:
        detach(token)
    return awaited(result) if inspect.isawaitable(result) else result


def skip_ollama_embeddings() -> None:
    """Keeps embedding calls from Ollama's instrumentation. Call it after `instrument()`.

    An instrumentation the app adds later wraps this one, so it still records them.
    """

    def request(wrapped: Callable, instance: Any, args: Any, kwargs: Any) -> Any:
        # (response type, method, path)
        if len(args) > 2 and str(args[2]).rstrip("/").endswith(("/embeddings", "/embed")):
            return _call_unrecorded(wrapped, *args, **kwargs)
        return wrapped(*args, **kwargs)

    wrap_function_wrapper("ollama._client", "Client._request", request)
    wrap_function_wrapper("ollama._client", "AsyncClient._request", request)


def skip_bedrock_embeddings(instrumentor: Any) -> None:
    """Keeps embedding calls from `instrumentor`, until it is uninstrumented. Call it before `instrument()`."""
    from opentelemetry.instrumentation import bedrock
    from opentelemetry.instrumentation.utils import unwrap

    # The functions that instrument a new client's methods: sync, async and streaming.
    factories = [name for name in dir(bedrock) if re.match(r"_instrumented\w*_model_invoke", name)]
    if not factories:
        raise RuntimeError("this version of opentelemetry-instrumentation-bedrock is not supported")

    def factory(wrapped: Callable, instance: Any, args: Any, kwargs: Any) -> Callable:
        instrumented = wrapped(*args, **kwargs)

        def invoke_model(*args: Any, **kwargs: Any) -> Any:
            if _BEDROCK_EMBEDDING_MODEL.search(str(kwargs.get("modelId", ""))):
                return _call_unrecorded(instrumented, *args, **kwargs)
            return instrumented(*args, **kwargs)

        return functools.wraps(instrumented)(invoke_model)

    for name in factories:
        wrap_function_wrapper(bedrock, name, factory)

    def uninstrument(**kwargs: Any) -> None:
        for name in factories:
            unwrap(bedrock, name)
        del instrumentor._uninstrument
        instrumentor._uninstrument(**kwargs)

    instrumentor._uninstrument = uninstrument


def mark_llama_index_embeddings() -> None:
    """Tells `limit_capture` which LlamaIndex spans are embedding calls. Their names are those of the app's classes."""
    from llama_index.core.base.embeddings.base import BaseEmbedding

    kinds: Tuple[type, ...] = (BaseEmbedding,)
    try:
        from llama_index.core.base.embeddings.base_sparse import BaseSparseEmbedding

        kinds += (BaseSparseEmbedding,)
    except ImportError:  # an older version
        pass

    def new_span(wrapped: Callable, instance: Any, args: Any, kwargs: Any) -> Any:
        token = _starting_embedding.set(isinstance(kwargs.get("instance"), kinds))
        try:
            return wrapped(*args, **kwargs)
        finally:
            _starting_embedding.reset(token)

    wrap_function_wrapper(
        "opentelemetry.instrumentation.llamaindex.dispatcher_wrapper", "OpenLLMetrySpanHandler.new_span", new_span)


def _without_source_lines(traceback: str) -> str:
    """A traceback with only its files, lines and errors. A line of source code can have a URL's parts in any form."""
    kept = []
    source = None  # how the source lines of the last frame start: those of an exception group have `|` before them
    for line in traceback.split("\n"):
        if frame := _TRACEBACK_FRAME.match(line):
            source = frame.group(1) + "    "
        elif source and (line.startswith(source) or line.strip(" |") == ""):
            continue
        else:
            source = None
        kept.append(line)
    return "\n".join(kept)


def _is_whole(value: Any, attributes: Any) -> bool:
    """Whether no value, or item of a list, can have been cut by OpenTelemetry's length limit. Half a URL can end
    inside its credentials or its query, so what is left cannot be cleaned."""
    limit = getattr(attributes, "max_value_len", None)
    values = value if isinstance(value, (list, tuple)) else [value]
    return limit is None or all(len(item) < limit for item in values if isinstance(item, str))


def _is_url(value: Any) -> bool:
    urls = value if isinstance(value, (list, tuple)) else [value]
    try:
        return all(isinstance(url, str) and urlsplit(url) is not None for url in urls)
    except ValueError:  # such as an open bracket in the host
        return False


def _can_have_url(key: str) -> bool:
    return (
        key in _URL_ATTRIBUTES or key in _QUERY_ATTRIBUTES or key == "user_agent.original"
        or (key.startswith("http.") and ".header." in key)
    )


def _without_url_secrets(span: ReadableSpan, is_web: bool) -> ReadableSpan:
    """A copy without the query strings, fragments and `user:pass@` in its URLs and headers. Those of a web span are
    also removed from its error. Other spans can have a text of the app there."""
    recorded = span.attributes or {}
    if not is_web and not any(map(_can_have_url, recorded)):
        return span
    # A URL can contain spaces, so its query is also looked for as a whole in the texts.
    urls = [str(recorded[key]) for key in _URL_ATTRIBUTES if key in recorded]
    queries = [match.group() for url in urls if (match := re.search(r"[?#].+", url, re.DOTALL))]
    urls_are_clear = _is_whole(urls, span._attributes) and _is_url(urls)

    def clean(value: Any) -> Any:
        """Cleans a text that can contain URLs."""
        if not isinstance(value, str):
            return value
        for query in queries:
            value = value.replace(query, "")
        return re.sub(r"[?#]\S*", "", _TEXT_CREDENTIALS.sub("//", value))

    def clean_attribute(key: str, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(clean_attribute(key, item) for item in value)
        if not isinstance(value, str) or not key.startswith(("http.", "url.", "user_agent.")):
            return value
        if key in _URL_ATTRIBUTES or ".header." in key:
            # All of it from the first `?` or `#`: the query of a URL in a header can contain spaces.
            value = re.split(r"[?#]", value, maxsplit=1)[0]
            if key in ("http.target", "url.path"):  # `//team@x/` is a path here
                return value
            if key in _URL_ATTRIBUTES or _URL_HEADER.search(key):
                return _URL_CREDENTIALS.sub(r"\1//", value)
        return clean(value)

    def can_be_sent(key: str, value: Any) -> bool:
        if key in _QUERY_ATTRIBUTES or not _can_have_url(key):
            return key not in _QUERY_ATTRIBUTES
        is_url = key in _URL_ATTRIBUTES or _URL_HEADER.search(key)
        return _is_whole(value, span._attributes) and (not is_url or _is_url(value))

    def clean_event(event: Event) -> Event:
        attributes = {
            key: value for key, value in (event.attributes or {}).items()
            if key not in ("exception.message", "exception.stacktrace")
            or (urls_are_clear and _is_whole(value, event.attributes))}
        if "exception.stacktrace" in attributes:
            attributes["exception.stacktrace"] = _without_source_lines(str(attributes["exception.stacktrace"]))
        cleaned = BoundedAttributes(attributes={key: clean(value) for key, value in attributes.items()})
        cleaned.dropped = event.dropped_attributes
        return Event(event.name, cleaned, event.timestamp)

    cleaned = copy.copy(span)
    cleaned._attributes = BoundedAttributes(attributes={
        key: clean_attribute(key, value) if is_web or _can_have_url(key) else value
        for key, value in recorded.items() if can_be_sent(key, value)})
    cleaned._attributes.dropped = span.dropped_attributes
    if not is_web:
        return cleaned
    cleaned._events = BoundedList.from_seq(None, [clean_event(event) for event in span.events])
    cleaned._events.dropped = span.dropped_events
    cleaned._status = Status(
        span.status.status_code, clean(span.status.description) if urls_are_clear else None)
    return cleaned


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


class _HeldStart(NamedTuple):
    """The start of a web span, for when it turns out to be needed."""

    span: "weakref.ref[Span]"
    parent_context: Optional[Context]
    variables: contextvars.Context


def _only_app_data(held: _HeldStart, ended: ReadableSpan, on_start: Callable) -> Optional[ReadableSpan]:
    """What the app or Moda put on a web span while it was the current one, such as `moda.decide`, or None.

    It is a copy with nothing else of the request. It gets the `on_start` that the span would have had."""
    span, recorded = held.span(), ended._attributes
    attributes = {key: value for key, value in (ended.attributes or {}).items() if is_app_data(key)}
    if span is None or not attributes:
        return None
    started = copy.copy(span)
    started._attributes = BoundedAttributes(
        maxlen=getattr(recorded, "maxlen", None), attributes=attributes, immutable=False,
        max_value_len=getattr(recorded, "max_value_len", None))
    started._events = BoundedList.from_seq(None, [event for event in ended.events if is_app_data(event.name)])
    started._status = Status(ended.status.status_code)
    started._end_time = None
    held.variables.run(on_start, started, held.parent_context)
    started._end_time = ended.end_time
    return started._readable_span()


def limit_capture(processor: SpanProcessor, instruments: AbstractSet[Instruments]) -> None:
    """Applies the limits to every span `processor` receives from now on."""
    on_start, on_end = processor.on_start, processor.on_end
    record_embeddings = Instruments.EMBEDDINGS in instruments
    web_spans = WebSpans(instruments)
    # The parent of each span left out, and the new parent of each span started inside one, such as an HTTP call in an
    # embedding call. A span can end after the one around it is gone, so it has an entry of its own.
    left_out: Dict[Tuple[int, int], Optional[SpanContext]] = {}
    moved: Dict[Tuple[int, int], Optional[SpanContext]] = {}
    held: Dict[Tuple[int, int], _HeldStart] = {}

    def limited_on_start(span: Span, parent_context: Optional[Context] = None) -> None:
        parent = left_out.get(_key(span.parent), span.parent) if span.parent else None
        is_embedding = not record_embeddings and _is_embedding_call(span)
        is_left_out = is_embedding or web_spans.leaves_out(span)
        if is_left_out or parent != span.parent:
            entries, key = left_out if is_left_out else moved, _key(span.get_span_context())
            entries[key] = parent
            weakref.finalize(span, entries.pop, key, None).atexit = False
        if is_left_out:
            if not is_embedding:
                held[key] = _HeldStart(weakref.ref(span), parent_context, contextvars.copy_context())
                weakref.finalize(span, held.pop, key, None).atexit = False
            return  # `processor` sees neither its start nor its end
        on_start(span, parent_context)

    def limited_on_end(span: ReadableSpan) -> None:
        key = _key(span.get_span_context())
        if key in left_out:
            data = _only_app_data(held[key], span, on_start) if key in held else None
            if data is None:
                return
            span = data
        span = _without_url_secrets(span, web_spans.is_web(span))
        if key in moved or key in left_out:
            # Other processors get the same object, so this one changes a copy.
            span = copy.copy(span)
            span._parent = moved[key] if key in moved else left_out[key]
        on_end(span)

    processor.on_start = limited_on_start  # type: ignore[method-assign]
    processor.on_end = limited_on_end  # type: ignore[method-assign]
