"""Limits what the processors given to `init` export: embedding calls only when asked for, and HTTP calls without
the query strings and credentials of their URLs.

Other processors of the app's tracer provider still receive the spans as they were recorded.
"""

import copy
import re
import weakref
from typing import Any, Dict, Optional, Tuple

from opentelemetry.context import Context
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_OPERATION_NAME, GEN_AI_REQUEST_MODEL
from opentelemetry.semconv_ai import LLMRequestTypeValues, SpanAttributes
from opentelemetry.trace import SpanContext, Status

_SCOPES = "opentelemetry.instrumentation."
_HTTP_SCOPES = (_SCOPES + "requests", _SCOPES + "urllib3")
_EMBEDDING_SCOPES = tuple(_SCOPES + name for name in ("openai", "cohere", "mistralai", "ollama"))
_URL_ATTRIBUTES = ("http.url", "http.target", "url.full")
# amazon.titan-embed-text-v2:0, cohere.embed-english-v3, amazon.nova-2-multimodal-embeddings-v1:0
_BEDROCK_EMBEDDING_MODEL = re.compile(r"(^|[.-])embed(dings?)?([-:]|$)")
_LLAMAINDEX_EMBEDDING_SPAN = re.compile(r"embedding\.(task|workflow)$", re.IGNORECASE)


def _in_scope(span: ReadableSpan, *scopes: str) -> bool:
    name = span.instrumentation_scope.name if span.instrumentation_scope else ""
    return any(name == scope or name.startswith(scope + ".") for scope in scopes)


def _is_embedding_call(span: ReadableSpan) -> bool:
    """Whether one of our model instruments recorded this span for an embedding call. An app's own span is kept."""
    attributes = span.attributes or {}
    if _in_scope(span, *_EMBEDDING_SCOPES):
        return (
            attributes.get(SpanAttributes.LLM_REQUEST_TYPE) == LLMRequestTypeValues.EMBEDDING.value
            or attributes.get(GEN_AI_OPERATION_NAME) == "embeddings"
        )
    # These two do not mark embedding calls.
    if _in_scope(span, _SCOPES + "bedrock"):
        return bool(_BEDROCK_EMBEDDING_MODEL.search(str(attributes.get(GEN_AI_REQUEST_MODEL, ""))))
    return _in_scope(span, _SCOPES + "llamaindex") and bool(_LLAMAINDEX_EMBEDDING_SPAN.search(span.name))


def _without_url_secrets(span: ReadableSpan) -> ReadableSpan:
    """A copy of an HTTP client span without query strings, fragments and `user:pass@`, also in its error."""
    recorded = span.attributes or {}
    # A URL can contain spaces, so its query is also looked for as a whole in the texts.
    urls = [str(recorded[key]) for key in _URL_ATTRIBUTES if key in recorded]
    queries = [match.group() for url in urls if (match := re.search(r"[?#].+", url, re.DOTALL))]

    def clean(value: Any) -> Any:
        if isinstance(value, (list, tuple)):  # a captured header
            return tuple(clean(item) for item in value)
        if not isinstance(value, str):
            return value
        for query in queries:
            value = value.replace(query, "")
        return re.sub(r"[?#]\S*", "", re.sub(r"://[^/?#\s]*@", "://", value))

    def clean_event(event: Event) -> Event:
        attributes = dict(event.attributes or {})
        if "exception.stacktrace" in attributes:
            # The lines of source code can have the URL's parts in any form. Files, lines and errors stay.
            attributes["exception.stacktrace"] = re.sub(r"(?m)^    .*\n?", "", str(attributes["exception.stacktrace"]))
        return Event(event.name, {key: clean(value) for key, value in attributes.items()}, event.timestamp)

    cleaned = copy.copy(span)
    cleaned._attributes = {
        key: clean(value) if key.startswith(("http.", "url.")) else value
        for key, value in recorded.items()
        if key != "url.query"
    }
    cleaned._events = [clean_event(event) for event in span.events]
    cleaned._status = Status(span.status.status_code, clean(span.status.description))
    return cleaned


def _key(context: SpanContext) -> Tuple[int, int]:
    return context.trace_id, context.span_id


def limit_capture(processor: SpanProcessor, record_embeddings: bool) -> None:
    """Applies the limits to every span `processor` receives from now on."""
    on_start, on_end = processor.on_start, processor.on_end
    # The parent of each embedding call left out: spans inside the call, such as HTTP ones, move there.
    parents: Dict[Tuple[int, int], Optional[SpanContext]] = {}

    def parent_of(span: ReadableSpan) -> Optional[SpanContext]:
        return parents.get(_key(span.parent), span.parent) if span.parent else None

    def limited_on_start(span: Span, parent_context: Optional[Context] = None) -> None:
        if not record_embeddings and _is_embedding_call(span):
            key = _key(span.get_span_context())
            parents[key] = parent_of(span)
            weakref.finalize(span, parents.pop, key, None).atexit = False
        on_start(span, parent_context)

    def limited_on_end(span: ReadableSpan) -> None:
        if not record_embeddings and _is_embedding_call(span):
            return
        if _in_scope(span, *_HTTP_SCOPES):
            span = _without_url_secrets(span)
        if (parent := parent_of(span)) != span.parent:
            # Other processors get the same object, so this one changes a copy.
            span = copy.copy(span)
            span._parent = parent
        on_end(span)

    processor.on_start = limited_on_start  # type: ignore[method-assign]
    processor.on_end = limited_on_end  # type: ignore[method-assign]
