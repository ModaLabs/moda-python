"""Limits what the processors given to `init` export: embedding calls only when asked for, and HTTP calls without
the query strings and credentials of their URLs.

Embedding calls of OpenAI, Bedrock and Ollama are not instrumented at all, because those also have metrics. The spans
of the others are left out here. Other processors of the app's tracer provider still receive those as recorded.
"""

import copy
import functools
import re
import weakref
from contextvars import ContextVar
from typing import Any, Callable, Dict, Optional, Tuple

from opentelemetry.context import Context, attach, detach, set_value
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_OPERATION_NAME
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    LLMRequestTypeValues,
    SpanAttributes,
)
from opentelemetry.trace import SpanContext, Status
from wrapt import wrap_function_wrapper

_SCOPES = "opentelemetry.instrumentation."
_HTTP_SCOPES = (_SCOPES + "requests", _SCOPES + "urllib3")
_EMBEDDING_SCOPES = tuple(_SCOPES + name for name in ("openai", "cohere", "mistralai", "ollama"))
_URL_ATTRIBUTES = ("http.url", "http.target", "url.full")
# amazon.titan-embed-text-v2:0, cohere.embed-english-v3, amazon.nova-2-multimodal-embeddings-v1:0
_BEDROCK_EMBEDDING_MODEL = re.compile(r"(^|[.-])embed(dings?)?([-:]|$)")
# Set while LlamaIndex's instrumentation starts the span of an embedding call.
_starting_embedding: ContextVar[bool] = ContextVar("moda_starting_embedding", default=False)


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
    # LlamaIndex does not mark them (mark_llama_index_embeddings). The name is the one before llama-index-core 0.10.20.
    return _in_scope(span, _SCOPES + "llamaindex") and (
        _starting_embedding.get() or span.name == "get_query_embedding.task")


def skip_openai_embeddings() -> None:
    """Takes the instrumentation off OpenAI's embedding calls. Call it after `instrument()`."""
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings
    from opentelemetry.instrumentation.utils import unwrap

    unwrap(Embeddings, "create")
    unwrap(AsyncEmbeddings, "create")


def skip_ollama_embeddings() -> None:
    """Takes embedding calls out of the methods that Ollama's instrumentation records."""
    from opentelemetry.instrumentation.ollama import WRAPPED_METHODS

    WRAPPED_METHODS[:] = [method for method in WRAPPED_METHODS if method["method"] != "embeddings"]


def skip_bedrock_embeddings() -> None:
    """Runs embedding calls of new Bedrock clients without their instrumentation. Call it after `instrument()`."""

    def unrecorded(invoke_model: Callable) -> Callable:
        def call(*args: Any, **kwargs: Any) -> Any:
            if not _BEDROCK_EMBEDDING_MODEL.search(str(kwargs.get("modelId", ""))):
                return invoke_model(*args, **kwargs)
            token = attach(set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
            try:
                return invoke_model(*args, **kwargs)
            finally:
                detach(token)

        return functools.wraps(invoke_model)(call)

    def create_client(wrapped: Callable, instance: Any, args: Any, kwargs: Any) -> Any:
        client = wrapped(*args, **kwargs)
        if client.meta.service_model.service_name == "bedrock-runtime":
            client.invoke_model = unrecorded(client.invoke_model)
        return client

    wrap_function_wrapper("botocore.session", "Session.create_client", create_client)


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
        return re.sub(r"[?#]\S*", "", re.sub(r"//[^/?#\s]*@", "//", value))

    def clean_event(event: Event) -> Event:
        attributes = dict(event.attributes or {})
        if "exception.stacktrace" in attributes:
            # The lines of source code can have the URL's parts in any form. Files, lines and errors stay.
            attributes["exception.stacktrace"] = re.sub(r"(?m)^    .*\n?", "", str(attributes["exception.stacktrace"]))
        return Event(event.name, {key: clean(value) for key, value in attributes.items()}, event.timestamp)

    cleaned = copy.copy(span)
    cleaned._attributes = {
        key: clean(value) if key.startswith(("http.", "url.", "user_agent.")) else value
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
        if _key(span.get_span_context()) in parents or (not record_embeddings and _is_embedding_call(span)):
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
