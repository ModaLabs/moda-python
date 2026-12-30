"""Puts the conversation and user set in code (`moda.conversation_id`, `moda.user_id`) on every AI span Moda exports.

The IDs are read when a span starts, in the caller's own context, and written when it ends. Only then is it known
whether it is an AI span, since most instrumentations say so after starting it, and whether it names its own IDs.
"""

import weakref
from typing import Any, Dict, Optional, Tuple

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_OPERATION_NAME
from opentelemetry.semconv_ai import LLMRequestTypeValues, SpanAttributes

from traceloop.sdk.conversation import get_conversation_id, get_user_id

CONVERSATION_ID = "moda.conversation_id"
USER_ID = "moda.user_id"
_AI_ATTRIBUTES = ("gen_ai.", "llm.", "tool.name", SpanAttributes.TRACELOOP_SPAN_KIND)

_Ids = Tuple[Optional[str], Optional[str]]


def _belongs_in_conversation(attributes: Any) -> bool:
    """Model calls, and the chains, agents and tools around them. Not the app's other spans, such as HTTP and SQL ones,
    nor embedding calls: ingest would add those to the conversation as tool calls and repeated messages."""
    return (
        attributes.get(SpanAttributes.LLM_REQUEST_TYPE) != LLMRequestTypeValues.EMBEDDING.value
        and attributes.get(GEN_AI_OPERATION_NAME) != "embeddings"
        and any(key.startswith(_AI_ATTRIBUTES) for key in attributes)
    )


def _missing_ids(attributes: Any, ids: _Ids) -> Dict[str, str]:
    """The IDs to add. A span that names another conversation or user is not the caller's, so it gets neither."""
    context = {key: value for key, value in zip((CONVERSATION_ID, USER_ID), ids) if value}
    own = {key: attributes[key] for key in (CONVERSATION_ID, USER_ID) if attributes.get(key)}
    if any(context.get(key) != value for key, value in own.items()):
        return {}
    return {key: value for key, value in context.items() if key not in own}


def add_context_ids(processor: SpanProcessor) -> None:
    """Adds the IDs to every AI span `processor` receives from now on."""
    on_start, on_end = processor.on_start, processor.on_end
    # By span ID, because a span ends as a copy of itself, and for as long as the span exists.
    started: Dict[int, _Ids] = {}

    def capturing(span: Span, parent_context: Optional[Context] = None) -> None:
        ids = get_conversation_id(), get_user_id()
        if any(ids):
            key = span.get_span_context().span_id
            started[key] = ids
            weakref.finalize(span, started.pop, key, None).atexit = False
        on_start(span, parent_context)

    def stamping(span: ReadableSpan) -> None:
        ids = started.get(span.get_span_context().span_id)
        attributes = span.attributes or {}
        if ids and _belongs_in_conversation(attributes) and (missing := _missing_ids(attributes, ids)):
            span._attributes = BoundedAttributes(attributes={**attributes, **missing}, immutable=False)
        on_end(span)

    processor.on_start = capturing  # type: ignore[method-assign]
    processor.on_end = stamping  # type: ignore[method-assign]
