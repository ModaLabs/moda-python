"""Puts the conversation and user set in code (`moda.conversation_id`, `moda.user_id`) on every AI span Moda exports.

The IDs are read when a span starts, in the caller's own context, and written when it ends. Only then is it known
whether it is an AI span, since most instrumentations say so after starting it, and whether it names its own IDs.
"""

import copy
import weakref
from typing import Any, Dict, NamedTuple, Optional, Set, Tuple

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_AGENT_NAME,
    GEN_AI_CONVERSATION_ID,
    GEN_AI_OPERATION_NAME,
)
from opentelemetry.semconv_ai import LLMRequestTypeValues, SpanAttributes

from traceloop.sdk.conversation import get_conversation_id, get_user_id

CONVERSATION_ID = "moda.conversation_id"
USER_ID = "moda.user_id"
_AI_SDK_PREFIX = "ai.telemetry.metadata."
# The other names ingest reads a conversation from.
_OTHER_CONVERSATION_IDS = (
    "openclaw.sessionId", "openclaw.sessionKey", GEN_AI_CONVERSATION_ID, "gen_ai.conversation_id"
)
_AI_ATTRIBUTES = ("gen_ai.", "llm.", "tool.name", SpanAttributes.TRACELOOP_SPAN_KIND)
_BEDROCK_SCOPE = "opentelemetry.instrumentation.bedrock"
_LANGCHAIN_SCOPE = "opentelemetry.instrumentation.langchain"

_Ids = Tuple[Optional[str], Optional[str]]

# Spans whose IDs are complete as they are, by span ID.
_with_own_ids: Set[int] = set()


def keep_own_ids(span: Any) -> None:
    """For a span started in somebody else's context, such as that of whoever collects a background response: it gets
    no IDs but those it is given, also when it is given none. moda-openai calls this."""
    if not isinstance(span, Span):  # it is not recorded
        return
    key = span.get_span_context().span_id
    if key not in _with_own_ids:
        _with_own_ids.add(key)
        weakref.finalize(span, _with_own_ids.discard, key).atexit = False


def _scope(span: ReadableSpan) -> str:
    return span.instrumentation_scope.name if span.instrumentation_scope else ""


def _belongs_in_conversation(span: ReadableSpan) -> bool:
    """Model calls, and the chains, agents and tools around them. Not the app's other spans, such as HTTP and SQL ones,
    nor embedding calls: ingest would add those to the conversation as tool calls and repeated messages."""
    attributes = span.attributes or {}
    return (
        attributes.get(SpanAttributes.LLM_REQUEST_TYPE) != LLMRequestTypeValues.EMBEDDING.value
        and attributes.get(GEN_AI_OPERATION_NAME) != "embeddings"
        # Bedrock's instrumentation fails before it sets an attribute when metrics are off.
        # Every span inside an agent has the agent's name.
        and (
            _scope(span) == _BEDROCK_SCOPE
            or any(key.startswith(_AI_ATTRIBUTES) and key != GEN_AI_AGENT_NAME for key in attributes)
        )
    )


def _missing_ids(span: ReadableSpan, ids: _Ids) -> Dict[str, str]:
    """The IDs to add. A span that names another conversation or user is not the caller's, so it gets neither."""
    attributes = span.attributes or {}
    context = {key: value for key, value in zip((CONVERSATION_ID, USER_ID), ids) if value}
    own = {key: attributes.get(key) or attributes.get(_AI_SDK_PREFIX + key) for key in (CONVERSATION_ID, USER_ID)}
    if any(value and context.get(key) != value for key, value in own.items()):
        return {}
    # LangChain's is the `thread_id` of LangGraph, and only on the outer spans of a run: it would split the run in two.
    if not own[CONVERSATION_ID] and _scope(span) != _LANGCHAIN_SCOPE:
        stated = next((attributes[key] for key in _OTHER_CONVERSATION_IDS if attributes.get(key)), None)
        if stated and stated != context.get(CONVERSATION_ID):
            return {}
    return {key: value for key, value in context.items() if not attributes.get(key)}


class _Stamp(NamedTuple):
    """What a stamped copy was made of."""

    original: ReadableSpan
    ids: Dict[str, str]
    before: Dict[str, Any]


def _with_ids(span: ReadableSpan, ids: Dict[str, str]) -> ReadableSpan:
    """A copy, because other processors get the same span, and may send it to another backend.

    It can have more attributes than the limit until `settle`: a callback has to see all of them to redact them.
    """
    stamped: Any = copy.copy(span)
    original: Any = span._attributes
    attributes = BoundedAttributes(
        attributes=dict(original), immutable=False, max_value_len=getattr(original, "max_value_len", None)
    )
    attributes.dropped = getattr(original, "dropped", 0)
    for key, value in ids.items():
        attributes[key] = value
    stamped._attributes = attributes
    stamped._moda_stamp = _Stamp(span, ids, dict(attributes))
    return stamped  # type: ignore[no-any-return]


def _apply_edits(span: ReadableSpan, stamp: _Stamp) -> None:
    """What a callback changed on the copy, such as a redacted prompt, also changes for the processors after this one.
    The IDs do not go on the original, redacted or not."""
    for field, value in vars(span).items():
        # Moda's copy can have another parent (native_spans.py).
        if field not in ("_attributes", "_parent", "_moda_stamp") and value is not vars(stamp.original).get(field):
            setattr(stamp.original, field, value)
    before = stamp.before
    after: Any = span._attributes or {}
    original: Any = stamp.original._attributes
    for key in {*before, *after} - set(stamp.ids):
        if key not in after:
            original.pop(key, None)
        elif key not in before or after[key] != before[key]:
            original[key] = after[key]


def settle(span: ReadableSpan) -> None:
    """Ends the editing of a span: applies the edits to the original, and the limit on attributes to Moda's copy."""
    stamp: Optional[_Stamp] = vars(span).pop("_moda_stamp", None)
    if stamp is None:
        return
    _apply_edits(span, stamp)
    attributes: Any = span._attributes or {}
    limit = getattr(stamp.original._attributes, "maxlen", None)
    if limit is None or len(attributes) <= limit:
        return
    bounded = BoundedAttributes(maxlen=limit, immutable=False)
    bounded.dropped = getattr(attributes, "dropped", 0)
    # The last ones in stay.
    for key in sorted(attributes, key=lambda key: key in stamp.ids):
        bounded[key] = attributes[key]
    span._attributes = bounded


def add_context_ids(processor: SpanProcessor) -> None:
    """Adds the IDs to every AI span `processor` receives from now on.

    Moda's own processor calls `settle` before it exports. One of the app may edit the span and export it in one go,
    so there the IDs can exceed the limit on attributes. Dropping two could hide what it redacts.
    """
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
        key = span.get_span_context().span_id
        ids = None if key in _with_own_ids else started.get(key)
        missing = _missing_ids(span, ids) if ids and _belongs_in_conversation(span) else {}
        if not missing:
            on_end(span)
            return
        stamped = _with_ids(span, missing)
        try:
            on_end(stamped)
        finally:
            settle(stamped)

    processor.on_start = capturing  # type: ignore[method-assign]
    processor.on_end = stamping  # type: ignore[method-assign]
