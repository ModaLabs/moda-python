"""Experiment exposures for the current conversation scope.

An exposure is one experiment decision written on a trace. `moda.decide` and
the helpers built on it record each decision here, and every span started in
the same scope afterwards carries all of them in one attribute:

    moda.exposures = '[{"key":"support-agent","option":"v2","unit":"user",...}]'

The format is the experiments wire contract's full form: a JSON array, one
object per experiment key, a later decision for a key replacing the earlier
one. Ingest turns it into one row per decision.

Decisions live in a context variable, next to the conversation and user IDs in
`traceloop.sdk.conversation`, so each thread and each asyncio task has its
own, and a task started later inherits a copy. A context can outlive a request
(a server thread handles one request after another), so every decision also
remembers what it belongs to, and is written only on spans that belong to the
same thing:

- the conversation it was made for, when there is one;
- otherwise the user it was made for;
- or, when the span has no conversation or user to compare with, or the
  decision has neither, the trace it was made in.

Sharing a trace never overrides a known mismatch: a batch job that handles
several conversations under one trace keeps each one's decisions apart.

A decision made with none of the three cannot be attached to anything. It is
not written, and the SDK says so once per experiment.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from opentelemetry import trace

from traceloop.sdk.conversation import get_conversation_id, get_user_id

logger = logging.getLogger("moda.experiments")

EXPOSURES_ATTRIBUTE = "moda.exposures"
PROMPT_KEY_ATTRIBUTE = "moda.prompt_key"
PROMPT_VERSION_ID_ATTRIBUTE = "moda.prompt_version_id"

#: Ingest keeps the first 20 exposures on a span. Beyond that the oldest
#: decision in the scope is dropped: it has already been sent on earlier spans.
MAX_EXPOSURES = 20

#: Ingest's limit on the length of the attribute. Oldest decisions go first.
MAX_EXPOSURES_CHARS = 65536

_warned_unattached: Set[str] = set()


class _Entry:
    """One decision, with what it belongs to."""

    __slots__ = ("payload", "conversation_id", "user_id", "trace_id")

    def __init__(
        self,
        payload: Any,
        conversation_id: Optional[str],
        user_id: Optional[str],
        trace_id: Optional[int],
    ) -> None:
        self.payload = payload
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.trace_id = trace_id

    def belongs(self, conversation_id: Optional[str], user_id: Optional[str], trace_id: Optional[int]) -> bool:
        # Who the decision was made for comes first. The trace only answers
        # when there is nobody to compare: it must never put one
        # conversation's decision on another conversation's span.
        if self.conversation_id is not None:
            if conversation_id is not None:
                return self.conversation_id == conversation_id
        elif self.user_id is not None and user_id is not None:
            return self.user_id == user_id
        return self.trace_id is not None and self.trace_id == trace_id


class _Scope:
    """An immutable snapshot of the decisions made in one context."""

    __slots__ = ("entries", "prompt", "_encoded")

    def __init__(self, entries: Dict[str, _Entry], prompt: Optional[_Entry] = None) -> None:
        self.entries = entries
        self.prompt = prompt
        # The attribute value for the last (conversation, user, trace) asked
        # for, so it is encoded once per trace and not once per span.
        self._encoded: Optional[Tuple[Tuple[Optional[str], Optional[str], Optional[int]], Optional[str]]] = None

    def matching(self, where: Tuple[Optional[str], Optional[str], Optional[int]]) -> List[Dict[str, Any]]:
        return [entry.payload for entry in self.entries.values() if entry.belongs(*where)]

    def encoded(self, where: Tuple[Optional[str], Optional[str], Optional[int]]) -> Optional[str]:
        cached = self._encoded
        if cached is not None and cached[0] == where:
            return cached[1]
        exposures = self.matching(where)
        value: Optional[str] = None
        while exposures:
            # ASCII-only output, so an ID holding a lone surrogate cannot
            # break the span exporter.
            value = json.dumps(exposures, separators=(",", ":"))
            if len(value) <= MAX_EXPOSURES_CHARS:
                break
            value = None
            del exposures[0]
        self._encoded = (where, value)
        return value


_scope_var: ContextVar[Optional[_Scope]] = ContextVar("moda_exposures", default=None)


def _trace_id(span: Any = None) -> Optional[int]:
    try:
        context = (span if span is not None else trace.get_current_span()).get_span_context()
        return context.trace_id if context.is_valid else None
    except Exception:
        return None


def _here(span: Any = None) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    return get_conversation_id(), get_user_id(), _trace_id(span)


def _owner(span: Any) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """Who a span belongs to.

    What the span itself says comes first: its own `moda.conversation_id` and
    `moda.user_id`. A span can be started for somebody other than the context
    names, and the context may have moved on to another conversation since.
    """
    conversation_id, user_id, trace_id = _here(span)
    try:
        attributes = span.attributes or {}
        own_conversation = attributes.get("moda.conversation_id")
        if isinstance(own_conversation, str) and own_conversation:
            conversation_id = own_conversation
        own_user = attributes.get("moda.user_id")
        if isinstance(own_user, str) and own_user:
            user_id = own_user
    except Exception:
        pass
    return conversation_id, user_id, trace_id


def _entry(payload: Any, conversation_id: Optional[str], user_id: Optional[str], key: str) -> Optional[_Entry]:
    """An entry for a decision made now, or None when it belongs to nothing."""
    entry = _Entry(
        payload,
        conversation_id if conversation_id else get_conversation_id(),
        user_id if user_id else get_user_id(),
        _trace_id(),
    )
    if entry.conversation_id is None and entry.user_id is None and entry.trace_id is None:
        if key not in _warned_unattached and len(_warned_unattached) < 1000:
            _warned_unattached.add(key)
            logger.warning(
                "Moda experiments: the decision for %r was made with no conversation or user set and outside any "
                "span, so it cannot be written on a trace. Set moda.conversation_id or moda.user_id before deciding.",
                key,
            )
        return None
    return entry


def record_exposure(
    exposure: Mapping[str, Any],
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> None:
    """Add one decision to the current scope and to the current span.

    `exposure` is an exposure object as the wire contract defines it; `key` is
    required. `conversation_id` and `user_id` say what the decision was made
    for when that is not what the context holds. A decision for a key already
    in the scope replaces it. Never raises.
    """
    try:
        key = exposure.get("key")
        if not isinstance(key, str) or not key:
            return
        entry = _entry(dict(exposure), conversation_id, user_id, key)
        if entry is None:
            return
        scope = _scope_var.get()
        entries = dict(scope.entries) if scope is not None else {}
        entries.pop(key, None)
        entries[key] = entry
        while len(entries) > MAX_EXPOSURES:
            del entries[next(iter(entries))]
        scope = _Scope(entries, scope.prompt if scope is not None else None)
        _scope_var.set(scope)
        # The span that is open right now started before the decision, so the
        # span processor did not see it.
        span = trace.get_current_span()
        if span.is_recording():
            value = scope.encoded(_owner(span))
            if value:
                span.set_attribute(EXPOSURES_ATTRIBUTE, value)
    except Exception:
        pass


def exposures_attribute() -> Optional[str]:
    """The value of `moda.exposures` for a span started now, or None."""
    try:
        scope = _scope_var.get()
        return scope.encoded(_here()) if scope is not None else None
    except Exception:
        return None


def stamp_exposures(span: Any, encoded: Optional[str] = None) -> None:
    """Write the current scope's decisions on `span`. Never raises.

    Pass `encoded` (an earlier `exposures_attribute()`) to stamp the decisions
    captured at another moment, for a span that is created after the request
    it describes.
    """
    try:
        if encoded is None:
            scope = _scope_var.get()
            if scope is None:
                return
            # A span started with its own conversation or user belongs to
            # them, whatever the context holds.
            encoded = scope.encoded(_owner(span))
        if encoded:
            span.set_attribute(EXPOSURES_ATTRIBUTE, encoded)
    except Exception:
        pass


def record_prompt_version(
    prompt_key: str,
    version_id: str,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> None:
    """Attribute the model calls that follow in this scope to a prompt version.

    Used by `moda.prompt`. The latest call wins, as with `Moda.set_prompt`.
    Never raises.
    """
    try:
        entry = _entry((str(prompt_key), str(version_id)), conversation_id, user_id, str(prompt_key))
        if entry is None:
            return
        scope = _scope_var.get()
        _scope_var.set(_Scope(scope.entries if scope is not None else {}, entry))
    except Exception:
        pass


def stamp_prompt_version(span: Any) -> None:
    """Write the scope's prompt version on a model-call span. Never raises."""
    try:
        scope = _scope_var.get()
        if scope is None or scope.prompt is None or not scope.prompt.belongs(*_owner(span)):
            return
        span.set_attribute(PROMPT_KEY_ATTRIBUTE, scope.prompt.payload[0])
        span.set_attribute(PROMPT_VERSION_ID_ATTRIBUTE, scope.prompt.payload[1])
    except Exception:
        pass


def prompt_version_attributes() -> Optional[Tuple[str, str]]:
    """The prompt key and version ID a model call made now is attributed to, or None.

    For a span that is created after the request it describes: capture this
    with the request, and write the pair as `moda.prompt_key` and
    `moda.prompt_version_id` when the span exists. Never raises.
    """
    try:
        scope = _scope_var.get()
        if scope is None or scope.prompt is None or not scope.prompt.belongs(*_here()):
            return None
        return scope.prompt.payload[0], scope.prompt.payload[1]
    except Exception:
        return None


def get_exposures() -> List[Dict[str, Any]]:
    """The decisions a span started now would carry, oldest first."""
    scope = _scope_var.get()
    return [dict(exposure) for exposure in scope.matching(_here())] if scope is not None else []


def clear_exposures() -> None:
    """Forget the decisions in the current scope."""
    _scope_var.set(None)
