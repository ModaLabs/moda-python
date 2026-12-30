"""Context managers for Moda SDK.

This module provides context managers for setting conversation and user
context that will be automatically applied to all LLM calls within the
context block.
"""

import functools
from contextlib import contextmanager
from contextvars import copy_context
from time import time_ns
from typing import Any, Callable, Generator, Optional, TypeVar

from opentelemetry.context import attach, detach, get_current
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import INVALID_SPAN, get_current_span, set_span_in_context

from traceloop.sdk.conversation import (
    _set_conversation_id,
    _set_user_id,
    get_conversation_id,
    get_user_id,
)

T = TypeVar("T")


@contextmanager
def set_conversation_id(conversation_id: str) -> Generator[None, None, None]:
    """Context manager for explicitly setting a conversation ID.

    Use this when you want to override the automatic conversation ID
    computation with an explicit ID.

    Example:
        with moda.set_conversation_id("my-custom-conversation-123"):
            client.chat.completions.create(...)
            # All calls here will use "my-custom-conversation-123"

    Args:
        conversation_id: The conversation ID to use within this context.

    Yields:
        None
    """
    previous = get_conversation_id()
    try:
        _set_conversation_id(conversation_id)
        yield
    finally:
        _set_conversation_id(previous)


@contextmanager
def set_user_id(user_id: str) -> Generator[None, None, None]:
    """Context manager for setting the user ID.

    Use this to associate LLM calls with a specific user for analytics
    and attribution.

    Example:
        with moda.set_user_id("user-456"):
            client.chat.completions.create(...)
            # All calls here will be attributed to "user-456"

    Args:
        user_id: The user ID to associate with calls in this context.

    Yields:
        None
    """
    previous = get_user_id()
    try:
        _set_user_id(user_id)
        yield
    finally:
        _set_user_id(previous)


def set_conversation_id_value(conversation_id: Optional[str]) -> None:
    """Set the conversation ID without using a context manager.

    This is useful when you want to set a conversation ID that persists
    across multiple operations without nesting.

    Args:
        conversation_id: The conversation ID to set, or None to clear.
    """
    _set_conversation_id(conversation_id)


def set_user_id_value(user_id: Optional[str]) -> None:
    """Set the user ID without using a context manager.

    This is useful when you want to set a user ID that persists
    across multiple operations without nesting.

    Args:
        user_id: The user ID to set, or None to clear.
    """
    _set_user_id(user_id)


def propagate_context(function: Callable[..., T]) -> Callable[..., T]:
    """Wrap a function so that it runs with the conversation and user set now.

    A new thread starts without them. Wrap what you hand to one:

        threading.Thread(target=moda.propagate_context(work)).start()
        executor.submit(moda.propagate_context(work), item)
        executor.map(moda.propagate_context(work), items)

    asyncio tasks, `asyncio.to_thread` and LangChain's `batch()` need no help.
    `loop.run_in_executor` does.

    Wrap for each request, not once at import: the wrapper keeps the context
    it was made in. IDs that the function sets stay in that call.

    Args:
        function: The function to run in another thread. Not an async one.

    Returns:
        A function with the same arguments and result.
    """
    context = copy_context()
    wrapped_at = time_ns()

    @functools.wraps(function)
    def run(*args: Any, **kwargs: Any) -> T:
        # The OpenTelemetry context this thread has, such as that of the span the work was handed over in.
        current = get_current()

        def call() -> T:
            otel_context = current or get_current()  # or the one the function was wrapped in
            span = get_current_span(otel_context)
            ended_at = span.end_time if isinstance(span, ReadableSpan) else None
            # The span the work was handed over in can end before it starts. One that ended earlier is a leftover.
            if ended_at and (not current or ended_at <= wrapped_at):
                otel_context = set_span_in_context(INVALID_SPAN, otel_context)
            token = attach(otel_context)
            try:
                return function(*args, **kwargs)
            finally:
                detach(token)

        # A context runs one call at a time, so each call gets a copy.
        return context.copy().run(call)

    return run
