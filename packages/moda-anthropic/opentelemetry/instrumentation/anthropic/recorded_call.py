"""The part of an Anthropic call that sends the request, while Moda records the call."""

import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from opentelemetry import context as context_api
from opentelemetry.instrumentation.anthropic.utils import should_send_prompts
from opentelemetry.trace import Span, SpanContext, set_span_in_context
from opentelemetry.trace.status import Status, StatusCode

# Anthropic's SDK (from 1.14.0) starts a span of its own as it sends a request. moda-ai reads
# this key, by the same name, to keep that second span of a recorded call out of its export.
RECORDED_CALL_KEY = "moda_recorded_model_call"


@dataclass
class RecordedCall:
    """What moda-ai reads under `RECORDED_CALL_KEY`."""

    span: Span
    # A task started during the call keeps this context after the call has returned.
    active: bool = True
    # Set by moda-ai: the first native span that starts during the call. Later ones are of other calls.
    native_span: Optional[SpanContext] = None


def end_with_error(span: Span, error: BaseException) -> None:
    if not span.is_recording():
        return
    if should_send_prompts():
        # Without the errors that it contains or that caused it, which can quote request headers.
        stacktrace = ["Traceback (most recent call last):\n", *traceback.format_tb(error.__traceback__)]
        stacktrace += traceback.format_exception_only(type(error), error)
        span.record_exception(error, attributes={"exception.stacktrace": "".join(stacktrace)})
        description = str(error)
    else:
        # An API error can repeat the request, so only its type is recorded.
        description = type(error).__name__
        span.add_event("exception", {"exception.type": description})
    span.set_status(Status(StatusCode.ERROR, description))
    span.end()


@contextmanager
def unrecorded_call() -> Iterator[None]:
    """Keeps the native spans of the requests sent inside, even during a call that is recorded."""
    token = context_api.attach(context_api.set_value(RECORDED_CALL_KEY, None))
    try:
        yield
    finally:
        context_api.detach(token)


@contextmanager
def recorded_call(span: Span) -> Iterator[None]:
    """Marks the requests sent inside as recorded by `span`, and ends `span` if sending fails."""
    span_context = span.get_span_context()
    if not (span.is_recording() and span_context.trace_flags.sampled):
        # Moda does not receive `span`, so it keeps the native one.
        with unrecorded_call():
            yield
        return
    call = RecordedCall(span)
    # `span` is current, so that the native span, and the trace headers sent with the request, are in its trace.
    token = context_api.attach(set_span_in_context(span, context_api.set_value(RECORDED_CALL_KEY, call)))
    try:
        yield
    except BaseException as error:  # a cancelled call is a call too
        # Without a native span, a TypeError means that the SDK refused the arguments: no call was made.
        if not isinstance(error, TypeError) or call.native_span is not None:
            end_with_error(span, error)
        raise
    finally:
        call.active = False
        context_api.detach(token)
