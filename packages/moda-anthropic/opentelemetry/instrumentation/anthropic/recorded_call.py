"""The part of an Anthropic call that sends the request, while Moda records the call."""

from contextlib import contextmanager
from typing import Iterator

from opentelemetry import context as context_api
from opentelemetry.trace import Span
from opentelemetry.trace.status import Status, StatusCode

# Anthropic's SDK (from 1.14.0) starts a span of its own as it sends a request. moda-ai reads
# this key, by the same name, to keep that second span of a recorded call out of its export.
RECORDED_CALL_KEY = "moda_recorded_model_call"


def end_with_error(span: Span, error: BaseException) -> None:
    if span.is_recording():
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, str(error)))
        span.end()


@contextmanager
def recorded_call(span: Span) -> Iterator[None]:
    """Marks the requests sent inside as recorded by `span`, and ends `span` if sending fails."""
    token = context_api.attach(context_api.set_value(RECORDED_CALL_KEY, True))
    try:
        yield
    except TypeError:
        # The SDK refused the arguments or found no credentials: no request was made.
        raise
    except BaseException as error:  # a cancelled call is a call too
        end_with_error(span, error)
        raise
    finally:
        context_api.detach(token)
