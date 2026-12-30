import os

from opentelemetry import context as context_api


def content_is_on() -> bool:
    """Whether `TRACELOOP_TRACE_CONTENT` allows content for every request."""
    return (os.getenv("TRACELOOP_TRACE_CONTENT") or "true").lower() == "true"


def should_send_content() -> bool:
    """Whether prompts, replies, tool data and error messages may be sent.

    The same switch as Moda's other instrumentations: `TRACELOOP_TRACE_CONTENT`,
    which an association on the content allowlist can turn back on for a request.
    """
    return content_is_on() or bool(context_api.get_value("override_enable_content_tracing"))
