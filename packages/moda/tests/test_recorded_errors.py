"""A span records an error without the ones that caused it or that it groups, which can quote request headers."""

import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import openai
import pytest
from moda.experiments._options import _running
from opentelemetry import trace
from traceloop.sdk.decorators import task
from traceloop.sdk.openclaw import trace_openclaw_operation

SECRET = "FAKE-CREDENTIAL"
HELLO = [{"role": "user", "content": "Hi"}]
CALLS = {
    "chat": lambda client: client.chat.completions.create(model="m", messages=HELLO),
    "completions": lambda client: client.completions.create(model="m", prompt="Hi"),
    "embeddings": lambda client: client.embeddings.create(model="m", input="Hi"),
    "responses": lambda client: client.responses.create(model="m", input="Hi"),
    "anthropic": lambda client: client.messages.create(model="m", max_tokens=1, messages=HELLO),
}


@pytest.fixture(scope="module")
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def only_stack_trace(exporter):
    (span,) = exporter.get_finished_spans()
    assert SECRET not in span.to_json()
    return span.events[0].attributes["exception.stacktrace"].splitlines()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("name", CALLS)
async def test_failed_call(url, exporter, name, is_async):
    if name == "anthropic":
        pytest.importorskip("anthropic.resources.beta.messages", reason="too old for moda-anthropic")
    library = anthropic if name == "anthropic" else openai
    client_class = getattr(library, ("Async" if is_async else "") + ("Anthropic" if name == "anthropic" else "OpenAI"))
    # HTTP does not allow a line break in a header.
    headers = {"X-Custom": SECRET + "\n"}
    client = client_class(api_key="test", base_url=url, default_headers=headers, max_retries=0)

    with pytest.raises(library.APIConnectionError) as raised:
        result = CALLS[name](client)
        await result if is_async else result

    assert SECRET in str(raised.value.__cause__)
    stack_trace = only_stack_trace(exporter)
    assert stack_trace[0] == "Traceback (most recent call last):"
    assert "APIConnectionError: Connection" in stack_trace[-1]


@pytest.mark.parametrize("related", ["cause", "member"])
@pytest.mark.parametrize("wrapper", [
    task(name="failing"),
    trace_openclaw_operation("failing"),
    lambda run: _running(trace.get_tracer("test").start_span("option"))(run),
], ids=["task", "openclaw", "option"])
def test_failed_function(exporter, wrapper, related):
    if related == "member" and sys.version_info < (3, 11):
        pytest.skip("no exception groups")

    def failing():
        if related == "member":
            raise ExceptionGroup("Failed", [ValueError(SECRET)])  # noqa: F821
        raise RuntimeError("Failed") from ValueError(SECRET)

    with pytest.raises(Exception, match="Failed"):
        wrapper(failing)()
    assert "Failed" in only_stack_trace(exporter)[-1]
