"""Moda exports one complete span per Anthropic call, whichever SDK version is installed.

From 1.14.0 the Anthropic SDK also traces its own calls. The lockfile has an older version; the
`anthropic-versions` job in .github/workflows/test.yml runs this file against newer ones too.
"""

import asyncio
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import httpx
import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.anthropic.recorded_call import recorded_call
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traceloop.sdk import Moda

NATIVE_SCOPE = "com.anthropic.sdk.python"
SDK_TRACES_ITSELF = importlib.util.find_spec("anthropic._tracing") is not None
MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 2},
}
EVENTS = [
    {"type": "message_start", "message": {
        **MESSAGE, "content": [], "stop_reason": None, "usage": {"input_tokens": 3, "output_tokens": 0}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 2}},
    {"type": "message_stop"},
]
# Clients this old pass httpx an argument that newer httpx versions removed, unless they are given a client.
NEEDS_HTTP_CLIENT = tuple(map(int, anthropic.__version__.split(".")[:2])) < (0, 40)
PARAMS = {"model": "claude-test", "max_tokens": 5, "messages": [{"role": "user", "content": "Say hello"}]}


class FakeAnthropic(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        status, content_type, body = 200, "application/json", json.dumps(MESSAGE)
        if request["model"] == "fails":
            status = 529
            body = json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
        elif request.get("stream"):
            content_type = "text/event-stream"
            body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in EVENTS)
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture(scope="module")
def client_options():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAnthropic)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"api_key": "test", "base_url": f"http://127.0.0.1:{server.server_port}", "max_retries": 0}
    server.shutdown()
    server.server_close()


@pytest.fixture
def client(client_options):
    http = {"http_client": httpx.Client()} if NEEDS_HTTP_CLIENT else {}
    return anthropic.Anthropic(**client_options, **http)


@pytest.fixture
def async_client(client_options):
    http = {"http_client": httpx.AsyncClient()} if NEEDS_HTTP_CLIENT else {}
    return anthropic.AsyncAnthropic(**client_options, **http)


def assert_one_complete_span(exporter, output="Hello"):
    (span,) = exporter.get_finished_spans()
    assert span.name == "anthropic.chat"
    assert span.attributes["moda.conversation_id"]
    assert span.attributes["gen_ai.prompt.0.content"] == "Say hello"
    if output is not None:
        assert span.attributes["gen_ai.completion.0.content"] == output
        assert span.attributes["gen_ai.usage.output_tokens"] == 2


def resource(client, path):
    """`path` on the client, or a skip on an SDK version that does not have it."""
    for name in path.split("."):
        if not hasattr(client, name):
            pytest.skip(f"anthropic {anthropic.__version__} has no {path}")
        client = getattr(client, name)
    return client


@pytest.mark.parametrize("path", ["messages.create", "messages.parse", "beta.messages.create", "beta.messages.parse"])
def test_call(exporter, client, async_client, path):
    resource(client, path)(**PARAMS)
    assert_one_complete_span(exporter)
    exporter.clear()

    async def call():
        await resource(async_client, path)(**PARAMS)

    asyncio.run(call())
    assert_one_complete_span(exporter)


def test_streamed_call(exporter, client, async_client):
    assert len(list(client.messages.create(**PARAMS, stream=True))) == len(EVENTS)
    assert_one_complete_span(exporter)
    exporter.clear()

    with client.messages.create(**PARAMS, stream=True) as stream:
        assert len(list(stream)) == len(EVENTS)
    assert_one_complete_span(exporter)
    exporter.clear()

    async def call():
        async with await async_client.messages.create(**PARAMS, stream=True) as stream:
            assert len([event async for event in stream]) == len(EVENTS)

    asyncio.run(call())
    assert_one_complete_span(exporter)


@pytest.mark.parametrize("path", ["messages.stream", "beta.messages.stream"])
def test_stream_helper(exporter, client, async_client, path):
    with resource(client, path)(**PARAMS) as stream:
        assert stream.get_final_text() == "Hello"
    assert_one_complete_span(exporter)
    exporter.clear()

    async def call():
        async with resource(async_client, path)(**PARAMS) as stream:
            assert await stream.get_final_text() == "Hello"

    asyncio.run(call())
    assert_one_complete_span(exporter)


def test_stream_the_caller_stops_reading(exporter, client):
    def read_one_delta():
        for event in client.messages.create(**PARAMS, stream=True):
            if event.type == "content_block_delta":
                break

    read_one_delta()
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.completion.0.content"] == "Hello"
    exporter.clear()

    with client.messages.stream(**PARAMS):
        pass
    assert_one_complete_span(exporter, output=None)


def test_failed_call(exporter, client, async_client):
    params = {**PARAMS, "model": "fails"}
    with pytest.raises(anthropic.APIStatusError):
        client.messages.create(**params)
    assert_one_complete_span(exporter, output=None)
    assert not exporter.get_finished_spans()[0].status.is_ok
    exporter.clear()

    with pytest.raises(anthropic.APIStatusError):
        with client.messages.stream(**params):
            pass
    assert_one_complete_span(exporter, output=None)
    exporter.clear()

    with pytest.raises(anthropic.APIStatusError):
        asyncio.run(async_client.messages.create(**params))
    assert_one_complete_span(exporter, output=None)


def test_the_apps_own_exporter_keeps_the_native_span(exporter, client):
    own = InMemorySpanExporter()
    processor = SimpleSpanProcessor(own)
    trace.get_tracer_provider().add_span_processor(processor)
    try:
        client.messages.create(**PARAMS)
        list(client.messages.create(**PARAMS, stream=True))
    finally:
        processor.shutdown()
    native = [span for span in own.get_finished_spans() if span.instrumentation_scope.name == NATIVE_SCOPE]
    assert len(native) == (2 if SDK_TRACES_ITSELF else 0)
    assert all(span.attributes["gen_ai.usage.output_tokens"] == 2 for span in native)
    assert len(exporter.get_finished_spans()) == 2


def test_only_the_native_span_of_a_recorded_call_is_skipped():
    """Without a new Anthropic SDK: the span it starts, inside and outside a call Moda records."""
    moda, own = InMemorySpanExporter(), InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(Moda.get_default_span_processor(disable_batch=True, exporter=moda))
    provider.add_span_processor(SimpleSpanProcessor(own))
    recorded = provider.get_tracer("moda").start_span("anthropic.chat")

    with recorded_call(recorded):
        for scope in (NATIVE_SCOPE, f"{NATIVE_SCOPE}.bedrock", "app"):
            provider.get_tracer(scope).start_span("anthropic.messages.create").end()
        provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.files.list").end()
        still_open = provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create")
    still_open.end()  # as the native span of a stream does
    recorded.end()
    provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create").end()

    def names(exporter):
        return [(span.instrumentation_scope.name, span.name) for span in exporter.get_finished_spans()]

    assert names(moda) == [
        ("app", "anthropic.messages.create"),
        (NATIVE_SCOPE, "anthropic.files.list"),
        ("moda", "anthropic.chat"),
        (NATIVE_SCOPE, "anthropic.messages.create"),
    ]
    assert len(names(own)) == 7
