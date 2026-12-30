"""Moda exports one complete span per Anthropic call, whichever SDK version is installed.

From 1.14.0 the Anthropic SDK also traces its own calls. The lockfile has an older version; the
`anthropic-versions` job in .github/workflows/test.yml runs this file against newer ones too.
"""

import asyncio
import gc
import gzip
import importlib
import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import anthropic
import httpx
import pydantic
import pytest
from opentelemetry import trace
from opentelemetry.context import attach, detach, set_value
from opentelemetry.instrumentation.anthropic import streaming
from opentelemetry.instrumentation.anthropic.config import Config
from opentelemetry.instrumentation.anthropic.recorded_call import RECORDED_CALL_KEY, RecordedCall, recorded_call
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
from opentelemetry.trace import StatusCode
from traceloop.sdk import Moda
from traceloop.sdk.tracing.native_spans import NativeDuplicates
from traceloop.sdk.tracing.tracing import get_default_span_processor

NATIVE_SCOPE = "com.anthropic.sdk.python"
SDK_TRACES_ITSELF = importlib.util.find_spec("anthropic._tracing") is not None
MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 2},
}
EVENTS = [
    {"type": "message_start", "message": {
        **MESSAGE, "content": [], "stop_reason": None, "usage": {"input_tokens": 3, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 2}},
    {"type": "message_stop"},
]
# Some versions use httpx2, and only the newest wrap its errors.
HTTPX = importlib.import_module("httpx2" if importlib.util.find_spec("httpx2") else "httpx")
READ_ERRORS = (httpx.HTTPError, HTTPX.HTTPError, anthropic.APIConnectionError)
# Clients this old pass httpx an argument that newer httpx versions removed, unless they are given a client.
NEEDS_HTTP_CLIENT = tuple(map(int, anthropic.__version__.split(".")[:2])) < (0, 40)
FINAL_USAGE = {"input_tokens": 30, "output_tokens": 2, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 10}
USAGE_EVENTS = [*EVENTS[:4], {**EVENTS[4], "usage": FINAL_USAGE}, EVENTS[5]]
CUT_EVENTS = EVENTS[:4]
ITERATION = {"cache_read_input_tokens": 2, "cache_creation_input_tokens": 1, "output_tokens": 4}
# Two samplings and a compaction, which the top-level counts leave out.
ITERATIONS_USAGE = {"input_tokens": 10, "output_tokens": 4, "iterations": [
    {"type": "message", "input_tokens": 10, **ITERATION},
    {"type": "compaction", "input_tokens": 50, **ITERATION},
    {"type": "message", "input_tokens": 20, **ITERATION},
]}
ITERATIONS_EVENTS = [
    {**EVENTS[0], "message": {**EVENTS[0]["message"], "usage": {
        **ITERATIONS_USAGE, "iterations": ITERATIONS_USAGE["iterations"][:1]}}},
    *EVENTS[1:4], {**EVENTS[4], "usage": ITERATIONS_USAGE}, EVENTS[5],
]
# The final delta may leave the iterations out, and then those of message_start stand.
START_ITERATIONS_EVENTS = [
    {**EVENTS[0], "message": {**EVENTS[0]["message"], "usage": ITERATIONS_USAGE}}, *EVENTS[1:],
]
TOOL_EVENTS = [
    EVENTS[0],
    {"type": "content_block_start", "index": 0,
     "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"que'}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": 'ry": 1}'}},
    *EVENTS[3:],
]
PARAMS = {"model": "claude-test", "max_tokens": 5, "messages": [{"role": "user", "content": "Say hello"}]}


class FakeAnthropic(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        status, content_type, body = 200, "application/json", json.dumps(MESSAGE)
        if request["model"] == "fails":
            status = 529
            body = json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "busy: Say hello"}})
        elif request.get("stream"):
            content_type = "text/event-stream"
            events = {"tool": TOOL_EVENTS, "usage": USAGE_EVENTS, "cut": CUT_EVENTS,
                      "iterations": ITERATIONS_EVENTS,
                      "start iterations": START_ITERATIONS_EVENTS}.get(request["model"], EVENTS)
            body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        body = body.encode()
        if request["model"] in ("gzip", "bad gzip"):
            body = gzip.compress(body) if request["model"] == "gzip" else b"not gzip"
        self.send_response(status)
        self.send_header("content-type", content_type)
        if "gzip" in request["model"]:
            self.send_header("content-encoding", "gzip")
        stalls = request["model"] == "stalls"
        # A body shorter than its content-length is a connection that broke.
        self.send_header("content-length", str(len(body) + (request["model"] == "breaks")))
        self.end_headers()
        if request["model"] == "slow":
            self.wfile.flush()
            time.sleep(0.5)
        self.wfile.write(body[:body.index(b"event: message_delta") if stalls else None])
        if stalls:
            self.wfile.flush()
            time.sleep(1)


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


@pytest.mark.parametrize("enrich", [True, False])
def test_stream_token_totals_are_the_final_ones(exporter, client, monkeypatch, enrich):
    monkeypatch.setattr(Config, "enrich_token_usage", enrich)
    for model, input_tokens in (("claude-test", 3), ("usage", 60)):
        exporter.clear()
        list(client.messages.create(**{**PARAMS, "model": model}, stream=True))
        (span,) = exporter.get_finished_spans()
        assert span.attributes["gen_ai.usage.input_tokens"] == input_tokens
        assert span.attributes["gen_ai.usage.output_tokens"] == 2
    assert span.attributes["gen_ai.usage.cache_read_input_tokens"] == 20
    assert span.attributes["gen_ai.usage.cache_creation_input_tokens"] == 10


def test_cache_tokens_of_a_call(exporter, client, monkeypatch):
    monkeypatch.setitem(MESSAGE, "usage", FINAL_USAGE)
    client.messages.create(**PARAMS)
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.usage.cache_read_input_tokens"] == 20
    assert span.attributes["gen_ai.usage.cache_creation_input_tokens"] == 10


def test_stream_that_is_cut_off(exporter, client, async_client):
    params = {**PARAMS, "model": "cut"}
    assert len(list(client.messages.create(**params, stream=True))) == len(CUT_EVENTS)

    async def call():
        async for _ in await async_client.messages.create(**params, stream=True):
            pass

    asyncio.run(call())
    spans = exporter.get_finished_spans()
    assert [span.status.status_code for span in spans] == [StatusCode.ERROR] * 2
    assert all(span.attributes["gen_ai.completion.0.content"] == "Hello" for span in spans)


def test_stream_from_a_raw_response(exporter, client, async_client):
    assert len(list(client.messages.with_raw_response.create(**PARAMS, stream=True).parse())) == len(EVENTS)
    assert_one_complete_span(exporter)
    exporter.clear()

    with client.messages.with_streaming_response.create(**PARAMS, stream=True) as response:
        stream = response.parse()
        assert response.parse() is stream
        assert len(list(stream)) == len(EVENTS)
    assert_one_complete_span(exporter)
    exporter.clear()

    with client.messages.with_streaming_response.create(**PARAMS, stream=True) as response:
        assert "event: message_stop" in list(response.iter_lines())
    assert_one_complete_span(exporter, output=None)
    exporter.clear()

    async def call():
        async with async_client.messages.with_streaming_response.create(**PARAMS, stream=True) as response:
            assert len([event async for event in await response.parse()]) == len(EVENTS)

    asyncio.run(call())
    assert_one_complete_span(exporter)


def test_streaming_response_without_a_stream(exporter, client, async_client):
    with client.messages.with_streaming_response.create(**PARAMS) as response:
        assert response.parse().content[0].text == "Hello"
    assert_one_complete_span(exporter)
    exporter.clear()

    async def call():
        async with async_client.messages.with_streaming_response.create(**PARAMS) as response:
            assert (await response.parse()).content[0].text == "Hello"

    asyncio.run(call())
    assert_one_complete_span(exporter)


def test_streaming_response_is_left_for_the_caller_to_read(exporter, client, async_client):
    params = {**PARAMS, "model": "slow"}
    with client.messages.with_streaming_response.create(**params) as response:
        assert not response.http_response.is_closed
        assert not exporter.get_finished_spans()
        assert b"".join(response.iter_bytes()) == json.dumps(MESSAGE).encode()
    assert_one_complete_span(exporter)
    exporter.clear()

    async def call(read):
        async with async_client.messages.with_streaming_response.create(**params) as response:
            assert not response.http_response.is_closed
            assert not exporter.get_finished_spans()
            if read:
                assert (await response.json())["id"] == "msg_1"

    asyncio.run(call(read=True))
    assert_one_complete_span(exporter)
    exporter.clear()
    asyncio.run(call(read=False))
    assert_one_complete_span(exporter, output=None)


@pytest.mark.parametrize("stream", [True, False])
def test_failed_read_of_a_raw_response(exporter, client, async_client, stream):
    params = {**PARAMS, "model": "breaks", "stream": stream}
    with pytest.raises(READ_ERRORS):
        with client.messages.with_streaming_response.create(**params) as response:
            list(response.iter_bytes())

    async def call():
        async with async_client.messages.with_streaming_response.create(**params) as response:
            async for _ in response.iter_lines():
                pass

    with pytest.raises(READ_ERRORS):
        asyncio.run(call())
    if stream:  # the response itself is dropped while its lines are read
        with pytest.raises(READ_ERRORS):
            for _ in client.messages.with_raw_response.create(**params).http_response.iter_lines():
                pass
    spans = exporter.get_finished_spans()
    assert [span.status.status_code for span in spans] == [StatusCode.ERROR] * (3 if stream else 2)


@pytest.mark.parametrize("stream", [True, False])
def test_response_that_cannot_be_decompressed(exporter, client, async_client, stream):
    params = {**PARAMS, "model": "bad gzip", "stream": stream}
    with pytest.raises(READ_ERRORS):
        with client.messages.with_streaming_response.create(**params) as response:
            response.read()

    async def call():
        async with async_client.messages.with_streaming_response.create(**params) as response:
            await response.read()

    with pytest.raises(READ_ERRORS):
        asyncio.run(call())
    if stream:
        with pytest.raises(READ_ERRORS):
            with client.messages.with_streaming_response.create(**params) as response:
                list(response.parse())
    spans = exporter.get_finished_spans()
    assert [span.status.status_code for span in spans] == [StatusCode.ERROR] * (3 if stream else 2)
    exporter.clear()

    with client.messages.with_streaming_response.create(**{**params, "model": "gzip"}) as response:
        response.read()
    assert_one_complete_span(exporter, output=None if stream else "Hello")
    assert exporter.get_finished_spans()[0].status.is_ok


@pytest.mark.parametrize("path", ["messages.create", "messages.with_streaming_response.create", "messages.stream"])
def test_content_permission_is_the_requests(exporter, client, monkeypatch, path):
    """The caller can read the response in a context with another permission."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    def allowing(allowed, step):
        token = attach(set_value("override_enable_content_tracing", allowed))
        try:
            return step()
        finally:
            detach(token)

    def read(opened):
        with opened as stream:
            list(stream)

    for allowed in (True, False):
        exporter.clear()
        opened = allowing(allowed, lambda: resource(client, path)(
            **PARAMS, **({"stream": True} if path == "messages.create" else {})))
        # with_streaming_response sends its request when it is entered.
        if path == "messages.with_streaming_response.create":
            response = allowing(allowed, opened.__enter__)
            allowing(not allowed, response.parse)
            allowing(not allowed, lambda: opened.__exit__(None, None, None))
        else:
            allowing(not allowed, lambda: read(opened))
        (span,) = exporter.get_finished_spans()
        assert ("gen_ai.prompt.0.content" in span.attributes) == allowed
        assert ("gen_ai.completion.0.content" in span.attributes) == allowed


def test_closing_the_http_response_ends_a_parsed_stream(exporter, client):
    response = client.messages.with_raw_response.create(**PARAMS, stream=True)
    stream = response.parse()
    for event in stream:
        if event.type == "content_block_delta":
            break
    assert not exporter.get_finished_spans()
    response.http_response.close()
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.completion.0.content"] == "Hello"
    stream.close()
    assert len(exporter.get_finished_spans()) == 1


def test_a_recorded_body_is_not_kept(exporter, client):
    with client.messages.with_streaming_response.create(**PARAMS) as response:
        response.read()
        assert_one_complete_span(exporter)
        assert response.http_response.stream._self_call._chunks == []


def test_usage_of_a_beta_call_that_samples_more_than_once(exporter, client, async_client, monkeypatch):
    monkeypatch.setitem(MESSAGE, "usage", ITERATIONS_USAGE)
    params = {**PARAMS, "model": "iterations"}
    messages = resource(client, "beta.messages")
    messages.create(**params)
    list(messages.create(**params, stream=True))
    list(messages.create(**{**params, "model": "start iterations"}, stream=True))
    asyncio.run(async_client.beta.messages.create(**params))
    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    for span in spans:
        assert span.attributes["gen_ai.usage.input_tokens"] == 36
        assert span.attributes["gen_ai.usage.output_tokens"] == 8
        assert span.attributes["gen_ai.usage.cache_read_input_tokens"] == 4
        assert span.attributes["anthropic.usage.compaction.input_tokens"] == 53
        assert span.attributes["anthropic.usage.compaction.output_tokens"] == 4


@pytest.mark.skipif(not SDK_TRACES_ITSELF, reason="this anthropic version has no spans of its own")
def test_native_span_of_a_suppressed_call_inside_another_is_kept(exporter, client, async_client):
    """The outer native span may not reach Moda, as when it is not sampled, and then the inner one is the first."""
    outer = trace.get_tracer("moda").start_span("anthropic.chat")

    def suppressed(call):
        with recorded_call(outer):
            token = attach(set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
            try:
                call()
            finally:
                detach(token)

    def stream():
        with client.messages.stream(**PARAMS) as events:
            assert events.get_final_text() == "Hello"

    for call in (lambda: client.messages.create(**PARAMS), stream,
                 lambda: asyncio.run(async_client.messages.create(**PARAMS))):
        exporter.clear()
        suppressed(call)
        assert [span.name for span in exporter.get_finished_spans()] == ["anthropic.messages.create"]
    outer.end()


def test_a_raw_stream_has_no_final_message_helpers(client, async_client):
    def missing(stream):
        return [name for name in ("get_final_message", "get_final_text") if not hasattr(stream, name)]

    stream = client.messages.create(**PARAMS, stream=True)
    assert missing(stream) == ["get_final_message", "get_final_text"]
    assert len(list(stream)) == len(EVENTS)

    async def call():
        async with await async_client.messages.create(**PARAMS, stream=True) as stream:
            return missing(stream)

    assert asyncio.run(call()) == ["get_final_message", "get_final_text"]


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


def test_error_text_follows_the_content_setting(exporter, client, monkeypatch):
    def failed_span():
        exporter.clear()
        with pytest.raises(anthropic.APIStatusError):
            client.messages.create(**{**PARAMS, "model": "fails"})
        (span,) = exporter.get_finished_spans()
        assert span.status.status_code is StatusCode.ERROR
        assert span.events[0].attributes["exception.type"]
        return span.to_json()

    assert "Say hello" in failed_span()
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    assert "Say hello" not in failed_span()


def test_cancelled_read_is_not_a_success(exporter, async_client):
    async def call(helper):
        params = {**PARAMS, "model": "stalls"}
        if helper:
            async with async_client.messages.stream(**params) as stream:
                async for _ in stream:
                    pass
        else:
            async for _ in await async_client.messages.create(**params, stream=True):
                pass

    async def cancel(helper):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(call(helper), 0.3)

    for helper in (True, False):
        exporter.clear()
        asyncio.run(cancel(helper))
        (span,) = exporter.get_finished_spans()
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["gen_ai.completion.0.content"] == "Hello"


def test_an_error_in_the_callers_code_is_not_the_calls(exporter, client):
    with pytest.raises(ZeroDivisionError):
        with client.messages.stream(**PARAMS):
            1 / 0
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is not StatusCode.ERROR


def test_stopping_inside_a_tool_call_in_event_mode(exporter, client, monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    events = []
    original = streaming.AnthropicStream.__init__

    def with_event_logger(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._event_logger = SimpleNamespace(emit=events.append)

    monkeypatch.setattr(streaming.AnthropicStream, "__init__", with_event_logger)

    def read_part():
        for event in client.messages.create(**{**PARAMS, "model": "tool"}, stream=True):
            if event.type == "content_block_delta":
                break

    read_part()
    assert len(exporter.get_finished_spans()) == 1
    (event,) = events
    assert event.body["tool_calls"][0]["function"] == {"name": "search"}


def test_error_after_the_response(exporter, client, monkeypatch):
    class Refuses(pydantic.BaseModel):
        @pydantic.model_validator(mode="before")
        @classmethod
        def refuse(cls, value):
            raise TypeError("refused")

    if not SDK_TRACES_ITSELF:
        pytest.skip("without a native span, a TypeError counts as refused arguments")
    monkeypatch.setitem(MESSAGE, "content", [{"type": "text", "text": "{}"}])
    with pytest.raises(TypeError):
        client.messages.parse(**PARAMS, output_format=Refuses)
    assert_one_complete_span(exporter, output=None)
    assert not exporter.get_finished_spans()[0].status.is_ok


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
        provider.get_tracer("app").start_span("anthropic.messages.create").end()
        provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.files.list").end()
        still_open = provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create")
    still_open.end()  # as the native span of a stream does
    recorded.end()
    provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create").end()
    on_bedrock = provider.get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(on_bedrock):
        provider.get_tracer(f"{NATIVE_SCOPE}.bedrock").start_span("anthropic.messages.create").end()
    on_bedrock.end()

    def names(exporter):
        return [(span.instrumentation_scope.name, span.name) for span in exporter.get_finished_spans()]

    assert names(moda) == [
        ("app", "anthropic.messages.create"),
        (NATIVE_SCOPE, "anthropic.files.list"),
        ("moda", "anthropic.chat"),
        (NATIVE_SCOPE, "anthropic.messages.create"),
        ("moda", "anthropic.chat"),
    ]
    assert len(names(own)) == 7


def test_native_span_of_another_call_is_kept():
    """HTTP middleware can make a call of its own, which Moda does not record when told to suppress it."""
    provider, moda, _ = pipelines()
    second = InMemorySpanExporter()
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=second))
    recorded = provider.get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(recorded):
        with provider.get_tracer(NATIVE_SCOPE).start_as_current_span("anthropic.messages.create"):
            inner = provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create")
            inner.end()
    recorded.end()
    for exporter in (moda, second):
        kept, call = exporter.get_finished_spans()
        assert kept.context == inner.get_span_context()
        assert call.context == kept.parent == recorded.get_span_context()


def test_native_span_is_kept_when_modas_goes_to_another_provider():
    provider, moda, _ = pipelines()
    recorded = TracerProvider().get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(recorded):
        provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create").end()
    recorded.end()
    assert [span.name for span in moda.get_finished_spans()] == ["anthropic.messages.create"]


def pipelines(**options):
    """A provider that exports to Moda and to the app, and what each received."""
    moda, own = InMemorySpanExporter(), InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=moda, **options))
    provider.add_span_processor(SimpleSpanProcessor(own))
    return provider, moda, own


def test_spans_inside_the_native_span_move_under_modas():
    provider, moda, own = pipelines()
    recorded = provider.get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(recorded):
        with provider.get_tracer(NATIVE_SCOPE).start_as_current_span("anthropic.messages.create") as native:
            with provider.get_tracer("app").start_as_current_span("middleware"):
                provider.get_tracer("app").start_span("http").end()
    recorded.end()

    exported = {span.name: span for span in moda.get_finished_spans()}
    assert set(exported) == {"http", "middleware", "anthropic.chat"}
    assert {span.context.trace_id for span in exported.values()} == {recorded.get_span_context().trace_id}
    assert exported["middleware"].parent.span_id == recorded.get_span_context().span_id
    assert exported["http"].parent.span_id == exported["middleware"].context.span_id
    app = {span.name: span for span in own.get_finished_spans()}
    assert app["middleware"].parent == native.get_span_context()
    # The trace ID that a request inside carries to other services is the one Moda receives.
    assert native.get_span_context().trace_id == recorded.get_span_context().trace_id
    assert exported["http"].context == app["http"].context


def test_native_span_is_kept_when_modas_is_not_sampled():
    provider, moda, _ = pipelines()
    unsampled = TracerProvider(sampler=ALWAYS_OFF).get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(unsampled):
        provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create").end()
    assert len(moda.get_finished_spans()) == 1
    moda.clear()

    # The same inside a call that Moda does receive.
    recorded = provider.get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(recorded):
        with provider.get_tracer(NATIVE_SCOPE).start_as_current_span("anthropic.messages.create") as outer:
            with recorded_call(unsampled):
                inner = provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create")
                inner.end()
    recorded.end()
    ids = {span.context.span_id for span in moda.get_finished_spans()}
    assert ids == {recorded.get_span_context().span_id, inner.get_span_context().span_id}
    assert outer.get_span_context().span_id not in ids


def test_a_skipped_span_reaches_no_callback_and_leaves_nothing_behind():
    seen = []
    provider, _, own = pipelines(before_end=lambda span: seen.append(span.name))
    recorded = provider.get_tracer("moda").start_span("anthropic.chat")
    with recorded_call(recorded):
        provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create").end()
    recorded.end()
    assert seen == ["anthropic.chat"]
    assert len(own.get_finished_spans()) == 2
    never_ended = provider.get_tracer(NATIVE_SCOPE).start_span("anthropic.messages.create")

    duplicates = NativeDuplicates()
    duplicates.watch(lambda *_: None)(recorded)
    call = RecordedCall(recorded)
    token = attach(set_value(RECORDED_CALL_KEY, call))
    try:
        duplicates.watch(lambda *_: None)(never_ended)
    finally:
        detach(token)
    assert duplicates._placements
    del never_ended
    gc.collect()
    assert not duplicates._placements
