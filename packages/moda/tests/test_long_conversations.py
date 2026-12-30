"""A conversation with more messages than fit on one span."""

import asyncio
import json

import httpx
import pytest
from anthropic import Anthropic, AsyncAnthropic
from openai import AsyncOpenAI, OpenAI
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceloop.sdk.context import set_conversation_id, set_user_id
from traceloop.sdk.tracing.keep_newest import keep_newest

LIMIT = 128
APIS = ["chat", "responses", "anthropic"]
RESPONSE = {
    "id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "gpt-4o-2024-08-06",
    "output": [{
        "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": "The answer", "annotations": []}],
    }],
    "usage": {
        "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
        "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0},
    },
    "error": None, "incomplete_details": None, "instructions": None, "metadata": {}, "parallel_tool_calls": True,
    "tool_choice": "auto", "tools": [], "temperature": 1.0, "top_p": 1.0,
}
CHAT = {"id": "chat_1", "created": 1, "model": "gpt-4o-2024-08-06"}
CHAT_USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x-1", "stop_sequence": None}


def answer(request):
    stream = json.loads(request.content).get("stream")
    if request.url.path.endswith("/chat/completions"):
        message = {"role": "assistant", "content": "The answer"}
        body = {
            **CHAT, "object": "chat.completion", "usage": CHAT_USAGE,
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }
        chunk = {**CHAT, "object": "chat.completion.chunk"}
        events = [
            {**chunk, "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]},
            {**chunk, "choices": [], "usage": CHAT_USAGE},
        ]
    elif request.url.path.endswith("/responses"):
        body = RESPONSE
        events = [{"type": "response.completed", "sequence_number": 0, "response": RESPONSE}]
    else:
        text = {"type": "text", "text": "The answer"}
        body = {
            **MESSAGE, "stop_reason": "end_turn", "content": [text], "usage": {"input_tokens": 100, "output_tokens": 20}
        }
        start = {**MESSAGE, "stop_reason": None, "content": [], "usage": {"input_tokens": 100, "output_tokens": 1}}
        events = [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "The answer"}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta", "usage": {"output_tokens": 20},
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            },
            {"type": "message_stop"},
        ]
    if not stream:
        return httpx.Response(200, json=body)
    text = "".join(f"event: {e.get('type', 'message')}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)


def ask(api, messages, is_async=False, **kwargs):
    """One call, with either client."""
    http = (httpx.AsyncClient if is_async else httpx.Client)(transport=httpx.MockTransport(answer))
    options = {"api_key": "x", "max_retries": 0, "http_client": http}
    if api == "anthropic":
        client = (AsyncAnthropic if is_async else Anthropic)(**options)
        create, body = client.messages.create, {"model": "claude-x", "max_tokens": 9, "messages": messages}
    else:
        client = (AsyncOpenAI if is_async else OpenAI)(**options)
        create = client.chat.completions.create if api == "chat" else client.responses.create
        body = {"model": "gpt-4o", "messages" if api == "chat" else "input": messages}

    async def run():
        result = await create(**body, **kwargs)
        if kwargs.get("stream"):
            async for _ in result:
                pass

    if is_async:
        asyncio.run(run())
    else:
        result = create(**body, **kwargs)
        if kwargs.get("stream"):
            list(result)


def conversation(length):
    return [{"role": "assistant" if i % 2 else "user", "content": f"message {i}"} for i in range(length)]


def recorded_messages(attributes):
    messages = {}
    for name, value in attributes.items():
        if name.startswith("gen_ai.prompt."):
            _, _, index, field = name.split(".", 3)
            messages.setdefault(int(index), {})[field] = value
    return messages


def assert_nothing_else_is_lost(attributes, api):
    assert attributes["moda.conversation_id"] == "conv-1"
    assert attributes["moda.user_id"] == "user-1"
    assert attributes["gen_ai.system"].lower() == ("anthropic" if api == "anthropic" else "openai")
    assert attributes["gen_ai.request.model"] == ("claude-x" if api == "anthropic" else "gpt-4o")
    assert attributes["gen_ai.response.model"] == ("claude-x-1" if api == "anthropic" else "gpt-4o-2024-08-06")
    assert attributes["gen_ai.usage.input_tokens"] == 100
    assert attributes["gen_ai.usage.output_tokens"] == 20
    assert attributes["llm.usage.total_tokens"] == 120
    assert attributes["gen_ai.completion.0.content"] == "The answer"
    if api != "responses":  # it has a status instead, recorded unless it is `completed`
        assert attributes["gen_ai.completion.0.finish_reason"] == ("end_turn" if api == "anthropic" else "stop")


@pytest.fixture(autouse=True)
def ids():
    with set_conversation_id("conv-1"), set_user_id("user-1"):
        yield


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
@pytest.mark.parametrize("length", [59, 81, 301])
@pytest.mark.parametrize("api", APIS)
def test_only_the_oldest_messages_are_dropped(exporter, api, length, stream, is_async):
    messages = conversation(length)
    ask(api, messages, is_async, stream=stream)

    (span,) = exporter.get_finished_spans()
    assert len(span.attributes) <= LIMIT
    assert_nothing_else_is_lost(span.attributes, api)
    recorded = recorded_messages(span.attributes)
    assert len(recorded) > 50
    # Each is whole, and the newest are all there.
    assert recorded == dict(list(enumerate(messages))[-len(recorded):])
    assert span.dropped_attributes == 2 * (length - len(recorded))


@pytest.mark.parametrize("api", APIS)
def test_a_conversation_that_fits_is_whole(exporter, api):
    ask(api, conversation(41))
    (span,) = exporter.get_finished_spans()
    assert_nothing_else_is_lost(span.attributes, api)
    assert recorded_messages(span.attributes) == dict(enumerate(conversation(41)))
    assert span.dropped_attributes == 0


def test_messages_since_the_last_reply_outlast_tool_definitions(exporter):
    step = {"name": "step", "arguments": "{}"}
    calls = [{"id": f"call_{i}", "type": "function", "function": step} for i in range(20)]
    results = [{"role": "tool", "tool_call_id": f"call_{i}", "content": f"result {i}"} for i in range(20)]
    tools = [
        {"type": "function", "function": {"name": f"tool_{i}", "description": "d", "parameters": {"type": "object"}}}
        for i in range(30)
    ]
    history = [*conversation(61), {"role": "assistant", "content": None, "tool_calls": calls}, *results]
    ask("chat", history, tools=tools)

    (span,) = exporter.get_finished_spans()
    assert_nothing_else_is_lost(span.attributes, "chat")
    recorded = recorded_messages(span.attributes)
    assert [recorded[i]["content"] for i in sorted(recorded)][-20:] == [f"result {i}" for i in range(20)]
    # The last definitions are whole too.
    assert {f"llm.request.functions.29.{field}" for field in ("name", "description", "parameters")} <= set(
        span.attributes
    )


@pytest.fixture
def app():
    """A tracer provider that the app made, with a tracer and what it exports."""

    def make(**limits):
        exporter = InMemorySpanExporter()
        provider = TracerProvider(span_limits=SpanLimits(**limits))
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider.get_tracer("app"), exporter

    return make


def fill(span, length):
    span.set_attribute("first", 1)
    for i, message in enumerate(conversation(length)):
        span.set_attributes({f"gen_ai.prompt.{i}.{field}": value for field, value in message.items()})
    span.set_attribute("last", 1)


def test_a_span_that_the_app_started_is_left_alone(app, exporter):
    tracer, exported = app()
    with tracer.start_as_current_span("app") as span:
        fill(span, 100)
    assert "first" not in exported.get_finished_spans()[0].attributes  # as OpenTelemetry does it

    with trace.get_tracer("app").start_as_current_span("app") as span:  # Moda's provider
        fill(span, 100)
    assert "first" not in exporter.get_finished_spans()[0].attributes


@pytest.mark.parametrize("limits, messages", [({}, 63), ({"max_span_attributes": 12}, 5)])
def test_the_limit_of_the_app_is_kept(app, limits, messages):
    tracer, exported = app(**limits)
    with tracer.start_as_current_span("chat") as span:
        keep_newest(span)
        fill(span, 100)
    attributes = exported.get_finished_spans()[0].attributes
    assert {"first", "last"} <= set(attributes)
    assert sorted(recorded_messages(attributes)) == list(range(100 - messages, 100))


def test_no_limit(app):
    tracer, exported = app(max_attributes=SpanLimits.UNSET, max_span_attributes=SpanLimits.UNSET)
    with tracer.start_as_current_span("chat") as span:
        keep_newest(span)
        fill(span, 100)
    assert len(recorded_messages(exported.get_finished_spans()[0].attributes)) == 100


def test_a_span_that_is_not_from_the_sdk(app):
    keep_newest(trace.INVALID_SPAN)
    keep_newest(object())


def test_the_newest_message_is_never_dropped(app):
    tracer, exported = app(max_span_attributes=8)
    with tracer.start_as_current_span("chat") as span:
        keep_newest(span)
        fill(span, 3)
        for i in range(4):
            span.set_attribute(f"gen_ai.completion.0.tool_calls.{i}.name", "step")
    attributes = exported.get_finished_spans()[0].attributes
    assert attributes["gen_ai.prompt.2.role"] == "user"
    assert attributes["gen_ai.prompt.2.content"] == "message 2"
    assert len(attributes) == 8
