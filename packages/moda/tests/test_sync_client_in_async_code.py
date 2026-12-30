"""A sync client called in an `async def` function, as many FastAPI routes do, records what the caller's context has."""

import asyncio
import itertools
import json

import anthropic
import httpx
import moda
import openai
import pytest
from opentelemetry import trace
from opentelemetry.context import attach, detach, set_value
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traceloop.sdk.exposures import clear_exposures, record_exposure, record_prompt_version

MESSAGES = [{"role": "user", "content": "hi"}]  # the same for everybody, so a computed ID would merge them
CHAT = {
    "id": "chat_1", "object": "chat.completion", "created": 1, "model": "gpt-test",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}
CHUNK = {**CHAT, "object": "chat.completion.chunk", "choices": [
    {"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}]}
RESPONSE = {
    "object": "response", "created_at": 1, "model": "gpt-test", "status": "completed",
    "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "Hello", "annotations": []}]}],
    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
}
MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 2},
}
EVENTS = [
    {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 2}},
    {"type": "message_stop"},
]


numbers = itertools.count()


def respond(request):
    if json.loads(request.content).get("model") == "missing":
        return httpx.Response(404, json={"error": {"type": "not_found_error", "message": "no such model"}})
    is_stream = json.loads(request.content).get("stream")
    if request.url.path.endswith("/responses"):
        return httpx.Response(200, json={**RESPONSE, "id": f"resp_{next(numbers)}"})
    if request.url.path.endswith("/chat/completions"):
        body = f"data: {json.dumps(CHUNK)}\n\ndata: [DONE]\n\n"
        answer = CHAT
    else:
        body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in EVENTS)
        answer = MESSAGE
    if is_stream:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=answer)


http_client = httpx.Client(transport=httpx.MockTransport(respond))
openai_client = openai.OpenAI(api_key="k", http_client=http_client, max_retries=0)
anthropic_client = anthropic.Anthropic(api_key="k", http_client=http_client, max_retries=0)


def chat(**kwargs):
    return openai_client.chat.completions.create(**{"model": "gpt-test", "messages": MESSAGES, **kwargs})


def message(**kwargs):
    return anthropic_client.messages.create(
        **{"model": "claude-test", "max_tokens": 5, "messages": MESSAGES, **kwargs})


def message_stream():
    with anthropic_client.messages.stream(model="claude-test", max_tokens=5, messages=MESSAGES) as stream:
        list(stream)


CALLS = {
    "openai": chat,
    "openai stream": lambda: list(chat(stream=True)),
    "openai responses": lambda: openai_client.responses.create(model="gpt-test", input="hi"),
    "anthropic": message,
    "anthropic stream": lambda: list(message(stream=True)),
    "anthropic stream manager": message_stream,
}


@pytest.fixture(scope="module")
def own_exporter(exporter):
    """Not the shared one, which also gets the spans of a batch processor that another test leaves running."""
    own = InMemorySpanExporter()
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(own))
    yield own
    own.shutdown()


@pytest.fixture
def spans(own_exporter):
    own_exporter.clear()
    return own_exporter


@pytest.fixture(autouse=True)
def nobody():
    yield
    moda.conversation_id = moda.user_id = None
    clear_exposures()


def model_spans(spans):
    names = ("openai.chat", "openai.response", "anthropic.chat")
    return [span for span in spans.get_finished_spans() if span.name in names]


def ids(span):
    return span.attributes.get("moda.conversation_id"), span.attributes.get("moda.user_id")


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_many_users_in_one_event_loop_keep_their_ids(spans, call):
    async def request(user):
        moda.conversation_id, moda.user_id = f"conv-{user}", user
        await asyncio.sleep(0)  # every other request runs before this one goes on
        with trace.get_tracer("app").start_as_current_span("request", attributes={"user": user}):
            call()
            await asyncio.sleep(0)
            call()

    async def serve():
        await asyncio.gather(*(request(f"user-{n}") for n in range(50)))

    asyncio.run(serve())
    users = {s.context.span_id: s.attributes["user"] for s in spans.get_finished_spans() if s.name == "request"}
    calls = [(ids(s), users[s.parent.span_id]) for s in model_spans(spans)]
    assert len(calls) == 100
    assert [found for found, _ in calls] == [(f"conv-{user}", user) for _, user in calls]


@pytest.mark.parametrize("call", [chat, message])
def test_a_failed_call_raises_and_keeps_its_ids(spans, call):
    async def request():
        moda.conversation_id, moda.user_id = "conv-alice", "alice"
        call(model="missing")

    with pytest.raises((openai.NotFoundError, anthropic.NotFoundError)):
        asyncio.run(request())
    (span,) = model_spans(spans)
    assert (ids(span), span.status.is_ok) == (("conv-alice", "alice"), False)


@pytest.mark.parametrize("call", [chat, message])
def test_the_rest_of_the_context_is_recorded_too(spans, monkeypatch, call):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    async def request():
        moda.conversation_id, moda.user_id = "conv-alice", "alice"
        record_exposure({"key": "tone", "variant": "short"})
        record_prompt_version("greeting", "v7")
        token = attach(set_value("override_enable_content_tracing", True))
        call()
        detach(token)
        assert (moda.conversation_id, moda.user_id) == ("conv-alice", "alice")
        call()

    asyncio.run(request())
    allowed, not_allowed = model_spans(spans)
    for span in (allowed, not_allowed):
        assert ids(span) == ("conv-alice", "alice")
        assert json.loads(span.attributes["moda.exposures"])[0]["key"] == "tone"
        assert span.attributes["moda.prompt_version_id"] == "v7"
    assert "hi" in allowed.attributes["gen_ai.prompt.0.content"]
    assert "gen_ai.prompt.0.content" not in not_allowed.attributes


@pytest.mark.parametrize("call", [chat, message])
def test_without_ids_nobody_elses_are_recorded(spans, call):
    async def request(user):
        if user:
            moda.conversation_id, moda.user_id = f"conv-{user}", user
        await asyncio.sleep(0)
        call()

    async def serve():
        await asyncio.gather(request("alice"), request(None))

    asyncio.run(serve())
    alice, nobody = model_spans(spans)
    assert ids(alice) == ("conv-alice", "alice")
    assert ids(nobody)[0].startswith("conv_") and ids(nobody)[1] is None
