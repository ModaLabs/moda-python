"""A reply with extended thinking is one assistant message, with its thinking as a content block.

The `anthropic-versions` job in .github/workflows/test.yml runs this file against several SDK versions.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import httpx
import pytest
from opentelemetry import trace

SIGNATURE, REDACTED = "THE-SIGNATURE", "THE-REDACTED-DATA"
# Clients this old pass httpx an argument that newer httpx versions removed, unless they are given a client.
NEEDS_HTTP_CLIENT = tuple(map(int, anthropic.__version__.split(".")[:2])) < (0, 40)
QUESTION = {"role": "user", "content": "What is the weather?"}


def thinking(text):
    return {"type": "thinking", "thinking": text, "signature": SIGNATURE}


def text(value):
    return {"type": "text", "text": value}


def tool_use(number, city):
    return {"type": "tool_use", "id": f"toolu_{number}", "name": "get_weather", "input": {"city": city}}


def sent_thinking(text):
    return {"type": "thinking", "thinking": text}


def sent_tool(index, number, city):
    values = {"id": f"toolu_{number}", "name": "get_weather", "arguments": json.dumps({"city": city})}
    return {f"tool_calls.{index}.{name}": value for name, value in values.items()}


HIDDEN = {"type": "redacted_thinking", "data": REDACTED}
# What the API replies, by the model asked for, and the content that Moda is sent.
WITH_THINKING = {
    "text": ([thinking("I add."), text("It is 4.")], [sent_thinking("I add."), text("It is 4.")]),
    "tool": ([thinking("I look."), tool_use(1, "Paris")], [sent_thinking("I look."), tool_use(1, "Paris")]),
    "interleaved": (
        [thinking("One."), text("Looking."), tool_use(1, "Paris"), thinking("Two."), tool_use(2, "Rome")],
        [sent_thinking("One."), text("Looking."), tool_use(1, "Paris"), sent_thinking("Two."), tool_use(2, "Rome")],
    ),
    "one text in parts": (
        [thinking("I add."), text("It "), text("is 4.")], [sent_thinking("I add."), text("It is 4.")]),
    "partly redacted": ([thinking("I add."), HIDDEN, text("It is 4.")], [sent_thinking("I add."), text("It is 4.")]),
    "redacted": ([HIDDEN, text("It is 4.")], "It is 4."),
    "redacted with tools": (
        [HIDDEN, tool_use(1, "Paris"), tool_use(2, "Rome")], [tool_use(1, "Paris"), tool_use(2, "Rome")]),
    # What newer models reply unless they are asked for a summary of the thinking.
    "omitted": ([thinking(""), text("It is 4.")], "It is 4."),
    "thinking only": ([thinking("I add.")], [sent_thinking("I add.")]),
}
WITHOUT_THINKING = {
    "no thinking": ([text("It is 4.")], {"content": "It is 4."}),
    "no thinking, tool": ([text("Looking."), tool_use(1, "Paris")], {
        "content": "Looking.", "tool_calls.0.id": "toolu_1", "tool_calls.0.name": "get_weather",
        "tool_calls.0.arguments": '{"city": "Paris"}'}),
    "no thinking, tools": ([text("Looking."), tool_use(1, "Paris"), tool_use(2, "Rome")], {
        "content": "Looking.", **sent_tool(0, 1, "Paris"), **sent_tool(1, 2, "Rome")}),
    "no thinking, tools only": ([tool_use(1, "Paris"), tool_use(2, "Rome"), tool_use(3, "Oslo")], {
        **sent_tool(0, 1, "Paris"), **sent_tool(1, 2, "Rome"), **sent_tool(2, 3, "Oslo")}),
    "no thinking, text in parts": ([text("It "), text("is "), text("4.")], {"content": "It is 4."}),
    "no thinking, text around tools": (
        [text("One. "), tool_use(1, "Paris"), text("Two."), tool_use(2, "Rome")],
        {"content": "One. Two.", **sent_tool(0, 1, "Paris"), **sent_tool(1, 2, "Rome")}),
}
REPLIES = {name: reply for name, (reply, _) in {**WITH_THINKING, **WITHOUT_THINKING}.items()}


def message(model):
    content = REPLIES[model]
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test", "content": content,
        "stop_reason": "tool_use" if content[-1]["type"] == "tool_use" else "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }


def events(model):
    reply = message(model)
    yield {"type": "message_start", "message": {
        **reply, "content": [], "stop_reason": None, "usage": {"input_tokens": 100, "output_tokens": 1}}}
    for index, block in enumerate(reply["content"]):
        kind = block["type"]
        start = {"thinking": {"thinking": "", "signature": ""}, "text": {"text": ""}, "tool_use": {"input": {}}}
        yield {"type": "content_block_start", "index": index, "content_block": {**block, **start.get(kind, {})}}
        value = json.dumps(block["input"]) if kind == "tool_use" else block.get(kind, "")
        delta, field = {
            "thinking": ("thinking_delta", "thinking"), "text": ("text_delta", "text"),
            "tool_use": ("input_json_delta", "partial_json"), "redacted_thinking": (None, None)}[kind]
        for part in filter(None, (value[:3], value[3:])):
            yield {"type": "content_block_delta", "index": index, "delta": {"type": delta, field: part}}
        if kind == "thinking":
            signature = {"type": "signature_delta", "signature": SIGNATURE}
            yield {"type": "content_block_delta", "index": index, "delta": signature}
        yield {"type": "content_block_stop", "index": index}
    yield {"type": "message_delta", "delta": {"stop_reason": reply["stop_reason"], "stop_sequence": None},
           "usage": {"output_tokens": 50}}
    yield {"type": "message_stop"}


class FakeAnthropic(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if request.get("stream"):
            content_type = "text/event-stream"
            body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events(request["model"]))
        else:
            content_type, body = "application/json", json.dumps(message(request["model"]))
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture(scope="module")
def options():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAnthropic)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"api_key": "test", "base_url": f"http://127.0.0.1:{server.server_port}", "max_retries": 0}
    server.shutdown()
    server.server_close()


def new_client(options, is_async=False):
    http_client = (httpx.AsyncClient if is_async else httpx.Client)() if NEEDS_HTTP_CLIENT else None
    return (anthropic.AsyncAnthropic if is_async else anthropic.Anthropic)(**options, http_client=http_client)


def create(messages, params):
    return messages.create(**params)


def stream(messages, params):
    return list(messages.create(**params, stream=True))


def stream_helper(messages, params):
    with messages.stream(**params) as events:
        return events.get_final_message()


async def acreate(messages, params):
    return await messages.create(**params)


async def astream(messages, params):
    return [event async for event in await messages.create(**params, stream=True)]


async def astream_helper(messages, params):
    async with messages.stream(**params) as events:
        return await events.get_final_message()


@pytest.fixture(params=[create, stream, stream_helper, acreate, astream, astream_helper], ids=lambda f: f.__name__)
def way(request):
    return request.param


@pytest.fixture(params=["messages", "beta.messages"])
def call(request, options, way):
    """Makes a call in one of the ways the SDK has, and returns what the app gets."""
    is_async = asyncio.iscoroutinefunction(way)

    def make(model, messages=(QUESTION,)):
        api = new_client(options, is_async)
        for name in request.param.split("."):
            if not hasattr(api, name):
                pytest.skip(f"anthropic {anthropic.__version__} has no {request.param}")
            api = getattr(api, name)
        result = way(api, {"model": model, "max_tokens": 5000, "messages": list(messages)})
        return asyncio.run(result) if is_async else result

    return make


def completion(span):
    prefix = "gen_ai.completion."
    return {key[len(prefix):]: value for key, value in span.attributes.items() if key.startswith(prefix)}


@pytest.mark.parametrize("model", WITH_THINKING)
def test_thinking_is_part_of_the_one_reply(exporter, call, model):
    result = call(model)
    if hasattr(result, "content"):
        assert len(result.content) == len(REPLIES[model])  # the app gets its reply whole

    (span,) = exporter.get_finished_spans()
    reply = completion(span)
    expected = WITH_THINKING[model][1]
    content = reply.pop("0.content")
    assert (content if isinstance(expected, str) else json.loads(content)) == expected
    assert reply == {"0.role": "assistant", "0.finish_reason": message(model)["stop_reason"]}
    assert span.attributes["gen_ai.usage.input_tokens"] == 100
    assert span.attributes["gen_ai.usage.output_tokens"] == 50
    assert SIGNATURE not in span.to_json() and REDACTED not in span.to_json()


@pytest.mark.parametrize("model", WITHOUT_THINKING)
def test_a_reply_without_thinking(exporter, call, model):
    call(model)
    (span,) = exporter.get_finished_spans()
    expected = {"role": "assistant", "finish_reason": message(model)["stop_reason"], **WITHOUT_THINKING[model][1]}
    assert completion(span) == {f"0.{name}": value for name, value in expected.items()}


def test_no_thinking_is_sent_without_content(exporter, call, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    call("interleaved", [QUESTION, {"role": "assistant", "content": REPLIES["tool"]}, QUESTION])
    (span,) = exporter.get_finished_spans()
    assert not [key for key in span.attributes if key.startswith(("gen_ai.completion", "gen_ai.prompt"))]
    for content in ("One.", "Two.", "I look.", SIGNATURE):
        assert content not in span.to_json()
    assert span.attributes["gen_ai.usage.output_tokens"] == 50


def test_a_reply_sent_back_to_the_api_keeps_its_thinking_only(exporter, options):
    """Anthropic asks for the blocks of a reply back, unchanged, with the result of a tool."""
    client = new_client(options)
    reply = client.messages.create(model="tool", max_tokens=5000, messages=[QUESTION]).content
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rain"}]}
    for blocks in (reply, [HIDDEN, *REPLIES["tool"]]):
        exporter.clear()
        messages = [QUESTION, {"role": "assistant", "content": blocks}, result]
        client.messages.create(model="text", max_tokens=5000, messages=messages)
        (span,) = exporter.get_finished_spans()
        look, tool = json.loads(span.attributes["gen_ai.prompt.1.content"])
        assert look == sent_thinking("I look.")
        assert (tool["id"], tool["input"]) == ("toolu_1", {"city": "Paris"})
        assert span.attributes["gen_ai.prompt.1.tool_calls.0.name"] == "get_weather"
        assert SIGNATURE not in span.to_json() and REDACTED not in span.to_json()
        assert messages[1]["content"] is blocks and reply[0].signature == SIGNATURE


@pytest.mark.parametrize("last, expected", [
    ("thinking_delta", [sent_thinking("I l")]),
    ("input_json_delta", [sent_thinking("I look."), {**tool_use(1, ""), "input": {"raw": '{"c'}}]),
])
def test_a_stream_the_app_stops_reading(exporter, options, last, expected):
    client = new_client(options)
    with client.messages.create(model="tool", max_tokens=5000, messages=[QUESTION], stream=True) as events:
        for event in events:
            if event.type == "content_block_delta" and event.delta.type == last:
                break
    (span,) = exporter.get_finished_spans()
    assert json.loads(completion(span)["0.content"]) == expected
    assert completion(span)["0.role"] == "assistant"


def test_a_stream_the_app_stops_reading_in_its_second_tool_call(exporter, options):
    tools = 0
    request = {"model": "no thinking, tools", "max_tokens": 5000, "messages": [QUESTION]}
    with new_client(options).messages.create(**request, stream=True) as events:
        for event in events:
            tools += event.type == "content_block_start" and event.content_block.type == "tool_use"
            if tools == 2 and event.type == "content_block_delta":
                break
    (span,) = exporter.get_finished_spans()
    expected = {"role": "assistant", "content": "Looking.", **sent_tool(0, 1, "Paris"), **sent_tool(1, 2, "Rome")}
    expected["tool_calls.1.arguments"] = '{"c'
    assert completion(span) == {f"0.{name}": value for name, value in expected.items()}


def test_many_streamed_tool_calls_do_not_push_the_text_out(exporter, options, monkeypatch):
    """A span has room for 128 attributes, and drops the oldest."""
    monkeypatch.setitem(REPLIES, "many tools", [text("Looking."), *(tool_use(n, "Paris") for n in range(60))])
    list(new_client(options).messages.create(
        model="many tools", max_tokens=5000, messages=[QUESTION], stream=True))
    (span,) = exporter.get_finished_spans()
    assert completion(span)["0.content"] == "Looking."


def test_a_streamed_tool_call_without_arguments_has_none_of_another(exporter, options, monkeypatch):
    monkeypatch.setitem(REPLIES, "no arguments", [tool_use(1, "Paris"), {**tool_use(2, ""), "input": {}}])
    real_events = events

    def without_input(model):  # the API sends no JSON for an empty input
        return (e for e in real_events(model) if e.get("delta", {}).get("partial_json") != "{}")

    monkeypatch.setitem(globals(), "events", without_input)
    list(new_client(options).messages.create(
        model="no arguments", max_tokens=5000, messages=[QUESTION], stream=True))
    (span,) = exporter.get_finished_spans()
    reply = completion(span)
    assert reply["0.tool_calls.0.arguments"] == '{"city": "Paris"}'
    assert reply["0.tool_calls.1.id"] == "toolu_2"
    assert "0.tool_calls.1.arguments" not in reply


@pytest.mark.parametrize("limit, is_json", [(10, False), (60, False), (150, False), (400, True), (900, True)])
def test_a_reply_can_be_read_when_attributes_have_a_length_limit(exporter, call, monkeypatch, limit, is_json):
    tools = [tool_use(1, "Paris"), tool_use(2, "Rome")]
    long = [thinking('"I" look.\n' * 50), text("Looking."), tools[0], thinking("\u00e9" * 100), tools[1]]
    monkeypatch.setitem(REPLIES, "long", long)
    monkeypatch.setattr(trace.get_tracer_provider()._span_limits, "max_span_attribute_length", limit)
    call("long")
    (span,) = exporter.get_finished_spans()
    reply = completion(span)
    assert all(len(value) <= limit for value in reply.values())
    if is_json:
        blocks = json.loads(reply["0.content"])
        assert [block for block in blocks if block["type"] != "thinking"] == [text("Looking."), *tools]
        assert [block for block in blocks if block["type"] == "thinking"]  # as much of it as there is room for
    else:
        assert reply["0.content"] == "Looking."
        for i, tool in enumerate(tools):
            assert reply[f"0.tool_calls.{i}.id"] == tool["id"]
            assert reply[f"0.tool_calls.{i}.name"] == tool["name"][:limit]
            assert reply[f"0.tool_calls.{i}.arguments"] == json.dumps(tool["input"])[:limit]
