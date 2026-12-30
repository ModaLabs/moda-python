"""Responses API calls from start to end, against a local HTTP server.

A real server rather than cassettes, so that the same tests run with the oldest
and the newest `openai` that has the Responses API.
"""

import copy
import json
import threading
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest
from openai import AsyncOpenAI, OpenAI
from opentelemetry import context as context_api
from opentelemetry.instrumentation.openai.shared.config import Config
from opentelemetry.instrumentation.openai.utils import TRACELOOP_TRACE_CONTENT
from opentelemetry.instrumentation.openai.v1 import responses_wrappers
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import StatusCode

FUNCTION_CALL = {
    "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather",
    "arguments": '{"city": "Paris"}', "status": "completed",
}
TOOLS = [{
    "type": "function", "name": "get_weather", "description": "Weather", "strict": False,
    "parameters": {"type": "object", "properties": {}},
}]
USAGE = {
    "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
    "input_tokens_details": {"cached_tokens": 4}, "output_tokens_details": {"reasoning_tokens": 2},
}
BACKGROUND = {"extra_body": {"background": True}}  # `background=` is newer than the API


def reply(status, text=None, response_id="resp_1", output=None, **fields):
    if text is not None:
        content = [{"type": "output_text", "text": text, "annotations": []}]
        output = [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": content}]
    return {
        "id": response_id, "object": "response", "created_at": 1, "status": status, "model": "gpt-4o-2024-08-06",
        "output": output or [], "usage": USAGE if output else None, "error": None, "incomplete_details": None,
        "instructions": None, "metadata": {}, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "temperature": 1.0, "top_p": 1.0, **fields,
    }


QUEUED = reply("queued", background=True)
IN_PROGRESS = reply("in_progress", background=True)
COMPLETED = reply("completed", "Hi there")
FAILED = reply("failed", error={"code": "server_error", "message": "it broke"})
INCOMPLETE = reply("incomplete", "Hi th", incomplete_details={"reason": "max_output_tokens"})
CANCELLED = reply("cancelled")


class Events(list):
    """A streamed reply"""


def streamed(last, text=None, **fields):
    events = Events([{"type": "response.created", "response": reply("in_progress", response_id=last["id"], **fields)}])
    if text:
        events.append({
            "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0,
            "delta": text, "logprobs": [],
        })
    return Events(events + [{"type": f"response.{last['status']}", "response": last}])


@pytest.fixture(scope="module")
def server():
    """Gives out `server.replies` in order: a response, `Events`, an HTTP status and body, or text."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_any(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            answer, status, content_type = httpd.replies.pop(0), 200, "application/json"
            if isinstance(answer, tuple):
                status, answer = answer
            if isinstance(answer, Events):
                content_type = "text/event-stream"
                body = "".join(
                    f"event: {e['type']}\ndata: {json.dumps({'sequence_number': i, **e})}\n\n"
                    for i, e in enumerate(answer)
                )
            elif isinstance(answer, str):
                content_type, body = "text/html", answer
            else:
                body = json.dumps(answer)
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        do_GET = do_POST = handle_any

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


class Api:
    """The sync or the async client, called the same way."""

    def __init__(self, server, is_async):
        self.server, self.is_async = server, is_async
        url = f"http://127.0.0.1:{server.server_port}/v1"
        self.client = (AsyncOpenAI if is_async else OpenAI)(api_key="test", base_url=url, max_retries=0)

    async def result(self, value):
        return await value if self.is_async else value

    async def create(self, *replies, **kwargs):
        self.server.replies += replies
        return await self.result(self.client.responses.create(**{"model": "gpt-4o", "input": "Hello", **kwargs}))

    async def retrieve(self, *replies, response_id="resp_1", **kwargs):
        self.server.replies += replies
        return await self.result(self.client.responses.retrieve(response_id, **kwargs))

    async def cancel(self, *replies):
        if not hasattr(self.client.responses, "cancel"):
            responses_wrappers.responses.clear()
            pytest.skip("this openai version cannot cancel a response")
        self.server.replies += replies
        return await self.result(self.client.responses.cancel("resp_1"))

    async def read(self, stream):
        return [event async for event in stream] if self.is_async else list(stream)


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def api(request, server, instrument_legacy, monkeypatch):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "true")
    responses_wrappers.responses.clear()
    server.replies = []
    yield Api(server, request.param)
    # Whatever a test did, nothing that has ended may stay.
    assert responses_wrappers.responses == {}


@pytest.fixture
def only_span(span_exporter):
    def get():
        (span,) = span_exporter.get_finished_spans()
        return span

    return get


@pytest.mark.parametrize("kwargs", [{}, {"tools": TOOLS}], ids=["no tools", "tools"])
async def test_background_response_is_recorded_once(api, only_span, span_exporter, tracer_provider, kwargs):
    with tracer_provider.get_tracer("app").start_as_current_span("request") as parent:
        await api.create(QUEUED, instructions="Be brief", temperature=0.5, **BACKGROUND, **kwargs)
    for pending in (QUEUED, QUEUED, IN_PROGRESS):
        assert (await api.retrieve(pending)).status == pending["status"]
    assert [s.name for s in span_exporter.get_finished_spans()] == ["request"]
    span_exporter.clear()

    assert (await api.retrieve(COMPLETED)).output_text == "Hi there"
    assert (await api.retrieve(COMPLETED)).output_text == "Hi there"  # reading it again is not another call

    span = only_span()
    assert span.status.status_code is StatusCode.OK
    assert span.parent.span_id == parent.get_span_context().span_id
    # The exporter drops a whole batch over a start time that is not an integer.
    assert isinstance(span.start_time, int)
    attributes = span.attributes
    assert attributes["gen_ai.prompt.0.content"] == "Be brief"
    assert attributes["gen_ai.prompt.1.content"] == "Hello"
    assert attributes["gen_ai.completion.0.content"] == "Hi there"
    assert attributes["gen_ai.request.model"] == "gpt-4o"
    assert attributes["gen_ai.request.temperature"] == 0.5
    assert attributes["gen_ai.response.model"] == "gpt-4o-2024-08-06"
    assert attributes["gen_ai.usage.input_tokens"] == 10
    assert attributes["gen_ai.usage.output_tokens"] == 5


@pytest.mark.parametrize("how", ["direct", "streamed", "background"])
@pytest.mark.parametrize(
    "ended, status, text",
    [
        (COMPLETED, StatusCode.OK, "Hi there"),
        (INCOMPLETE, StatusCode.OK, "Hi th"),
        (CANCELLED, StatusCode.OK, None),
        (FAILED, StatusCode.ERROR, None),
    ],
    ids=lambda value: value["status"] if isinstance(value, dict) else "",
)
async def test_every_outcome_is_recorded_once_and_the_same(api, only_span, how, ended, status, text):
    if how == "direct":
        await api.create(ended)
    elif how == "streamed":
        await api.read(await api.create(streamed(ended, text), stream=True))
    else:
        await api.create(QUEUED, **BACKGROUND)
        await api.retrieve(ended)

    span = only_span()
    assert span.status.status_code is status
    # The app's next call repeats the input of a response that did not complete.
    records_input = ended is COMPLETED or how == "streamed"
    assert span.attributes.get("gen_ai.prompt.0.content") == ("Hello" if records_input else None)
    assert span.attributes.get("gen_ai.completion.0.content") == text
    assert span.attributes.get("gen_ai.usage.total_tokens", span.attributes.get("llm.usage.total_tokens")) == (
        15 if text else None
    )
    outcome = None if ended is COMPLETED else ended["status"]
    assert span.attributes.get("llm.response.finish_reason") == outcome
    if ended is FAILED:
        assert span.status.description == "it broke"
        assert span.attributes["error.type"] == "server_error"
        assert json.loads(span.attributes["llm.response.error"]) == {"code": "server_error", "message": "it broke"}


async def test_failure_message_is_left_out_with_content_tracing_off(api, only_span, monkeypatch):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")
    await api.create(FAILED)
    assert only_span().status.description == "server_error"
    assert "it broke" not in str(dict(only_span().attributes))


async def test_exception_message_is_left_out_with_content_tracing_off(api, only_span, monkeypatch):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")
    with pytest.raises(openai.BadRequestError, match="it broke"):
        await api.create((400, {"error": {"message": "it broke"}}))
    span = only_span()
    assert span.status.description == span.attributes["error.type"] == "BadRequestError"
    assert span.events == ()


@pytest.mark.parametrize("allowed", [False, True])
async def test_content_policy_is_the_one_of_the_request(api, only_span, monkeypatch, allowed):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")

    async def with_override(value, call):
        token = context_api.attach(context_api.set_value("override_enable_content_tracing", value))
        try:
            return await call
        finally:
            context_api.detach(token)

    await with_override(allowed, api.create(QUEUED, **BACKGROUND))
    await with_override(not allowed, api.retrieve(COMPLETED))
    assert only_span().attributes.get("gen_ai.prompt.0.content") == ("Hello" if allowed else None)
    assert only_span().attributes.get("gen_ai.completion.0.content") == ("Hi there" if allowed else None)


@pytest.mark.parametrize("allowed", [False, True])
async def test_failure_message_follows_the_policy_of_the_request(api, only_span, monkeypatch, allowed):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, str(allowed).lower())
    await api.create(QUEUED, **BACKGROUND)
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, str(not allowed).lower())
    await api.retrieve(FAILED)
    assert only_span().status.description == ("it broke" if allowed else "server_error")


class DecidesContent(SpanProcessor):
    """Allows or denies content when a span starts, as Moda's allow-list does."""

    def __init__(self, allowed):
        self.allowed = allowed

    def on_start(self, span, parent_context=None):
        context_api.attach(context_api.set_value("override_enable_content_tracing", self.allowed))


@pytest.mark.parametrize("how", ["direct", "streamed", "background", "raises"])
@pytest.mark.parametrize("allowed", [False, True])
async def test_content_policy_decided_when_the_span_starts(
    api, only_span, monkeypatch, tracer_provider, how, allowed
):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")
    processors = tracer_provider._active_span_processor
    monkeypatch.setattr(processors, "_span_processors", (DecidesContent(allowed), *processors._span_processors))
    token = None
    if not allowed:  # an earlier request was allowed
        token = context_api.attach(context_api.set_value("override_enable_content_tracing", True))
    try:
        if how == "direct":
            await api.create(reply("failed", "Secret", error=FAILED["error"]))
        elif how == "streamed":
            await api.read(await api.create(streamed(FAILED, "Secret"), stream=True))
        elif how == "background":
            await api.create(QUEUED, **BACKGROUND)
            context_api.attach(context_api.set_value("override_enable_content_tracing", not allowed))
            await api.retrieve(reply("failed", "Secret", error=FAILED["error"]))
        else:
            with pytest.raises(openai.BadRequestError):
                await api.create((400, {"error": {"message": "it broke"}}))
    finally:
        context_api.attach(context_api.set_value("override_enable_content_tracing", None))
        if token:
            context_api.detach(token)

    span = only_span()
    exported = str([dict(span.attributes), span.status.description, [dict(e.attributes) for e in span.events]])
    if how in ("streamed", "raises"):
        assert ("Hello" in exported) is allowed
    assert ("it broke" in exported) is allowed
    if how != "raises":
        assert ("Secret" in exported) is allowed


@pytest.mark.parametrize(
    "options",
    [
        {"base_url": "http://127.0.0.1:{port}/other/"},
        {"base_url": "http://other:login@127.0.0.1:{port}/"},
        {"api_key": "other"},
        {"organization": "other"},
        {"default_headers": {"Authorization": "Bearer other"}},
    ],
    ids=["path", "login", "key", "organization", "headers"],
)
async def test_same_response_id_in_two_accounts(api, server, span_exporter, options):
    if "base_url" in options:
        options = {"base_url": options["base_url"].format(port=server.server_port)}
    other = Api(server, api.is_async)
    other.client = other.client.with_options(**options)
    await api.create(QUEUED, input="First", **BACKGROUND)
    await other.create(QUEUED, input="Second", **BACKGROUND)
    pending = str(responses_wrappers.responses.keys())
    assert "Bearer other" not in pending and "other:login" not in pending
    await other.retrieve(reply("completed", "Answer 2"))
    await api.retrieve(reply("completed", "Answer 1"))
    seen = [
        (s.attributes["gen_ai.prompt.0.content"], s.attributes["gen_ai.completion.0.content"])
        for s in span_exporter.get_finished_spans()
    ]
    assert seen == [("Second", "Answer 2"), ("First", "Answer 1")]


async def test_response_collected_with_another_client_of_the_same_account(api, server, only_span):
    await api.create(QUEUED, **BACKGROUND)
    for answer in (QUEUED, IN_PROGRESS, COMPLETED):
        await Api(server, api.is_async).retrieve(answer)
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"


async def test_key_that_changes_between_polls(api, only_span):
    keys = iter(["key 1", "key 2", "key 3"])

    async def async_key():
        return next(keys)

    try:
        api.client = type(api.client)(
            api_key=async_key if api.is_async else lambda: next(keys), base_url=api.client.base_url, max_retries=0
        )
        await api.create(QUEUED, **BACKGROUND)
    except (TypeError, openai.OpenAIError):
        pytest.skip("this openai version takes no function as a key")
    if not getattr(api.client, "_api_key_provider", None):
        responses_wrappers.responses.clear()
        pytest.skip("this openai version takes no function as a key")
    await api.retrieve(IN_PROGRESS)
    await api.retrieve(COMPLETED)
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"


async def test_cancel_is_recorded_once(api, only_span):
    await api.create(QUEUED, **BACKGROUND)
    assert (await api.cancel(IN_PROGRESS)).status == "in_progress"  # accepted, not cancelled yet
    assert (await api.cancel(CANCELLED)).status == "cancelled"
    await api.retrieve(CANCELLED)
    assert only_span().attributes["llm.response.finish_reason"] == "cancelled"
    assert isinstance(only_span().start_time, int)


async def test_failed_poll_reaches_the_app_and_the_next_one_is_recorded(api, only_span):
    await api.create(QUEUED, **BACKGROUND)
    with pytest.raises(openai.InternalServerError, match="try again"):
        await api.retrieve((500, {"error": {"message": "try again"}}))
    await api.retrieve(COMPLETED)
    assert only_span().status.status_code is StatusCode.OK


async def test_provider_error_reaches_the_app_unchanged(api, only_span):
    with pytest.raises(openai.BadRequestError, match="bad request here"):
        await api.create((400, {"error": {"message": "bad request here"}}))
    assert only_span().attributes["error.type"] == "BadRequestError"
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"


async def test_background_stream_can_be_left_and_collected_later(api, only_span):
    start = Events(streamed(COMPLETED, "Hi", background=True)[:2])
    await api.read(await api.create(start, stream=True, **BACKGROUND))
    await api.retrieve(COMPLETED)
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"


@pytest.mark.parametrize("mapping", [dict, UserDict])
async def test_background_stream_whose_events_do_not_say_so(api, only_span, mapping):
    # Only the request, through `extra_body`, says that it runs in the background.
    start, extra_body = Events(streamed(COMPLETED, "Hi")[:2]), mapping(background=True)
    await api.read(await api.create(start, stream=True, extra_body=extra_body))
    await api.retrieve(COMPLETED)
    assert only_span().status.status_code is StatusCode.OK
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"
    assert only_span().attributes["gen_ai.usage.input_tokens"] == 10


async def first_events(api, stream, count):
    if api.is_async:
        return [await stream.__anext__() for _ in range(count)]
    return [next(stream) for _ in range(count)]


async def test_background_response_collected_while_its_stream_is_open(api, only_span):
    stream = await api.create(streamed(COMPLETED, "Hi", background=True), stream=True, **BACKGROUND)
    await first_events(api, stream, 1)
    await api.retrieve(COMPLETED)
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"
    await api.read(stream)  # sees it end too, too late
    only_span()


async def test_broken_background_stream_that_is_never_collected(api, only_span, monkeypatch):
    start = streamed(COMPLETED, "Hi", background=True)[:2]
    broken = Events(start + [{"type": "response.broken", "error": {"message": "cut"}}])
    stream = await api.create(broken, stream=True, **BACKGROUND)
    with pytest.raises(openai.APIError, match="cut"):
        await api.read(stream)
    await api.retrieve(IN_PROGRESS)  # does not say that the stream did not break
    monkeypatch.setattr(responses_wrappers, "MAX_PENDING_RESPONSES", 1)
    await api.create(reply("queued", response_id="resp_2"), **BACKGROUND)
    responses_wrappers.responses.clear()
    assert only_span().status.status_code is StatusCode.ERROR
    assert only_span().status.description == "cut"
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi"


async def test_stream_is_recorded_at_its_last_event(api, only_span):
    stream = await api.create(streamed(COMPLETED, "Hi there"), stream=True)
    await first_events(api, stream, 3)
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"
    await api.read(stream)
    only_span()


async def test_stream_that_stops_without_an_ending(api, only_span):
    await api.read(await api.create(Events(streamed(COMPLETED, "Hi")[:2]), stream=True))
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi"
    assert only_span().attributes["llm.response.finish_reason"] == "in_progress"
    assert only_span().attributes["error.type"] == "stream_interrupted"
    assert only_span().status.status_code is StatusCode.ERROR


async def test_stream_that_stops_before_its_first_event(api, only_span):
    assert await api.read(await api.create(Events(), stream=True)) == []
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"
    assert only_span().attributes["error.type"] == "stream_interrupted"
    assert only_span().status.status_code is StatusCode.ERROR


@pytest.mark.parametrize("still_open", [False, True])
async def test_streamed_text_is_kept_when_the_response_fails_later(api, only_span, still_open):
    stream = await api.create(streamed(COMPLETED, "Hi", background=True), stream=True, **BACKGROUND)
    await first_events(api, stream, 2)
    if not still_open:
        await api.result(stream.close())
    await api.retrieve(FAILED)
    assert only_span().status.status_code is StatusCode.ERROR
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi"


@pytest.mark.parametrize("failure_seen_by", ["stream", "poll"])
async def test_text_of_a_resumed_stream_is_joined(api, only_span, failure_seen_by):
    def delta(number, text):
        event = streamed(COMPLETED, text)[1]
        return {**event, "sequence_number": number}

    created = streamed(COMPLETED, background=True)[0]
    failed = {"type": "response.failed", "response": FAILED, "sequence_number": 4}
    await api.read(await api.create(Events([created, delta(1, "One "), delta(2, "two ")]), stream=True, **BACKGROUND))
    # The second event comes again.
    rest = [delta(2, "two "), delta(3, "three")] + ([failed] if failure_seen_by == "stream" else [])
    try:
        stream = await api.retrieve(Events(rest), stream=True)
    except TypeError:
        responses_wrappers.responses.clear()
        pytest.skip("this openai version cannot retrieve a stream")
    await api.read(stream)
    if failure_seen_by == "poll":
        await api.retrieve(FAILED)
    assert only_span().status.description == "it broke"
    assert only_span().attributes["gen_ai.completion.0.content"] == "One two three"


async def test_stream_that_the_app_closes_early(api, only_span):
    stream = await api.create(streamed(COMPLETED, "Hi"), stream=True)
    await first_events(api, stream, 2)
    await api.result(stream.close())
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi"
    assert "llm.response.finish_reason" not in only_span().attributes


async def test_background_response_collected_by_stream(api, only_span):
    await api.create(QUEUED, **BACKGROUND)
    try:
        cut_off = await api.retrieve(Events(streamed(COMPLETED, "Hi")[:2]), stream=True)
    except TypeError:
        responses_wrappers.responses.clear()
        pytest.skip("this openai version cannot retrieve a stream")
    await api.read(cut_off)
    # Resumed after the first events, so only the last one has the whole text.
    await api.read(await api.retrieve(Events(streamed(COMPLETED)[1:]), stream=True))
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"


async def test_stream_that_breaks_keeps_the_prompt_and_the_text_so_far(api, only_span):
    broken = Events(streamed(COMPLETED, "Hi")[:2] + [{"type": "response.broken", "error": {"message": "cut"}}])
    stream = await api.create(broken, stream=True)
    with pytest.raises(openai.APIError, match="cut"):
        await api.read(stream)
    assert only_span().status.status_code is StatusCode.ERROR
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi"


async def test_polls_from_many_threads_record_one_span(server, api, only_span):
    await api.create(QUEUED, **BACKGROUND)
    server.replies += [COMPLETED] * 16
    client = OpenAI(api_key="test", base_url=str(api.client.base_url), max_retries=0)
    with ThreadPoolExecutor(8) as pool:
        assert len(list(pool.map(client.responses.retrieve, ["resp_1"] * 16))) == 16
    only_span()


async def test_late_answer_to_a_poll_does_not_change_the_outcome(server, api, only_span, monkeypatch):
    await api.create(QUEUED, **BACKGROUND)
    client = OpenAI(api_key="test", base_url=str(api.client.base_url), max_retries=0)
    waiting, go_on = threading.Event(), threading.Event()
    read, set_data_attributes = responses_wrappers._read, responses_wrappers.set_data_attributes

    def slow_read(response, *args):
        if response.status == "queued":
            waiting.set()
            assert go_on.wait(10)
        return read(response, *args)

    def let_the_other_poll_finish(*args):
        go_on.set()
        late.result(10)
        set_data_attributes(*args)

    monkeypatch.setattr(responses_wrappers, "_read", slow_read)
    monkeypatch.setattr(responses_wrappers, "set_data_attributes", let_the_other_poll_finish)
    with ThreadPoolExecutor(1) as pool:
        server.replies.append(QUEUED)
        late = pool.submit(client.responses.retrieve, "resp_1")
        assert waiting.wait(10)
        await api.retrieve(FAILED)
    assert only_span().status.description == "it broke"
    assert only_span().attributes["llm.response.finish_reason"] == "failed"


async def test_uncollected_background_responses_are_bounded(api, span_exporter, monkeypatch):
    monkeypatch.setattr(responses_wrappers, "MAX_PENDING_RESPONSES", 2)
    for i in range(5):
        await api.create(reply("queued", response_id=f"resp_{i}"), input=f"Question {i}", **BACKGROUND)
    assert [response_id for _, response_id in responses_wrappers.responses] == ["resp_3", "resp_4"]

    spans = span_exporter.get_finished_spans()
    assert [s.attributes["gen_ai.response.id"] for s in spans] == ["resp_0", "resp_1", "resp_2"]
    assert {s.attributes["llm.response.finish_reason"] for s in spans} == {"queued"}

    for i in (0, 3, 4):
        await api.retrieve(reply("completed", "Hi", response_id=f"resp_{i}"), response_id=f"resp_{i}")
    assert len(span_exporter.get_finished_spans()) == 5


async def test_response_from_another_process_is_left_alone(api, span_exporter):
    assert (await api.retrieve(COMPLETED)).output_text == "Hi there"
    assert span_exporter.get_finished_spans() == ()


async def test_previous_response_id_chain(api, span_exporter):
    first = await api.create(reply("completed", output=[FUNCTION_CALL]), tools=TOOLS)
    result = {"type": "function_call_output", "call_id": first.output[0].call_id, "output": "18C"}
    second = reply("completed", "It is 18C", response_id="resp_2", previous_response_id="resp_1")
    assert (await api.create(second, input=[result], previous_response_id=first.id)).id == "resp_2"

    call, answer = (s.attributes for s in span_exporter.get_finished_spans())
    assert call["gen_ai.completion.0.tool_calls.0.id"] == "call_1"
    assert not [name for name in answer if name.startswith("gen_ai.prompt.")]
    assert answer["gen_ai.completion.0.content"] == "It is 18C"


async def test_tool_calls_and_results_in_the_input_are_left_out(api, only_span):
    items = [
        {"role": "user", "content": "Weather?"},
        FUNCTION_CALL,
        {"type": "function_call_output", "call_id": "call_1", "output": "18C"},
        {"role": "user", "content": "And tomorrow?"},
    ]
    await api.create(reply("completed", output=[FUNCTION_CALL]), input=items, tools=TOOLS)

    attributes = only_span().attributes
    prompts = {name: value for name, value in attributes.items() if name.startswith("gen_ai.prompt.")}
    assert prompts == {
        "gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": "Weather?",
        "gen_ai.prompt.1.role": "user", "gen_ai.prompt.1.content": "And tomorrow?",
    }
    assert attributes["gen_ai.completion.0.tool_calls.0.id"] == "call_1"


async def test_tool_calls_and_results_in_the_input_once_they_are_recorded(api, only_span, monkeypatch):
    monkeypatch.setattr(responses_wrappers, "UNRECORDED_INPUT_TYPES", ())
    image = {"type": "input_image", "image_url": "https://example.com/a.png"}
    file = {"type": "input_file", "file_url": "https://example.com/a.pdf"}
    items = [
        {"role": "user", "content": "Weather?"},
        FUNCTION_CALL,
        {"type": "function_call_output", "call_id": "call_1", "output": "18C"},
        {"type": "function_call_output", "call_id": "call_2", "output": ""},
        {
            "type": "function_call_output", "call_id": "call_3",
            "output": [{"type": "input_text", "text": "map"}, image, file],
        },
    ]
    sent = copy.deepcopy(items)
    await api.create(COMPLETED, input=sent)
    assert sent == items  # it belongs to the app

    attributes = only_span().attributes
    assert attributes["gen_ai.prompt.0.content"] == "Weather?"
    assert attributes["gen_ai.prompt.1.role"] == "assistant"
    assert attributes["gen_ai.prompt.1.tool_calls.0.id"] == "call_1"
    assert attributes["gen_ai.prompt.1.tool_calls.0.name"] == "get_weather"
    assert attributes["gen_ai.prompt.1.tool_calls.0.arguments"] == '{"city": "Paris"}'
    assert attributes["gen_ai.prompt.2.role"] == "tool"
    assert attributes["gen_ai.prompt.2.tool_call_id"] == "call_1"
    assert attributes["gen_ai.prompt.2.content"] == "18C"
    assert json.loads(attributes["gen_ai.prompt.3.content"]) == [
        {"type": "tool_result", "tool_use_id": "call_2", "content": ""}
    ]
    (block,) = json.loads(attributes["gen_ai.prompt.4.content"])
    assert block["tool_use_id"] == "call_3"
    assert block["content"][0] == {"type": "text", "text": "map"}
    assert block["content"][1]["image_url"] == image["image_url"]
    assert block["content"][2]["file_url"] == file["file_url"]


async def test_output_items_without_ids_are_all_recorded(api, only_span):
    calls = [{**FUNCTION_CALL, "id": None, "call_id": call_id} for call_id in ("call_1", "call_2")]
    await api.create(reply("completed", output=calls))
    assert only_span().attributes["gen_ai.completion.0.tool_calls.0.id"] == "call_1"
    assert only_span().attributes["gen_ai.completion.0.tool_calls.1.id"] == "call_2"


@pytest.mark.parametrize("stream", [False, True])
async def test_reasoning_none(api, only_span, stream):
    result = await api.create(streamed(COMPLETED) if stream else COMPLETED, reasoning=None, stream=stream)
    if stream:
        await api.read(result)
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"


async def test_request_without_input(api, only_span):
    # A stored prompt can hold the whole input. Old versions of openai require the argument.
    await api.create(COMPLETED, input=None)
    assert only_span().attributes["gen_ai.completion.0.content"] == "Hi there"


async def test_responses_that_the_app_reads_itself(api, server, span_exporter):
    kwargs = {"model": "gpt-4o", "input": "Hello"}
    server.replies += [COMPLETED, streamed(COMPLETED, "Hi there"), COMPLETED]

    raw = await api.result(api.client.responses.with_raw_response.create(**kwargs))
    assert raw.parse().output_text == "Hi there"

    raw = await api.result(api.client.responses.with_raw_response.create(**kwargs, stream=True))
    assert len(await api.read(raw.parse())) == 3

    if api.is_async:
        async with api.client.responses.with_streaming_response.create(**kwargs) as response:
            assert (await response.json())["id"] == "resp_1"
    else:
        with api.client.responses.with_streaming_response.create(**kwargs) as response:
            assert response.json()["id"] == "resp_1"

    spans = span_exporter.get_finished_spans()
    assert [s.attributes["gen_ai.prompt.0.content"] for s in spans] == ["Hello"] * 3
    assert [s.attributes.get("gen_ai.completion.0.content") for s in spans] == ["Hi there", None, None]


async def test_body_that_is_not_a_response(api, only_span):
    assert await api.create("<html>") == "<html>"
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"


async def test_request_that_does_not_fit_the_types_is_still_recorded(api, only_span):
    with pytest.raises(openai.BadRequestError):
        await api.create((400, {"error": {"message": "bad"}}), instructions=[{"role": "user"}])
    assert only_span().attributes["error.type"] == "BadRequestError"
    assert only_span().attributes["gen_ai.prompt.0.content"] == "Hello"


@pytest.mark.parametrize(
    "broken",
    ["_capture_conversation_ids", "_set_request_attributes", "_traced_request", "_add_response", "set_data_attributes",
     "_set_outcome", "_field"],
)
async def test_instrumentation_never_raises_into_the_app(api, monkeypatch, broken):
    def fail(*args, **kwargs):
        raise RuntimeError("instrumentation bug")

    monkeypatch.setattr(Config, "exception_logger", fail)  # the app's own, and no safer
    monkeypatch.setattr(responses_wrappers, broken, fail)
    assert (await api.create(COMPLETED)).output_text == "Hi there"
    assert len(await api.read(await api.create(streamed(COMPLETED, "Hi there"), stream=True))) == 3
    await api.create(QUEUED, **BACKGROUND)
    assert (await api.retrieve(COMPLETED)).output_text == "Hi there"
    with pytest.raises(openai.BadRequestError):
        await api.create((400, {"error": {"message": "bad"}}))
    responses_wrappers.responses.clear()
