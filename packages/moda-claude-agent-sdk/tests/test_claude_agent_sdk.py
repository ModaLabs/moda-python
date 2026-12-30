"""Runs the installed Claude Agent SDK against a stand-in for the CLI (`fake_cli.py`).

`project.json` runs this file with the newest SDK and with the oldest one, whose
messages have no message ID, token counts or session ID.
"""

import asyncio
import contextlib
import gc
import json
import weakref

import claude_agent_sdk
import pytest
from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, ResultMessage
from claude_agent_sdk import query as imported_before_moda_started
from fake_cli import (
    MODEL,
    SESSION,
    assistant,
    init,
    message_delta,
    message_start,
    result,
    text,
    text_delta,
    thinking,
    tool_result,
    tool_use,
    usage,
    user,
)
from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import suppress_instrumentation
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import StatusCode

FIELDS = AssistantMessage.__dataclass_fields__
needs_message_ids = pytest.mark.skipif("message_id" not in FIELDS, reason="this SDK gives no message ID")
needs_message_tokens = pytest.mark.skipif("usage" not in FIELDS, reason="this SDK gives no tokens per message")

OPTIONS = ClaudeAgentOptions(model="sonnet")


def turn(n=1):
    """What the CLI prints for a turn with one tool call: a line per content block, and
    an output count that is a placeholder until the end."""
    a, b, tool = f"msg_{n}a", f"msg_{n}b", f"toolu_{n}"
    first, second = usage(12, 1800, 200, 1), usage(9, 2000, 60, 1)
    return [
        init(),
        assistant(a, thinking(f"THINKING_{n}"), tokens=first),
        assistant(a, text(f"LOOKING_{n}"), tokens=first),
        assistant(a, tool_use(tool, "find_tent", q=f"INPUT_{n}"), tokens=first),
        tool_result(tool, [text(f"OUTPUT_{n}")]),
        assistant(b, text(f"ANSWER_{n}"), tokens=second),
        result(usage(21, 3800, 260, 95), result=f"ANSWER_{n}"),
    ]


async def ask(client, prompt):
    await client.query(prompt)
    return await read(client)


async def read(client):
    return [message async for message in client.receive_response()]


async def first_messages(stream, count):
    """Read `count` messages and stop, as `break` in an `async for` does."""
    async for _ in stream:
        count -= 1
        if not count:
            break
    del stream
    await asyncio.sleep(0.01)  # for the event loop to close it


def attributes(exporter, name=None):
    spans = [span for span in exporter.get_finished_spans() if name is None or span.name == name]
    return [dict(span.attributes) for span in sorted(spans, key=lambda span: span.attributes["moda.message_order"])]


def messages(exporter):
    """Every recorded message, in order, as (role, content)."""
    found = []
    for span in attributes(exporter):
        for kind in ("prompts", "completions"):
            i = 0
            while f"llm.{kind}.{i}.role" in span:
                content = span[f"llm.{kind}.{i}.content"]
                with contextlib.suppress(ValueError):
                    content = json.loads(content)
                found.append((span[f"llm.{kind}.{i}.role"], content))
                i += 1
    return found


def total(exporter, name):
    return sum(span.get(f"gen_ai.usage.{name}", 0) for span in attributes(exporter))


def totals(exporter):
    names = ("input_tokens", "cache_read.input_tokens", "cache_creation.input_tokens", "output_tokens")
    return tuple(total(exporter, name) for name in names)


def conversation(n=1, prompt="find a tent"):
    call = {"type": "tool_use", "id": f"toolu_{n}", "name": "find_tent", "input": {"q": f"INPUT_{n}"}}
    output = {"type": "tool_result", "tool_use_id": f"toolu_{n}", "content": [text(f"OUTPUT_{n}")], "is_error": False}
    reply = [{"type": "thinking", "thinking": f"THINKING_{n}"}, text(f"LOOKING_{n}"), call]
    return [("user", prompt), ("assistant", reply), ("tool", [output]), ("assistant", f"ANSWER_{n}")]


# Every way to read an answer


async def with_receive_response(prompt):
    async with ClaudeSDKClient(OPTIONS) as client:
        return await ask(client, prompt)


async def with_receive_messages(prompt):
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query(prompt)
        seen = []
        async for message in client.receive_messages():
            seen.append(message)
            if isinstance(message, ResultMessage):
                return seen


async def with_query_function(prompt):
    return [message async for message in imported_before_moda_started(prompt=prompt, options=OPTIONS)]


async def with_module_query(prompt):
    return [message async for message in claude_agent_sdk.query(prompt=prompt, options=OPTIONS)]


@pytest.mark.parametrize(
    "read_answer", [with_receive_response, with_receive_messages, with_query_function, with_module_query]
)
async def test_records_the_whole_turn_once(instrumentor, span_exporter, cli, read_answer):
    cli.turns = [turn()]
    seen = await read_answer("find a tent")

    assert [type(message).__name__ for message in seen] == [
        "SystemMessage",
        *["AssistantMessage"] * 3,
        "UserMessage",
        "AssistantMessage",
        "ResultMessage",
    ]
    assert messages(span_exporter) == conversation()
    assert totals(span_exporter) == (4081, 3800, 260, 95)


async def test_span_attributes(instrumentor, span_exporter, cli):
    cli.turns = [turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "find a tent")

    first, tool, last = attributes(span_exporter)
    assert [span.name for span in span_exporter.get_finished_spans()].count("claude_agent.chat") == 2
    for span in (first, last):
        assert span["gen_ai.system"] == "Anthropic"
        assert span["llm.request.type"] == "chat"
        # The model that answered, not the alias in the options.
        assert span["gen_ai.request.model"] == span["gen_ai.response.model"] == MODEL
    assert last["claude_agent.num_turns"] == 2
    assert last["claude_agent.tool_call_count"] == 1
    # Not a model call, so nothing that would make Moda count it as one.
    assert not [name for name in tool if name.startswith(("gen_ai.", "llm.request", "llm.usage"))]
    assert {span["claude_agent.session_id"] for span in (first, tool, last)} == {SESSION}
    if "message_id" in FIELDS:
        assert (first["gen_ai.response.id"], last["gen_ai.response.id"]) == ("msg_1a", "msg_1b")
        assert last["gen_ai.response.finish_reasons"] == ("end_turn",)


async def test_messages_have_their_own_second_and_times_that_follow_each_other(instrumentor, span_exporter, cli):
    """Moda drops the second of two tool calls that share a conversation and a second."""
    steps = [
        line
        for n in range(4)
        for line in (assistant(f"msg_{n}", tool_use(f"toolu_{n}", command="ls")), tool_result(f"toolu_{n}", "same"))
    ]
    cli.turns = [[init(), *steps, assistant("msg_end", text("done")), result()]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "go")

    spans = sorted(span_exporter.get_finished_spans(), key=lambda span: span.attributes["moda.message_order"])
    assert len(spans) == 9
    assert len({span.attributes["moda.message_order"] for span in spans}) == 9
    ends = [span.end_time // 1_000_000 for span in spans]
    assert ends == sorted(set(ends))
    assert all(span.start_time <= span.end_time for span in spans)


async def test_no_parent_span_is_added_and_the_apps_own_is_kept(instrumentor, span_exporter, tracer_provider, cli):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "one")
        assert [span.parent for span in span_exporter.get_finished_spans()] == [None] * 3
        span_exporter.clear()
        with tracer_provider.get_tracer("app").start_as_current_span("request") as request:
            await ask(client, "two")
    parents = {s.parent.span_id for s in span_exporter.get_finished_spans() if s.name != "request"}
    assert parents == {request.get_span_context().span_id}


# Tokens


@needs_message_tokens
async def test_each_message_has_its_input_tokens_and_the_last_has_the_rest(instrumentor, span_exporter, cli):
    cli.turns = [turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    first, last = attributes(span_exporter, "claude_agent.chat")
    assert first["gen_ai.usage.input_tokens"] == 2012
    assert first["gen_ai.usage.cache_read.input_tokens"] == 1800
    assert "gen_ai.usage.output_tokens" not in first  # the CLI said 1, a placeholder
    assert last["gen_ai.usage.input_tokens"] == 2069
    assert last["gen_ai.usage.output_tokens"] == 95
    assert last["llm.usage.total_tokens"] == 2164


async def test_tokens_of_each_turn_are_its_own(instrumentor, span_exporter, cli):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "one")
        await ask(client, "two")
    assert totals(span_exporter) == (4081 * 2, 3800 * 2, 260 * 2, 95 * 2)


@needs_message_tokens
async def test_early_break_keeps_what_was_seen(instrumentor, span_exporter, cli):
    cli.turns = [turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("find a tent")
        await first_messages(client.receive_response(), 4)
    assert messages(span_exporter) == conversation()[:2]
    assert totals(span_exporter) == (2012, 1800, 200, 1)
    assert len(span_exporter.get_finished_spans()) == 1
    assert span_exporter.get_finished_spans()[0].status.status_code == StatusCode.OK


async def test_an_early_break_is_recorded_without_a_disconnect(instrumentor, span_exporter, cli):
    cli.turns = [turn()]
    client = ClaudeSDKClient(OPTIONS)
    await client.connect()
    await client.query("find a tent")
    await first_messages(client.receive_response(), 4)
    transport = client._transport
    client._query = None
    del client
    for _ in range(500):  # the event loop closes the stream when it gets to it
        gc.collect()
        if span_exporter.get_finished_spans():
            break
        await asyncio.sleep(0.01)
    assert messages(span_exporter) == conversation()[:2]
    await transport.close()


@pytest.mark.parametrize("stop_after", range(1, 7))
async def test_the_rest_of_a_turn_can_be_read_later(instrumentor, span_exporter, cli, stop_after):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("one")
        await first_messages(client.receive_response(), stop_after)
        await read(client)
        assert messages(span_exporter) == conversation(1, "one")
        assert totals(span_exporter) == (4081, 3800, 260, 95)
        span_exporter.clear()
        await ask(client, "two")
    assert messages(span_exporter) == conversation(2, "two")
    assert totals(span_exporter) == (4081, 3800, 260, 95)


def partial_turn():
    return [
        init(),
        message_start("msg_a", usage(12, 1800, 200, 1)),
        text_delta("LOOKING"),
        assistant("msg_a", text("LOOKING"), tokens=usage(12, 1800, 200, 1)),
        assistant("msg_a", tool_use("toolu_1", command="ls"), tokens=usage(12, 1800, 200, 1)),
        message_delta(40, "tool_use"),
        tool_result("toolu_1", "OUTPUT"),
        message_start("msg_b", usage(9, 2000, 60, 1)),
        text_delta("ANS"),
        text_delta("WER"),
        assistant("msg_b", text("ANSWER"), tokens=usage(9, 2000, 60, 1)),
        message_delta(55),
        result(usage(21, 3800, 260, 95)),
    ]


async def test_partial_messages_are_not_recorded_twice(instrumentor, span_exporter, cli):
    cli.turns = [partial_turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    assert [role for role, _ in messages(span_exporter)] == ["user", "assistant", "tool", "assistant"]
    assert messages(span_exporter)[-1] == ("assistant", "ANSWER")
    first, last = attributes(span_exporter, "claude_agent.chat")
    assert (first["gen_ai.usage.input_tokens"], first["gen_ai.usage.output_tokens"]) == (2012, 40)
    assert (last["gen_ai.usage.input_tokens"], last["gen_ai.usage.output_tokens"]) == (2069, 55)
    assert first["gen_ai.response.finish_reasons"] == ("tool_use",)


@pytest.mark.parametrize(
    "stop_after, replies, tokens",
    [
        (2, [], (2012, 1800, 200, 1)),  # nothing but the start of the first message
        (3, ["LOOKING"], (2012, 1800, 200, 1)),
        (8, ["LOOKING", "OUTPUT"], (4081, 3800, 260, 41)),  # and of the second
        (9, ["LOOKING", "OUTPUT", "ANS"], (4081, 3800, 260, 41)),
    ],
)
async def test_break_in_a_partial_message(instrumentor, span_exporter, cli, stop_after, replies, tokens):
    cli.turns = [partial_turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("x")
        await first_messages(client.receive_response(), stop_after)
    recorded = messages(span_exporter)
    assert recorded[0] == ("user", "x")
    assert len(recorded) == len(replies) + 1
    for (_, content), reply in zip(recorded[1:], replies):
        assert reply in str(content)
    assert totals(span_exporter) == tokens


@pytest.mark.parametrize("stop_after", range(1, 13))
async def test_the_rest_of_a_partial_message_can_be_read_later(instrumentor, span_exporter, cli, stop_after):
    cli.turns = [partial_turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("x")
        await first_messages(client.receive_response(), stop_after)
        await read(client)
    assert [role for role, _ in messages(span_exporter)] == ["user", "assistant", "tool", "assistant"]
    assert messages(span_exporter)[-1] == ("assistant", "ANSWER")
    assert totals(span_exporter) == (4081, 3800, 260, 95)


@pytest.mark.skipif(
    "wait_for_background_agents" not in ClaudeAgentOptions.__dataclass_fields__, reason="this SDK has no such option"
)
async def test_waiting_for_background_agents(instrumentor, span_exporter, cli):
    """`receive_response()` does not read through `receive_messages()` then."""
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(ClaudeAgentOptions(wait_for_background_agents=True)) as client:
        for n, prompt in ((1, "one"), (2, "two")):
            assert len(await ask(client, prompt)) == 7
            assert messages(span_exporter) == conversation(n, prompt)
            assert totals(span_exporter) == (4081, 3800, 260, 95)
            span_exporter.clear()


# Content off

SECRETS = ("SECRET", "find a tent", "THINKING", "LOOKING", "INPUT", "OUTPUT", "ANSWER", "find_tent", "reviewer")


def everything(exporter):
    return "\n".join(span.to_json() for span in exporter.get_finished_spans())


def failing_turns():
    return {
        "tool call": turn(),
        "partial": partial_turn(),
        "subagent": subagent_turn(),
        "api error": [
            init(),
            assistant("msg_e", text("SECRET api error"), model="<synthetic>", error="unknown"),
            result(is_error=True, api_error_status=400, result="SECRET api error"),
        ],
        "result error": [*turn()[:-1], result(subtype="error_max_turns", is_error=True, errors=["SECRET limit"])],
        "crash": [*turn()[:3], RuntimeError("SECRET stderr")],
        "no reply": [init(), result(result="SECRET result")],
    }


@pytest.mark.parametrize("case", ["tool call", "partial", "subagent", "api error", "result error", "crash", "no reply"])
async def test_no_text_is_sent_when_content_is_off(instrumentor, span_exporter, cli, monkeypatch, case):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [failing_turns()[case]]
    with contextlib.suppress(Exception):
        async with ClaudeSDKClient(OPTIONS) as client:
            await ask(client, "find a tent")

    sent = everything(span_exporter)
    assert not [secret for secret in SECRETS if secret in sent]
    assert messages(span_exporter) == []
    assert SESSION in sent
    assert {span.name for span in span_exporter.get_finished_spans()} == {"claude_agent.chat"}
    if case == "tool call":
        assert totals(span_exporter) == (4081, 3800, 260, 95)


async def test_the_same_turns_do_have_text_when_content_is_on(instrumentor, span_exporter, cli):
    for lines in failing_turns().values():
        cli.turns = [lines]
        with contextlib.suppress(Exception):
            async with ClaudeSDKClient(OPTIONS) as client:
                await ask(client, "find a tent")
    sent = everything(span_exporter)
    assert not [secret for secret in SECRETS if secret not in sent]


async def test_content_can_be_allowed_for_one_request(instrumentor, span_exporter, cli, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        token = context_api.attach(context_api.set_value("override_enable_content_tracing", True))
        await ask(client, "find a tent")
        context_api.detach(token)
        await ask(client, "SECRET")
    assert messages(span_exporter) == conversation()


# Errors


async def test_api_error(instrumentor, span_exporter, cli):
    cli.turns = [failing_turns()["api error"]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "SECRET api error"
    # The CLI's "<synthetic>" is not a model.
    assert span.attributes["gen_ai.request.model"] == "sonnet"
    if "api_error_status" in ResultMessage.__dataclass_fields__:
        assert span.attributes["error.type"] == "400"


async def test_error_result_marks_the_last_reply(instrumentor, span_exporter, cli):
    cli.turns = [[*turn()[:-1], result(subtype="error_max_turns", is_error=True, errors=["Reached the limit"])]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    chats = [span for span in span_exporter.get_finished_spans() if span.name == "claude_agent.chat"]
    assert [span.status.status_code for span in chats] == [StatusCode.OK, StatusCode.ERROR]
    assert chats[-1].attributes["error.type"] == "error_max_turns"
    if "errors" in ResultMessage.__dataclass_fields__:
        assert chats[-1].status.description == "Reached the limit"


@pytest.mark.parametrize("lines", [0, 1, 3])
async def test_exception_reaches_the_app_and_the_span(instrumentor, span_exporter, cli, lines):
    cli.turns = [[*turn()[:lines], RuntimeError("CLI died")]]
    with pytest.raises(Exception, match="CLI died") as raised:
        async for _ in imported_before_moda_started(prompt="find a tent", options=OPTIONS):
            pass
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert "CLI died" in span.status.description
    assert span.attributes["error.type"] == type(raised.value).__name__
    assert messages(span_exporter)[0] == ("user", "find a tent")


async def test_cancelling_is_not_an_error(instrumentor, span_exporter, cli):
    cli.turns = [turn()[:3]]  # then nothing more
    async with ClaudeSDKClient(OPTIONS) as client:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ask(client, "x"), 0.05)
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    assert [role for role, _ in messages(span_exporter)] == ["user", "assistant"]


async def test_a_prompt_without_an_answer_is_recorded_on_disconnect(instrumentor, span_exporter, cli):
    cli.turns = [[init()]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("never read")
    assert messages(span_exporter) == [("user", "never read")]


async def test_a_prompt_that_was_not_sent_is_not_recorded(instrumentor, span_exporter, cli):
    client = ClaudeSDKClient(OPTIONS)
    with pytest.raises(Exception, match="[Nn]ot connected"):
        await client.query("x")
    await client.connect()
    await client.disconnect()
    assert span_exporter.get_finished_spans() == ()


def with_client_query(prompts):
    async def run():
        async with ClaudeSDKClient(OPTIONS) as client:
            await client.query(prompts)

    return run()


async def with_connect(prompts):
    client = ClaudeSDKClient(OPTIONS)
    await client.connect(prompts)
    await asyncio.sleep(0.01)
    await client.disconnect()


@pytest.mark.parametrize("send", [with_client_query, with_connect])
async def test_a_streamed_prompt_that_fails_to_send_is_not_recorded(instrumentor, span_exporter, cli, send):
    async def prompts():
        yield user("sent")
        yield {**user("not sent"), "extra": object()}  # not JSON

    cli.turns = [[], []]
    with contextlib.suppress(TypeError):
        await send(prompts())
    assert messages(span_exporter) == [("user", "sent")]


async def test_a_prompt_given_to_connect_that_fails_is_not_recorded(instrumentor, span_exporter, cli, monkeypatch):
    async def write(self, data):
        raise OSError("closed")

    monkeypatch.setattr(cli, "write", write)
    client = ClaudeSDKClient(OPTIONS)
    with pytest.raises(Exception):
        await client.connect("lost")
    with contextlib.suppress(Exception):
        await client.disconnect()
    assert span_exporter.get_finished_spans() == ()


async def test_a_closed_recorder_is_not_kept(instrumentor, span_exporter, cli):
    cli.turns = [turn()]
    client = ClaudeSDKClient(OPTIONS)
    recorders = []
    for _ in range(3):
        await client.connect()
        recorders.append(weakref.ref(client._moda_recorder))
        await ask(client, "one")
        await client.disconnect()
    gc.collect()
    assert [recorder() for recorder in recorders] == [None] * 3
    assert messages(span_exporter) == conversation(1, "one") * 3


async def test_an_answer_that_is_only_in_the_result(instrumentor, span_exporter, cli):
    """The CLI answers some slash commands itself."""
    cli.turns = [[init(), result(result="Total cost: $0")]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "/cost")
    assert messages(span_exporter) == [("user", "/cost"), ("assistant", "Total cost: $0")]


async def test_a_failure_to_record_does_not_reach_the_app(instrumentor, tracer_provider, cli, monkeypatch):
    from opentelemetry.instrumentation.claude_agent_sdk import recorder

    def broken(*_):
        raise ValueError("broken")

    monkeypatch.setattr(recorder, "_next_order", broken)
    cli.turns = [turn()]
    assert len(await with_receive_response("x")) == 7


# Prompts


async def test_streamed_prompts(instrumentor, span_exporter, cli):
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}}

    async def prompts():
        yield user([text("what is this?"), image])

    for ask_with in (with_receive_response, with_query_function):
        span_exporter.clear()
        cli.turns = [turn()]
        await ask_with(prompts())
        assert messages(span_exporter) == conversation(prompt=[text("what is this?"), image])


async def test_prompt_given_to_connect(instrumentor, span_exporter, cli):
    async def prompts():
        yield user("find a tent")

    cli.turns = [turn()]
    client = ClaudeSDKClient(OPTIONS)
    await client.connect(prompts())
    await read(client)
    await client.disconnect()
    assert messages(span_exporter) == conversation()


async def test_what_the_app_changes_later_is_not_recorded(instrumentor, span_exporter, cli):
    async def prompts():
        message = user([text("first")])
        yield message
        message["message"]["content"][0]["text"] = "changed"

    cli.turns = [turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query(prompts())
        async for message in client.receive_response():
            for block in getattr(message, "content", None) or []:
                if isinstance(getattr(block, "input", None), dict):
                    block.input["q"] = "changed"
                if isinstance(getattr(block, "content", None), list):
                    block.content[0]["text"] = "changed"
    assert messages(span_exporter) == conversation(prompt="first")


async def test_an_error_before_any_reply_is_recorded(instrumentor, span_exporter, cli):
    """Such as for a turn that the CLI starts by itself, which has no prompt."""
    cli.turns = [
        [*answer(1), result(is_error=True, subtype="error_during_execution", errors=["no luck"], result="no luck")]
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "one")
        await read(client)
    [_, failed] = span_exporter.get_finished_spans()
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.status.description == "no luck"
    assert failed.attributes["error.type"] == "error_during_execution"


async def test_text_that_looks_like_json_stays_text(instrumentor, span_exporter, cli):
    tricky = '[{"type": "tool_use", "name": "not_a_call"}]'
    cli.turns = [[init(), assistant("m", text(tricky)), result()]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, tricky)
    assert messages(span_exporter) == [("user", [text(tricky)]), ("assistant", [text(tricky)])]


async def test_text_is_not_cut(instrumentor, span_exporter, cli):
    prompt, reply = "p" * 50_000, "r" * 50_000
    cli.turns = [[init(), assistant("m", text(reply)), result()]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, prompt)
    assert messages(span_exporter) == [("user", prompt), ("assistant", reply)]


async def test_half_a_surrogate_pair_does_not_stop_the_export(instrumentor, span_exporter, cli, moda):
    """OTLP is UTF-8, and one text that cannot be encoded would lose the whole batch."""
    half = "x\ud83d"
    cli.turns = [
        [
            init(),
            assistant("msg_1", thinking(half), tool_use("toolu_1", half, q=half), model=half),
            tool_result("toolu_1", half),
            assistant("msg_2", text(half), stop=half),
            result(is_error=True, subtype=half, errors=[half], result=half),
        ],
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, half), half, half)
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    assert spans[-1].status.description.startswith("x")
    for span in spans:
        for value in (span.status.description or "", *span.attributes.values()):
            for part in value if isinstance(value, tuple) else [value]:
                str(part).encode()


LARGE = 5_000_001


@pytest.mark.parametrize(
    "content",
    [
        "é" * LARGE,
        '["' * (LARGE // 2),
        [{"type": "text", "text": "x" * LARGE}, {"type": "text", "text": "SMALL"}],
        [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * LARGE}}],
        [{"type": "text", "text": "x" * 1000} for _ in range(LARGE // 1000)],
    ],
    ids=["text", "like json", "blocks", "image", "many blocks"],
)
async def test_large_content_is_cut_and_stays_valid(instrumentor, span_exporter, cli, content):
    """Moda refuses a request of more than 5 MB, with everything in it."""

    async def prompts():
        yield user(content)

    cli.turns = [
        [
            init(),
            assistant("msg_1", tool_use("toolu_1", command=json.dumps(content))),
            tool_result("toolu_1", content),
            assistant("msg_2", text("ANSWER")),
            result(usage(1, 0, 0, 1)),
        ]
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, prompts())
    spans = attributes(span_exporter)
    sizes = [len(value.encode()) for span in spans for value in span.values() if isinstance(value, str)]
    assert 100_000 < max(sizes) < 501_000
    assert sum(sizes) < 4_000_000
    [call] = json.loads(spans[0]["llm.completions.0.content"])
    assert (call["type"], call["id"]) == ("tool_use", "toolu_1")
    assert "left out" in call["input"]["command"]
    stored = json.loads(attributes(span_exporter, "claude_agent.tool_result")[0]["llm.prompts.0.content"])
    assert "left out" in str(stored)
    assert spans[-1]["llm.completions.0.content"] == "ANSWER"


async def test_queued_prompts_have_one_limit_together(instrumentor, span_exporter, cli):
    prompts = ["short", *("x" * 900_000 for _ in range(6)), [text("y" * 900_000), text("z")]]

    async def stream():
        for prompt in prompts:
            yield user(prompt)

    cli.turns = [[], [], [], [], [], [], [], answer(1)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, stream())
    [span] = attributes(span_exporter)
    sent = [span[f"llm.prompts.{i}.content"] for i in range(len(prompts))]
    assert 350_000 < sum(len(prompt.encode()) for prompt in sent) < 501_000
    assert sent[0] == "short"
    assert "left out" in sent[1]
    assert json.loads(sent[-1])[1] == text("z")


@pytest.mark.parametrize("answered", [True, False])
async def test_many_queued_prompts_leave_room_for_the_other_attributes(
    instrumentor, span_exporter, cli, moda, answered
):
    """OpenTelemetry keeps 128 attributes of a span, and drops the first ones."""
    prompts = [f"prompt {n}" for n in range(70)]

    async def queue(client):
        for prompt in prompts:
            await client.query(prompt)
        if answered:
            await read(client)

    cli.turns = [*[[]] * 69, answer(1)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, queue(client), "conv", "ada")
    spans = attributes(span_exporter)
    assert ids(span_exporter) == {("conv", "ada")}
    assert max(map(len, spans)) < 100
    sent = [span[f"llm.prompts.{n}.content"] for span in spans for n in range(70) if f"llm.prompts.{n}.role" in span]
    assert sent == prompts
    assert ("ANSWER_1" in str(spans[-1])) == answered


async def test_text_the_cli_repeats_or_adds_is_not_a_prompt(instrumentor, span_exporter, cli):
    lines = turn()
    cli.turns = [[lines[0], user("find a tent"), user([text("<system-reminder>")]), *lines[1:]]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "find a tent")
    assert messages(span_exporter) == conversation()


async def test_a_prompt_sent_during_a_turn_goes_with_the_next_reply(instrumentor, span_exporter, cli):
    lines = turn()
    cli.turns = [lines[:4], lines[4:]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("find a tent")
        async for message in client.receive_messages():
            if "ToolUseBlock" in str(getattr(message, "content", "")):
                await client.query("a red one")
            if isinstance(message, ResultMessage):
                break
    expected = conversation()
    assert messages(span_exporter) == [*expected[:3], ("user", "a red one"), expected[3]]
    assert totals(span_exporter) == (4081, 3800, 260, 95)


# Tools


async def test_failed_tool(instrumentor, span_exporter, cli):
    failed = tool_result("toolu_1", "no such file", is_error=True)
    cli.turns = [[init(), assistant("m", tool_use("toolu_1")), failed, assistant("n", text("sorry")), result()]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    (output,) = messages(span_exporter)[2][1]
    assert output == {"type": "tool_result", "tool_use_id": "toolu_1", "content": "no such file", "is_error": True}


@needs_message_ids
async def test_parallel_tools(instrumentor, span_exporter, cli):
    """The first tool can finish before the rest of the message that called it is printed."""
    cli.turns = [
        [
            init(),
            assistant("msg_a", tool_use("toolu_1", command="one"), tokens=usage(10, 0, 0, 1)),
            tool_result("toolu_1", "ONE"),
            assistant("msg_a", tool_use("toolu_2", command="two"), tokens=usage(10, 0, 0, 1)),
            tool_result("toolu_2", "TWO"),
            assistant("msg_b", text("both done"), tokens=usage(20, 0, 0, 1)),
            result(usage(30, 0, 0, 9)),
        ]
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    recorded = messages(span_exporter)
    assert [role for role, _ in recorded] == ["user", "assistant", "tool", "tool", "assistant"]
    assert [block["id"] for block in recorded[1][1]] == ["toolu_1", "toolu_2"]
    assert [recorded[i][1][0]["tool_use_id"] for i in (2, 3)] == ["toolu_1", "toolu_2"]
    assert totals(span_exporter) == (30, 0, 0, 9)
    ends = {span.attributes["moda.message_order"]: span.end_time for span in span_exporter.get_finished_spans()}
    assert [ends[order] for order in sorted(ends)] == sorted(ends.values())


def subagent_turn():
    call = tool_use("toolu_agent", "Agent", subagent_type="reviewer", prompt="SECRET subagent prompt")
    subagent = {"parent": "toolu_agent", "model": "haiku"}
    return [
        init(),
        assistant("msg_a", call, tokens=usage(10, 0, 0, 1)),
        user([text("SECRET subagent prompt")], parent="toolu_agent"),
        assistant("sub_a", tool_use("toolu_sub", command="SECRET"), tokens=usage(500, 0, 0, 1), **subagent),
        tool_result("toolu_sub", "SECRET output", parent="toolu_agent"),
        assistant("sub_b", text("SECRET findings"), tokens=usage(600, 0, 0, 1), **subagent),
        tool_result("toolu_agent", "SECRET findings"),
        assistant("msg_b", text("done"), tokens=usage(20, 0, 0, 1)),
        result(usage(30, 0, 0, 9)),
    ]


async def test_subagent(instrumentor, span_exporter, cli):
    cli.turns = [subagent_turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")

    spans = attributes(span_exporter)
    assert [(s.get("gen_ai.agent.name"), s.get("claude_agent.parent_tool_use_id")) for s in spans] == [
        (None, None),
        *[("reviewer", "toolu_agent")] * 3,
        (None, None),
        (None, None),
    ]
    assert len({span["moda.conversation_id"] for span in spans}) == 1
    # Its prompt is in the call that started it.
    assert [role for role, _ in messages(span_exporter)].count("user") == 1
    assert [span.get("gen_ai.request.model") for span in spans[1:4]] == ["haiku", None, "haiku"]
    # The result leaves out what subagents used.
    assert not [name for span in spans[1:4] for name in span if "usage" in name]
    assert totals(span_exporter) == (30, 0, 0, 9)
    assert spans[-1]["claude_agent.tool_call_count"] == 1


# Conversations and users


def ids(exporter):
    return {(span["moda.conversation_id"], span.get("moda.user_id")) for span in attributes(exporter)}


async def test_without_an_id_a_session_is_a_conversation(instrumentor, span_exporter, cli):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "one")
        await ask(client, "two")
    assert ids(span_exporter) == {(SESSION, None)}
    assert messages(span_exporter) == conversation(1, "one") + conversation(2, "two")


async def in_request(moda, coroutine, conversation_id=None, user_id=None):
    """As a web server does it: each request has a context of its own."""

    async def run():
        moda.conversation._set_conversation_id(conversation_id)
        moda.conversation._set_user_id(user_id)
        return await coroutine

    return await asyncio.create_task(run())


async def test_later_turns_stay_in_the_conversation(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "one"), "conv", "ada")
        await in_request(moda, ask(client, "two"), None, "ada")
    assert ids(span_exporter) == {("conv", "ada")}


async def test_concurrent_sessions_are_kept_apart(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn(1), turn(2)]

    async def session():
        async with ClaudeSDKClient(OPTIONS) as client:
            await ask(client, "one")
            await asyncio.sleep(0)
            await ask(client, "two")

    names = [(f"conv-{n}", f"user-{n}") for n in range(5)]
    await asyncio.gather(*(in_request(moda, session(), *name) for name in names))
    assert ids(span_exporter) == set(names)
    for name in names:
        own = [span for span in attributes(span_exporter) if span["moda.conversation_id"] == name[0]]
        assert len(own) == 6
        assert {span["moda.user_id"] for span in own} == {name[1]}


async def test_concurrent_sessions_in_one_conversation_have_their_own_seconds(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn()]
    await in_request(moda, asyncio.gather(*(with_query_function("x") for _ in range(4))), "conv", "ada")
    assert len({span["moda.message_order"] for span in attributes(span_exporter)}) == 12


async def test_a_reply_belongs_to_the_request_that_asked(instrumentor, span_exporter, cli, moda):
    """One task reads for every request, with the IDs of an unrelated one."""
    cli.turns = [turn(1), turn(2), turn(3)]
    async with ClaudeSDKClient(OPTIONS) as client:
        answered = asyncio.Queue()

        async def reader():
            async for message in client.receive_messages():
                if isinstance(message, ResultMessage):
                    answered.put_nowait(message)

        task = asyncio.create_task(in_request(moda, reader(), "reader", "eve"))
        for sender, expected in (
            ((None, None), (SESSION, None)),
            (("conv", "ada"), ("conv", "ada")),
            ((None, "bob"), (SESSION, "bob")),  # not ada's conversation
        ):
            await in_request(moda, client.query("x"), *sender)
            await answered.get()
            assert ids(span_exporter) == {expected}
            span_exporter.clear()
        task.cancel()


def by_sender(exporter):
    """What each user, or None, has in each conversation."""
    found = {}
    for span in attributes(exporter):
        for role, kind in (("user", "prompts"), ("assistant", "completions")):
            if span.get(f"llm.{kind}.0.role") == role:
                key = span["moda.conversation_id"], span.get("moda.user_id")
                found.setdefault(key, []).append(span[f"llm.{kind}.0.content"])
    return found


def answer(n, **listed):
    return [init(), assistant(f"msg_{n}", text(f"ANSWER_{n}"), **listed), result(usage(1, 0, 0, 1), **listed)]


async def queue(moda, client, *senders):
    for conversation_id, user_id in senders:
        await in_request(moda, client.query(f"from {user_id}"), conversation_id, user_id)


ADA, BOB, CID = ("conv-1", "ada"), ("conv-2", "bob"), ("conv-3", "cid")


async def test_queued_prompts_of_one_sender(instrumentor, span_exporter, cli, moda):
    cli.turns = [[], [*answer(1), *answer(2)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await queue(moda, client, ADA, ADA)
        await read(client)
        await read(client)
    assert ids(span_exporter) == {ADA}
    assert messages(span_exporter) == [
        ("user", "from ada"),
        ("user", "from ada"),
        ("assistant", "ANSWER_1"),
        ("assistant", "ANSWER_2"),
    ]


async def test_a_reply_that_can_be_anyones_is_given_to_no_one(instrumentor, span_exporter, cli, moda):
    """Some CLI versions answer queued prompts together, others one by one."""
    cli.turns = [[], [], [*answer(1), *answer(2)], answer(3)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await queue(moda, client, ADA, BOB, CID)
        await read(client)
        await read(client)
        await queue(moda, client, ADA)  # the CLI may still owe an answer to cid
        await read(client)
    assert by_sender(span_exporter) == {
        ADA: ["from ada", "from ada"],
        BOB: ["from bob"],
        CID: ["from cid"],
        (SESSION, None): ["ANSWER_1", "ANSWER_2", "ANSWER_3"],
    }


async def test_a_prompt_of_another_request_during_a_turn(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn()[:4], turn()[4:]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await queue(moda, client, ADA)
        await first_messages(client.receive_response(), 4)
        await queue(moda, client, BOB)
        await read(client)
    found = by_sender(span_exporter)
    assert "LOOKING_1" in found[ADA][1]
    assert found[BOB] == ["from bob"]
    assert found[(SESSION, None)] == ["ANSWER_1"]


@pytest.mark.skipif(
    "user_message_uuids" not in ResultMessage.__dataclass_fields__, reason="this SDK does not say what a turn answers"
)
async def test_the_cli_says_which_prompts_a_turn_answers(instrumentor, span_exporter, cli, moda):
    async def prompt(name):
        yield {**user(f"from {name}"), "uuid": name}

    cli.turns = [[], [], [*answer(1, user_message_uuids=["ada"]), *answer(2, user_message_uuids=["bob"])], []]
    async with ClaudeSDKClient(OPTIONS) as client:
        for sender in (ADA, BOB, CID):
            await in_request(moda, client.query(prompt(sender[1])), *sender)
        await read(client)
        await read(client)
    assert by_sender(span_exporter) == {
        ADA: ["from ada", "ANSWER_1"],
        BOB: ["from bob", "ANSWER_2"],
        CID: ["from cid"],
    }


HAS_ORIGIN = "origin" in ResultMessage.__dataclass_fields__
NOTIFICATION = {"origin": {"kind": "task-notification"}} if HAS_ORIGIN else {}


def task(subtype, **extra):
    return {
        "type": "system",
        "subtype": subtype,
        "task_id": "task-1",
        "description": "look",
        "uuid": "task-uuid",
        "session_id": SESSION,
        **extra,
    }


def task_started(**extra):
    return task("task_started", **extra)


def task_ended(**extra):
    return task("task_notification", status="completed", output_file="", summary="done", **extra)


def background_agent(n):
    """A turn that starts an agent, which goes on after it."""
    return [
        init(),
        assistant(f"msg_{n}", tool_use("toolu_a", "Agent", subagent_type="scout", prompt="look")),
        task_started(tool_use_id="toolu_a"),
        tool_result("toolu_a", "launched"),
        result(usage(1, 0, 0, 1)),
    ]


def notified(n):
    """The CLI's own turn after a background task."""
    return [init(), assistant(f"msg_{n}", text(f"NOTIFIED_{n}")), result(usage(1, 0, 0, 1), **NOTIFICATION)]


@pytest.mark.parametrize("uuid", [None, "bob"])
async def test_a_turn_the_cli_starts_takes_nothing_from_the_next_prompt(instrumentor, span_exporter, cli, moda, uuid):
    async def prompt():
        yield {**user("from bob"), **({"uuid": uuid} if uuid else {})}

    listed = {"user_message_uuids": [uuid]} if uuid and HAS_ORIGIN else {}
    cli.turns = [[task_started(), *answer(1)], [*notified(2), *answer(3, **listed)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, client.query(prompt()), *BOB)
        await read(client)
        await read(client)
    found = by_sender(span_exporter)
    assert found[ADA][:2] == ["from ada", "ANSWER_1"]
    assert "NOTIFIED_2" not in found[BOB]
    if listed:
        assert found == {ADA: ["from ada", "ANSWER_1", "NOTIFIED_2"], BOB: ["from bob", "ANSWER_3"]}


@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
async def test_a_turn_the_cli_starts_has_the_permission_of_who_was_before(
    instrumentor, span_exporter, cli, monkeypatch, before, after
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [[task_started(), *answer(1)], [*notified(2), *answer(3)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        for n, value in enumerate((before, after)):
            token = context_api.attach(context_api.set_value("override_enable_content_tracing", value))
            await client.query(f"prompt {n}")
            context_api.detach(token)
            await read(client)
        await read(client)
    assert "NOTIFIED_2" not in str(messages(span_exporter))


@pytest.mark.parametrize("named", [True, False], ids=["with the call", "without"])
@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
async def test_the_answer_to_a_background_task_belongs_to_who_started_it(
    instrumentor, span_exporter, cli, moda, monkeypatch, before, after, named
):
    async def request(value, prompt):
        context_api.attach(context_api.set_value("override_enable_content_tracing", value))
        await ask(client, prompt)

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    ended = task_ended(tool_use_id="toolu_a") if named else {**task_ended(), "task_id": "unknown"}
    cli.turns = [background_agent(1), [*answer(2), ended, *notified(3)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, request(before, "from ada"), *ADA)
        await in_request(moda, request(after, "from bob"), *BOB)
        span_exporter.clear()
        await read(client)
    [span] = attributes(span_exporter)
    owner = (span["moda.conversation_id"], span.get("moda.user_id"))
    assert owner == (ADA if named else (SESSION, None))
    assert ("NOTIFIED_3" in str(span)) == (before and named)


@pytest.mark.parametrize(
    "ended", [task_ended(tool_use_id="toolu_a"), task("task_updated", patch={"status": "completed"})]
)
async def test_a_background_task_that_ends_in_the_turn_of_another(instrumentor, span_exporter, cli, moda, ended):
    """The CLI tells the model about it in the turn that is going on."""
    cli.turns = [
        background_agent(1),
        [
            init(),
            assistant("msg_2", text("ANSWER_2")),
            ended,
            assistant("msg_3", text("ABOUT THE TASK")),
            result(usage(1, 0, 0, 1)),
        ],
        answer(4),
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
        await in_request(moda, ask(client, "again"), *BOB)
    found = by_sender(span_exporter)
    assert "ABOUT THE TASK" in found[(SESSION, None)]
    assert "ABOUT THE TASK" not in found[ADA] + found[BOB]
    assert found[BOB][-2:] == ["again", "ANSWER_4"]


@pytest.mark.parametrize("started", [[], [task_started()]], ids=["", "with a task"])
async def test_a_turn_that_was_not_read_to_its_end_can_be_the_clis_own(instrumentor, span_exporter, cli, moda, started):
    cli.turns = [[*started, *answer(1)], notified(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, client.query("from bob"), *BOB)
        await first_messages(client.receive_response(), 2)
    found = by_sender(span_exporter)
    if HAS_ORIGIN or started:
        assert found == {ADA: ["from ada", "ANSWER_1"], BOB: ["from bob"], (SESSION, None): ["NOTIFIED_2"]}


async def test_a_result_that_does_not_say_who_started_the_turn(instrumentor, span_exporter, cli, moda):
    cli.turns = [[task_started(), *answer(1)], [init(), assistant("msg_2", text("NOTIFIED_2")), result()], answer(3)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
    assert by_sender(span_exporter)[(SESSION, None)] == ["NOTIFIED_2"]


async def test_a_prompt_can_still_be_answered_after_a_turn_of_the_cli(instrumentor, span_exporter, cli, moda):
    """The result does not say that the CLI started the turn, as with older ones."""
    own = [task_ended(tool_use_id="toolu_a"), init(), assistant("msg_2", text("NOTIFIED_2")), result()]
    cli.turns = [background_agent(1), own, [*answer(3), *answer(4)], answer(5)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
        await in_request(moda, ask(client, "from cid"), *CID)  # reads the answer to bob
        await read(client)
        await in_request(moda, ask(client, "again"), *CID)
    found = by_sender(span_exporter)
    assert found[BOB] == ["from bob"]
    assert "ANSWER_3" in found[(SESSION, None)]
    assert found[CID][-2:] == ["again", "ANSWER_5"]


@needs_message_tokens
async def test_text_after_a_task_is_not_part_of_the_reply_before(instrumentor, span_exporter, cli, moda):
    """An SDK can give tokens and no message ID, and two messages can have the same tokens."""
    tokens = usage(10, 0, 0, 1)
    during = [
        init(),
        assistant(None, text("ANSWER_2"), tokens=tokens),
        task_ended(tool_use_id="toolu_a"),
        assistant(None, text("ABOUT THE TASK"), tokens=tokens),
        result(usage(10, 0, 0, 7)),
    ]
    cli.turns = [background_agent(1), during]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        span_exporter.clear()
        await in_request(moda, ask(client, "from bob"), *BOB)
    found = by_sender(span_exporter)
    assert "ABOUT THE TASK" in found[(SESSION, None)]
    assert "ABOUT THE TASK" not in found[BOB]
    assert total(span_exporter, "input_tokens") == 10
    assert total(span_exporter, "output_tokens") == 7


@pytest.mark.skipif(not HAS_ORIGIN, reason="this SDK does not say who started a turn")
@pytest.mark.parametrize(
    "origin", [{"kind": "channel", "server": "x"}, {"kind": "task-notification", "subkind": "scheduled-trigger"}]
)
async def test_another_turn_of_the_cli_is_not_about_the_task(instrumentor, span_exporter, cli, moda, origin):
    other = [init(), assistant("msg_3", text("OTHER")), result(origin=origin)]
    cli.turns = [background_agent(1), [*answer(2), task_ended(tool_use_id="toolu_a"), *other, *notified(4)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
        await read(client)
        await read(client)
    found = by_sender(span_exporter)
    assert "OTHER" in found[(SESSION, None)]
    assert "OTHER" not in found[ADA] + found[BOB]


@pytest.mark.skipif(not HAS_ORIGIN, reason="this SDK does not say who started a turn")
@pytest.mark.parametrize("between", [[], [task("task_updated", task_id="task-2", patch={"status": "completed"})]])
async def test_a_task_that_is_reported_again_after_another_turn(instrumentor, span_exporter, cli, moda, between):

    async def prompt():
        yield {**user("from bob"), "uuid": "bob"}

    other = [init(), assistant("msg_3", text("OTHER")), result(origin={"kind": "channel", "server": "x"})]
    bobs = [
        init(),
        assistant("msg_2", tool_use("toolu_b", run_in_background=True)),
        {**task_started(tool_use_id="toolu_b"), "task_id": "task-2"},
        tool_result("toolu_b", "started"),
        result(usage(1, 0, 0, 1), user_message_uuids=["bob"]),
        task("task_updated", patch={"status": "completed"}),
        *other,
        *between,
        task_ended(tool_use_id="toolu_a"),
        *notified(4),
    ]
    cli.turns = [background_agent(1), bobs]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, prompt()), *BOB)
        await read(client)
        await read(client)
    found = by_sender(span_exporter)
    assert "NOTIFIED_4" not in found[BOB]
    # With two that have ended, it can be about either.
    assert found[(SESSION, None) if between else ADA][-1] == "NOTIFIED_4"


@pytest.mark.skipif(not HAS_ORIGIN, reason="this SDK does not say what a turn answers")
async def test_a_late_repeat_does_not_claim_the_answer_to_another_task(instrumentor, span_exporter, cli, moda):
    """The turn between can have used up both reports, so the answer can be about either."""

    async def prompt():
        yield {**user("from cid"), "uuid": "cid"}

    bobs = [
        init(),
        assistant("msg_2", tool_use("toolu_b", run_in_background=True)),
        {**task_started(tool_use_id="toolu_b"), "task_id": "task-2"},
        tool_result("toolu_b", "started"),
        result(usage(1, 0, 0, 1)),
        task("task_updated", patch={"status": "completed"}),
        task("task_updated", task_id="task-2", patch={"status": "completed"}),
    ]
    cli.turns = [
        background_agent(1),
        bobs,
        [*answer(3, user_message_uuids=["cid"]), task_ended(tool_use_id="toolu_a"), *notified(4)],
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
        await in_request(moda, ask(client, prompt()), *CID)
        await read(client)
    found = by_sender(span_exporter)
    assert found[(SESSION, None)][-1] == "NOTIFIED_4"
    assert "NOTIFIED_4" not in found[ADA] + found[BOB] + found[CID]


@pytest.mark.skipif(not HAS_ORIGIN, reason="this SDK does not say what a turn answers")
async def test_a_late_repeat_is_shared_with_who_came_after_it(instrumentor, span_exporter, cli, moda):
    async def prompt():
        yield {**user("from bob"), "uuid": "bob"}

    # The repeat comes while ada is the only sender, and the answer when bob is there too.
    channel = result(origin={"kind": "channel", "server": "x"})
    first = [*background_agent(1), task("task_updated", patch={"status": "completed"})]
    second = [*answer(2, user_message_uuids=["ada"]), task_ended(tool_use_id="toolu_a"), init(), channel]
    cli.turns = [first, second, [*answer(3, user_message_uuids=["bob"])[:-1], channel, *notified(4)]]

    async def again():
        yield {**user("again"), "uuid": "ada"}

    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, again()), *ADA)
        await read(client)
        await in_request(moda, ask(client, prompt()), *BOB)
        await read(client)
    found = by_sender(span_exporter)
    assert "NOTIFIED_4" not in str(found[ADA]) + str(found[BOB])


async def test_text_after_a_late_repeat_is_not_part_of_the_reply_before(instrumentor, span_exporter, cli, moda):
    """The messages have no ID here, as with older SDKs."""
    during = [
        init(),
        assistant(None, text("ANSWER_3")),
        task_ended(tool_use_id="toolu_a"),
        assistant(None, text("ABOUT THE TASK")),
        result(usage(1, 0, 0, 1)),
    ]
    first = [*background_agent(1), task("task_updated", patch={"status": "completed"})]
    cli.turns = [first, answer(2), answer(2), during]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        for _ in range(2):
            await in_request(moda, ask(client, "again"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
    found = by_sender(span_exporter)
    assert "ABOUT THE TASK" not in str(found[BOB])
    assert found[(SESSION, None)][-1] == "ABOUT THE TASK"


async def test_a_task_that_is_reported_twice_has_one_owner(instrumentor, span_exporter, cli, moda):
    ended = [task("task_updated", patch={"status": "completed"}), task_ended()]
    cli.turns = [background_agent(1), [*answer(2), *ended, *notified(3)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
        await read(client)
    assert by_sender(span_exporter)[ADA][-1] == "NOTIFIED_3"


@pytest.mark.skipif(not HAS_ORIGIN, reason="this SDK does not say who started a turn")
async def test_a_prompt_goes_on_its_own_reply(instrumentor, span_exporter, cli):
    async def prompt():
        yield {**user("two"), "uuid": "two"}

    cli.turns = [answer(1), [*notified(2), *answer(3)[:-1], result(user_message_uuids=["two"])]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "one")
        await ask(client, prompt())
        await read(client)
    assert messages(span_exporter) == [
        ("user", "one"),
        ("assistant", "ANSWER_1"),
        ("assistant", "NOTIFIED_2"),
        ("user", "two"),
        ("assistant", "ANSWER_3"),
    ]


async def test_a_subagent_that_has_ended_makes_no_turn_ambiguous(instrumentor, span_exporter, cli, moda):
    first = [
        init(),
        assistant("msg_1", tool_use("toolu_a", "Agent", subagent_type="scout", prompt="look")),
        task_started(tool_use_id="toolu_a"),
        task_ended(tool_use_id="toolu_a"),
        tool_result("toolu_a", "DONE"),
        *answer(2),
    ]
    cli.turns = [first, answer(3)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
    assert by_sender(span_exporter)[BOB] == ["from bob", "ANSWER_3"]


@pytest.mark.parametrize("tasks", [False, True, None], ids=["", "with tasks", "no result"])
async def test_the_context_of_a_request_is_released_when_its_agent_ends(instrumentor, span_exporter, cli, tasks):
    class Request:
        pass

    requests = []

    async def request(client):
        held = Request()
        requests.append(weakref.ref(held))
        context_api.attach(context_api.set_value("request", held))
        await ask(client, "go")

    cli.turns = []
    for n in range(10):
        call = {"task_id": f"task-{n}", "tool_use_id": f"toolu_{n}"}
        cli.turns.append(
            [
                init(),
                assistant(f"msg_{n}", tool_use(f"toolu_{n}", "Agent", prompt="look")),
                *([{**task_started(), **call}] if tasks else []),
                *([tool_result(f"toolu_{n}", "launched")] if tasks is not None else []),
                *([{**task_ended(), **call}] if tasks else []),
                assistant(f"msg_{n}b", text("DONE")),
                result(usage(1, 0, 0, 1)),
            ]
        )
    async with ClaudeSDKClient(OPTIONS) as client:
        for _ in range(10):
            await asyncio.create_task(request(client))
        gc.collect()
        assert sum(held() is not None for held in requests) <= 1  # the last sender's


async def test_a_turn_waits_for_its_result_only_when_it_can_be_anothers(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "one"), *ADA)
        span_exporter.clear()
        await in_request(moda, client.query("two"), *BOB)
        await read(client)
        assert ids(span_exporter) == {BOB}
    assert messages(span_exporter) == conversation(2, "two")


async def test_a_background_subagent_belongs_to_who_started_it(instrumentor, span_exporter, cli, moda):
    start = [
        init(),
        assistant("msg_1", tool_use("toolu_a", "Agent", subagent_type="scout", prompt="look")),
        tool_result("toolu_a", "started"),
        result(usage(1, 0, 0, 1)),
    ]
    later = [
        init(),
        assistant("msg_2", tool_use("toolu_d")),
        assistant("sub_1", tool_use("toolu_b", "Agent", subagent_type="helper", prompt="help"), parent="toolu_a"),
        assistant("sub_2", tool_use("toolu_c"), parent="toolu_b"),
        tool_result("toolu_c", "DEEP", parent="toolu_b"),
        tool_result("toolu_d", "done"),
        assistant("msg_3", text("ANSWER_3")),
        result(usage(1, 0, 0, 1)),
    ]
    cli.turns = [start, later]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "from ada"), *ADA)
        await in_request(moda, ask(client, "from bob"), *BOB)
    owners = {
        (span.get("claude_agent.parent_tool_use_id"), span["moda.conversation_id"], span["moda.user_id"])
        for span in attributes(span_exporter)
    }
    assert owners == {(None, *ADA), ("toolu_a", *ADA), ("toolu_b", *ADA), (None, *BOB)}


async def test_a_prompt_without_a_user_does_not_join_a_users_conversation(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "one"), *ADA)
        await in_request(moda, ask(client, "two"))
    assert ids(span_exporter) == {ADA, (SESSION, None)}


async def test_a_prompt_that_was_not_sent_does_not_change_the_conversation(
    instrumentor, span_exporter, cli, moda, monkeypatch
):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, ask(client, "one"), "conv-1", "ada")
        with monkeypatch.context() as patch:

            async def write(self, data):
                raise OSError("closed")

            patch.setattr(cli, "write", write)
            with pytest.raises(OSError):
                await in_request(moda, client.query("lost"), "conv-2", "ada")
        await in_request(moda, ask(client, "two"), None, "ada")
    assert ids(span_exporter) == {("conv-1", "ada")}


@pytest.mark.parametrize("allowed", [(True, False), (False, True)])
async def test_each_prompt_needs_its_own_permission(instrumentor, span_exporter, cli, monkeypatch, allowed):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [[], turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        for n, value in enumerate(allowed):
            token = context_api.attach(context_api.set_value("override_enable_content_tracing", value))
            await client.query(f"prompt {n}")
            context_api.detach(token)
        await read(client)
    # The reply can repeat either of them.
    assert messages(span_exporter) == [("user", f"prompt {allowed.index(True)}")]


async def test_the_content_allowlist_applies(tracer_provider, span_exporter, instrumentor, cli, monkeypatch):
    """Moda applies it in a span processor, when a span starts."""

    class Allowlist(SpanProcessor):
        def on_start(self, span, parent_context=None):
            allowed = (context_api.get_value("association_properties") or {}).get("customer") == "allowed"
            context_api.attach(context_api.set_value("override_enable_content_tracing", allowed))

    tracer_provider.add_span_processor(Allowlist())
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        for name in ("other", "allowed"):
            token = context_api.attach(context_api.set_value("association_properties", {"customer": name}))
            await ask(client, name)
            context_api.detach(token)
    assert messages(span_exporter) == conversation(2, "allowed")


async def test_the_content_allowlist_applies_again_to_each_request(
    tracer_provider, span_exporter, instrumentor, cli, monkeypatch
):
    class Allowlist(SpanProcessor):
        def on_start(self, span, parent_context=None):
            name = (context_api.get_value("association_properties") or {}).get("customer")
            context_api.attach(context_api.set_value("override_enable_content_tracing", name == "allowed"))

    tracer_provider.add_span_processor(Allowlist())
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [turn()]
    # What an earlier span of an allowed request leaves in the same task.
    context_api.attach(context_api.set_value("override_enable_content_tracing", True))
    context_api.attach(context_api.set_value("association_properties", {"customer": "other"}))
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "secret")
    assert messages(span_exporter) == []


async def test_an_empty_association_is_not_an_allowed_one(
    tracer_provider, span_exporter, instrumentor, cli, monkeypatch
):
    class Allowlist(SpanProcessor):
        def on_start(self, span, parent_context=None):
            association = context_api.get_value("association_properties")
            if association is not None:
                allowed = association.get("customer") == "allowed"
                context_api.attach(context_api.set_value("override_enable_content_tracing", allowed))

    tracer_provider.add_span_processor(Allowlist())
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    cli.turns = [turn()]
    context_api.attach(context_api.set_value("override_enable_content_tracing", True))
    context_api.attach(context_api.set_value("association_properties", {}))
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "secret")
    assert messages(span_exporter) == []


@pytest.mark.parametrize("content", ["true", "false"])
async def test_prompt_template_variables_need_permission_too(
    tracer_provider, span_exporter, instrumentor, cli, monkeypatch, content
):
    class Moda(SpanProcessor):
        def on_start(self, span, parent_context=None):
            if "llm.request.type" in span.attributes:
                span.set_attribute("traceloop.prompt.template", context_api.get_value("prompt_template"))

    tracer_provider.add_span_processor(Moda())
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", content)
    context_api.attach(context_api.set_value("prompt_template", "Hello SECRET"))
    cli.turns = [turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "hi")
    assert ("SECRET" in everything(span_exporter)) == (content == "true")
    assert "chat" in {span.get("llm.request.type") for span in attributes(span_exporter)}


async def test_experiment_decisions_and_prompt_version(instrumentor, span_exporter, cli, moda):
    exposure = {"key": "support-agent", "option": "v2", "unit": "conversation", "unit_id": "conv"}

    async def request(client):
        moda.exposures.record_exposure(exposure)
        moda.exposures.record_prompt_version("support.triage", "pv_1")
        await ask(client, "one")

    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, request(client), "conv", "ada")
        first = attributes(span_exporter)
        span_exporter.clear()
        await in_request(moda, ask(client, "two"), "other", "ada")
    assert [json.loads(span["moda.exposures"]) for span in first] == [[exposure]] * 3
    assert [span.get("moda.prompt_version_id") for span in first] == ["pv_1", None, "pv_1"]
    # Decisions made for one conversation say nothing about another.
    assert not {"moda.exposures", "moda.prompt_key"} & {name for span in attributes(span_exporter) for name in span}


# Instrumentation


async def test_uninstrument(instrumentor, span_exporter, cli):
    instrumentor.uninstrument()
    cli.turns = [turn()]
    for read_answer in (with_receive_response, with_module_query):
        assert len(await read_answer("x")) == 7
    assert span_exporter.get_finished_spans() == ()
    for method in ("connect", "query", "receive_messages", "disconnect"):
        assert not hasattr(getattr(ClaudeSDKClient, method), "__wrapped__")


async def test_suppressed(instrumentor, span_exporter, cli):
    cli.turns = [turn()]
    with suppress_instrumentation():
        for read_answer in (with_receive_response, with_module_query):
            assert len(await read_answer("x")) == 7
    assert span_exporter.get_finished_spans() == ()


async def test_a_client_that_was_connected_before_instrumentation(tracer_provider, span_exporter, cli):
    from opentelemetry.instrumentation.claude_agent_sdk import ClaudeAgentSDKInstrumentor

    cli.turns = [turn()]
    async with ClaudeSDKClient(OPTIONS) as client:
        ClaudeAgentSDKInstrumentor().instrument(tracer_provider=tracer_provider, skip_dep_check=True)
        try:
            await ask(client, "find a tent")
        finally:
            ClaudeAgentSDKInstrumentor().uninstrument()
    assert messages(span_exporter) == conversation()
