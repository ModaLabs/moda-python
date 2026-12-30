"""Runs the installed Claude Agent SDK against a stand-in for the CLI (`fake_cli.py`).

`project.json` runs this file with the newest SDK and with the oldest one, whose
messages have no message ID, token counts or session ID.
"""

import asyncio
import contextlib
import gc
import json
import random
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
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name.startswith("claude_agent.") and name in (None, span.name)
    ]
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

    prompt, first, tool, last = attributes(span_exporter)
    assert [span.name for span in span_exporter.get_finished_spans()].count("claude_agent.chat") == 2
    for span in (first, last):
        assert span["gen_ai.system"] == "Anthropic"
        assert span["llm.request.type"] == "chat"
        # The model that answered, not the alias in the options.
        assert span["gen_ai.request.model"] == span["gen_ai.response.model"] == MODEL
    assert last["claude_agent.num_turns"] == 2
    assert last["claude_agent.tool_call_count"] == 1
    # Not a model call, so nothing that would make Moda count it as one.
    for span in (prompt, tool):
        assert not [name for name in span if name.startswith(("gen_ai.", "llm.request", "llm.usage"))]
    assert {span["claude_agent.session_id"] for span in (prompt, first, tool, last)} == {SESSION}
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
    assert len(spans) == 10
    assert len({span.attributes["moda.message_order"] for span in spans}) == 10
    ends = [span.end_time // 1_000_000 for span in spans]
    assert ends == sorted(set(ends))
    assert all(span.start_time <= span.end_time for span in spans)


def tool_turn(n, answer="done"):
    """Two calls without text, with the same output."""
    calls = [
        line
        for i in range(2)
        for line in (
            assistant(f"msg_{n}{i}", tool_use(f"toolu_{n}{i}", command="ls")),
            tool_result(f"toolu_{n}{i}", "same"),
        )
    ]
    return [init(), *calls, assistant(f"msg_{n}", text(answer)), result(usage(1, 2, 3, 4))]


FAILED = [init(), result(is_error=True, subtype="error_during_execution", errors=["bad"])]


@pytest.mark.parametrize(
    "turns",
    [
        [tool_turn(1), tool_turn(2)],
        [
            [
                init(),
                assistant("msg_1", tool_use("a"), tool_use("b")),
                tool_result("a", ""),
                tool_result("b", ""),
                result(),
            ]
        ],
        [[init(), assistant("msg_1", text("yes")), result()], [init(), assistant("msg_2", text("yes")), result()]],
        [FAILED, FAILED],
        [tool_turn(1)[:3], tool_turn(2)],
    ],
    ids=["tools", "parallel tools", "the same answer", "errors", "unread"],
)
async def test_each_message_has_an_id_of_its_own(instrumentor, span_exporter, tracer_provider, cli, turns):
    """Without one, Moda tells the messages of a trace apart by their text, and refuses to
    process a request in which two are the same."""
    cli.turns = turns
    with tracer_provider.get_tracer("app").start_as_current_span("request"):
        async with ClaudeSDKClient(OPTIONS) as client:
            for lines in turns:
                await client.query("the same question")
                await first_messages(client.receive_messages(), len(lines))

    spans = [dict(span.attributes) for span in span_exporter.get_finished_spans() if span.name != "request"]
    ids = [span["moda.external_message_id"] for span in spans]
    assert len(set(ids)) == len(ids) >= 2
    # The ID is for everything on the span.
    assert [sum(name.endswith(".role") for name in span) for span in spans] == [1] * len(spans)
    assert messages(span_exporter).count(("user", "the same question")) == len(turns)


async def test_ids_are_new_in_every_run_of_an_app_that_seeds_random(instrumentor, span_exporter, cli):
    """OpenTelemetry's own IDs repeat then, and Moda would take one message for the other."""
    cli.turns = [answer(1)]
    state = random.getstate()
    try:
        for _ in range(2):
            random.seed(42)
            async with ClaudeSDKClient(OPTIONS) as client:
                await ask(client, "x")
    finally:
        random.setstate(state)
    spans = span_exporter.get_finished_spans()
    assert len({span.context.span_id for span in spans}) == 2
    assert len({span.attributes["moda.external_message_id"] for span in spans}) == 4


async def test_an_id_that_the_app_has_set_is_kept(instrumentor, span_exporter, tracer_provider, cli):
    class Named(SpanProcessor):
        def on_start(self, span, parent_context=None):
            span.set_attribute("moda.external_message_id", f"own-{span.name}")

    tracer_provider.add_span_processor(Named())
    cli.turns = [answer(1)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "x")
    ids = [span["moda.external_message_id"] for span in attributes(span_exporter)]
    assert ids == ["own-claude_agent.prompt", "own-claude_agent.chat"]


@pytest.mark.parametrize("blocks", [[], [text("done")]], ids=["no reply", "a reply"])
async def test_an_error_and_its_tokens_are_on_one_span_with_a_message(instrumentor, span_exporter, cli, blocks):
    reply = [assistant("msg_1", *blocks)] if blocks else []
    cli.turns = [[], [init(), *reply, result(usage(1, 2, 3, 4), is_error=True, subtype="error_max_turns")]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await client.query("one")
        await ask(client, "two")
    *before, last = attributes(span_exporter)
    assert [span["llm.prompts.0.content"] for span in before] == (["one", "two"] if blocks else ["one"])
    assert (last["error.type"], last["gen_ai.usage.output_tokens"]) == ("error_max_turns", 4)
    assert last.get("llm.prompts.0.content") == (None if blocks else "two")
    assert totals(span_exporter) == (6, 2, 3, 4)


async def test_no_parent_span_is_added_and_the_apps_own_is_kept(instrumentor, span_exporter, tracer_provider, cli):
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await ask(client, "one")
        assert [span.parent for span in span_exporter.get_finished_spans()] == [None] * 4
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
    _, reply = span_exporter.get_finished_spans()
    assert reply.status.status_code == StatusCode.OK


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
    *_, span = span_exporter.get_finished_spans()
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
    *_, span = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert "CLI died" in span.status.description
    assert span.attributes["error.type"] == type(raised.value).__name__
    assert messages(span_exporter)[0] == ("user", "find a tent")


async def test_cancelling_is_not_an_error(instrumentor, span_exporter, cli):
    cli.turns = [turn()[:3]]  # then nothing more
    async with ClaudeSDKClient(OPTIONS) as client:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ask(client, "x"), 0.05)
    *_, span = span_exporter.get_finished_spans()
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
    *_, failed = span_exporter.get_finished_spans()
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
    assert len(spans) == 4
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
    [call] = json.loads(spans[1]["llm.completions.0.content"])
    assert (call["type"], call["id"]) == ("tool_use", "toolu_1")
    assert "left out" in call["input"]["command"]
    stored = json.loads(attributes(span_exporter, "claude_agent.tool_result")[0]["llm.prompts.0.content"])
    assert "left out" in str(stored)
    assert spans[-1]["llm.completions.0.content"] == "ANSWER"


@pytest.mark.parametrize("answered", [True, False])
async def test_queued_prompts_keep_their_order(instrumentor, span_exporter, cli, moda, answered):
    prompts = [f"prompt {n}" for n in range(70)]

    async def queue(client):
        for prompt in prompts:
            await client.query(prompt)
        if answered:
            await read(client)

    cli.turns = [*[[]] * 69, answer(1)]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, queue(client), "conv", "ada")
    assert ids(span_exporter) == {("conv", "ada")}
    expected = [("user", prompt) for prompt in prompts]
    assert messages(span_exporter) == [*expected, *([("assistant", "ANSWER_1")] if answered else [])]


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
    prompt, *spans = spans
    assert prompt["llm.prompts.0.content"] == "x"
    assert [(s.get("gen_ai.agent.name"), s.get("claude_agent.parent_tool_use_id")) for s in spans] == [
        (None, None),
        *[("reviewer", "toolu_agent")] * 3,
        (None, None),
        (None, None),
    ]
    assert len({span["moda.conversation_id"] for span in [prompt, *spans]}) == 1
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
        assert len(own) == 8
        assert {span["moda.user_id"] for span in own} == {name[1]}


async def test_concurrent_sessions_in_one_conversation_have_their_own_seconds(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn()]
    await in_request(moda, asyncio.gather(*(with_query_function("x") for _ in range(4))), "conv", "ada")
    assert len({span["moda.message_order"] for span in attributes(span_exporter)}) == 16


def by_sender(exporter):
    """What each user, or None, has in each conversation."""
    found = {}
    for span in attributes(exporter):
        for role, kind in (("user", "prompts"), ("tool", "prompts"), ("assistant", "completions")):
            if span.get(f"llm.{kind}.0.role") == role:
                key = span["moda.conversation_id"], span.get("moda.user_id")
                found.setdefault(key, []).append(span[f"llm.{kind}.0.content"])
    return found


ADA, BOB, CID = ("conv-1", "ada"), ("conv-2", "bob"), ("conv-3", "cid")
NO_ONE = (SESSION, None)

HAS_UUIDS = "user_message_uuids" in ResultMessage.__dataclass_fields__
needs_uuids = pytest.mark.skipif(not HAS_UUIDS, reason="this SDK does not say what a turn answers")


def answer(n, *uuids, **extra):
    """A turn of which the CLI says that it answers the prompts with these `uuid`s."""
    if uuids:
        extra["user_message_uuids"] = list(uuids)
    return [init(), assistant(f"msg_{n}", text(f"ANSWER_{n}")), result(usage(1, 0, 0, 1), **extra)]


async def send(moda, client, sender, uuid=None):
    async def message():
        yield {**user(f"from {sender[1]}"), "uuid": uuid}

    await in_request(moda, client.query(message() if uuid else f"from {sender[1]}"), *sender)


async def test_a_reader_in_another_request(instrumentor, span_exporter, cli, moda):
    """One task reads for every request, with the IDs of an unrelated one."""
    cli.turns = [turn(1), turn(2)]
    async with ClaudeSDKClient(OPTIONS) as client:
        for _ in range(2):
            await send(moda, client, ADA)
            await in_request(moda, read(client), "reader", "eve")
    assert ids(span_exporter) == {ADA}


async def test_queued_prompts_of_one_sender(instrumentor, span_exporter, cli, moda):
    cli.turns = [[], [*answer(1), *answer(2)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA)
        await send(moda, client, ADA)
        await read(client)
        await read(client)
    assert ids(span_exporter) == {ADA}
    assert messages(span_exporter) == [
        ("user", "from ada"),
        ("user", "from ada"),
        ("assistant", "ANSWER_1"),
        ("assistant", "ANSWER_2"),
    ]


async def test_replies_on_a_shared_client_have_no_user(instrumentor, span_exporter, cli, moda):
    """Each can be the answer to another prompt, or a turn that the CLI started by itself."""
    cli.turns = [answer(1), answer(2), [], [*answer(3), *answer(4)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        for senders in (ADA,), (BOB,), (ADA, CID):
            for sender in senders:
                await send(moda, client, sender)
            await read(client)
        await read(client)
    assert by_sender(span_exporter) == {
        ADA: ["from ada", "ANSWER_1", "from ada"],
        BOB: ["from bob"],
        CID: ["from cid"],
        NO_ONE: ["ANSWER_2", "ANSWER_3", "ANSWER_4"],
    }


@pytest.mark.parametrize(
    "senders, shared",
    [
        ([ADA, ("conv-1", "bob")], ("conv-1", None)),
        ([ADA, ("conv-1", None)], ("conv-1", None)),
        ([("conv-1", None), ("conv-2", None)], NO_ONE),
        ([ADA, ("conv-2", "ada")], ("conv-2", "ada")),  # one user, who goes on to another conversation
        ([ADA, BOB, BOB], NO_ONE),
        ([ADA, ("conv-2", "ada"), BOB], NO_ONE),
        ([ADA, ("conv-1", "bob"), ("conv-2", "bob"), ("conv-2", "bob")], NO_ONE),
    ],
)
async def test_a_reply_has_the_ids_that_all_senders_share(instrumentor, span_exporter, cli, moda, senders, shared):
    cli.turns = [answer(n) for n in range(len(senders))]
    async with ClaudeSDKClient(OPTIONS) as client:
        for sender in senders:
            await send(moda, client, sender)
            await read(client)
    assert by_sender(span_exporter)[shared][-1] == f"ANSWER_{len(senders) - 1}"


async def test_a_prompt_of_another_user_during_a_turn(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn()[:4], turn()[4:]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA)
        await first_messages(client.receive_response(), 4)
        await send(moda, client, BOB)
        await read(client)
    found = by_sender(span_exporter)
    assert "LOOKING_1" in found[ADA][1]
    assert "OUTPUT_1" in found[ADA][2]  # of the call in that reply
    assert found[BOB] == ["from bob"]
    assert found[NO_ONE] == ["ANSWER_1"]


async def test_text_after_the_prompt_of_another_user_is_a_reply_of_its_own(instrumentor, span_exporter, cli, moda):
    """An SDK can give no message ID, and two messages can have the same tokens."""
    tokens = {"tokens": usage(10, 0, 0, 1)} if "usage" in AssistantMessage.__dataclass_fields__ else {}
    cli.turns = [
        [init(), assistant(None, text("ANSWER_1"), **tokens)],
        [assistant(None, text("ANSWER_2"), **tokens), result(usage(10, 0, 0, 7))],
    ]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA)
        await first_messages(client.receive_response(), 2)
        await send(moda, client, BOB)
        await read(client)
    assert by_sender(span_exporter) == {ADA: ["from ada", "ANSWER_1"], BOB: ["from bob"], NO_ONE: ["ANSWER_2"]}
    assert total(span_exporter, "input_tokens") == 10
    assert total(span_exporter, "output_tokens") == 7


@needs_uuids
async def test_the_sdk_says_which_prompt_a_turn_answers(instrumentor, span_exporter, cli, moda):
    cli.turns = [turn(1), turn(2), [], [*answer(3, "3"), *answer(4, "4"), *answer(5)]]
    for n in (1, 2):
        cli.turns[n - 1][-1]["user_message_uuids"] = [str(n)]
    async with ClaudeSDKClient(OPTIONS) as client:
        for n, sender in enumerate((ADA, BOB), 1):
            await send(moda, client, sender, str(n))
            await read(client)
            assert ids(span_exporter) == {sender}
            assert messages(span_exporter) == conversation(n, f"from {sender[1]}")
            span_exporter.clear()
        for n, sender in enumerate((ADA, CID), 3):
            await send(moda, client, sender, str(n))
        for _ in range(3):
            await read(client)
    # The last turn answers no prompt.
    assert by_sender(span_exporter) == {
        ADA: ["from ada", "ANSWER_3"],
        CID: ["from cid", "ANSWER_4"],
        NO_ONE: ["ANSWER_5"],
    }


@needs_uuids
@pytest.mark.parametrize(
    "listed",
    [
        {},
        {"user_message_uuid": "bob"},  # an older CLI, which names only the last one
        {"user_message_uuids": []},
        {"user_message_uuids": ["ada", "bob"]},
        {"user_message_uuids": ["bob", "unknown"]},
        {"user_message_uuids": ["bob"] * 64},  # the CLI lists no more than this
        {"user_message_uuids": ["bob"], "origin": {"kind": "task-notification"}},
    ],
    ids=["none", "the last", "empty", "two", "unknown", "full", "injected"],
)
async def test_a_turn_that_can_be_about_more_than_the_prompt_listed(instrumentor, span_exporter, cli, moda, listed):
    cli.turns = [[], [init(), assistant("msg_1", text("ANSWER_1")), result(usage(1, 0, 0, 1), **listed)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA, "ada")
        await send(moda, client, BOB, "bob")
        await read(client)
    assert by_sender(span_exporter) == {ADA: ["from ada"], BOB: ["from bob"], NO_ONE: ["ANSWER_1"]}


@needs_uuids
async def test_a_prompt_without_a_uuid_can_be_in_any_turn(instrumentor, span_exporter, cli, moda):
    cli.turns = [[], answer(1, "bob")]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA)
        await send(moda, client, BOB, "bob")
        await read(client)
    assert by_sender(span_exporter) == {ADA: ["from ada"], BOB: ["from bob"], NO_ONE: ["ANSWER_1"]}


async def test_a_shared_client_that_is_not_read_to_the_result(instrumentor, span_exporter, cli, moda):
    cli.turns = [[], turn()[:-1]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA, "ada")
        await send(moda, client, BOB, "bob")
        await first_messages(client.receive_response(), 6)
    found = by_sender(span_exporter)
    assert (found.pop(ADA), found.pop(BOB)) == (["from ada"], ["from bob"])
    assert list(found) == [NO_ONE]
    assert len(found[NO_ONE]) == 3


async def test_a_prompt_that_was_not_sent_to_a_shared_client(instrumentor, span_exporter, cli, moda, monkeypatch):
    cli.turns = [[], turn()[:2]]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA, "ada")
        await send(moda, client, BOB, "bob")
        await first_messages(client.receive_response(), 2)
        sending = client._moda_recorder.prompt("still being sent", "lost")
        assert sending
    assert "still being sent" not in everything(span_exporter)
    assert {"from ada", "from bob"} <= {content for _, content in messages(span_exporter) if isinstance(content, str)}


async def test_prompts_that_the_cli_never_lists(instrumentor, span_exporter, cli, moda):
    cli.turns = [answer(n) for n in range(100)]
    async with ClaudeSDKClient(OPTIONS) as client:
        for n in range(100):
            await send(moda, client, (ADA, BOB)[n % 2], str(n))
            await read(client)
        assert len(client._moda_recorder._named) <= 64
        assert not client._moda_recorder._pending
    found = by_sender(span_exporter)
    assert found[ADA] == ["from ada", "ANSWER_0"] + ["from ada"] * 49
    assert found[BOB] == ["from bob"] * 50
    assert len(found[NO_ONE]) == 99


def background_agent(n, **extra):
    """A turn that starts an agent, which goes on after it."""
    return [
        init(),
        assistant(f"msg_{n}", tool_use("toolu_a", "Agent", subagent_type="scout", prompt="look")),
        tool_result("toolu_a", "launched"),
        result(usage(1, 0, 0, 1), **extra),
    ]


async def test_a_subagent_that_goes_on_after_its_turn(instrumentor, span_exporter, cli, moda):
    inside = [
        assistant("sub_1", tool_use("toolu_b", "Agent", subagent_type="helper", prompt="help"), parent="toolu_a"),
        assistant("sub_2", text("DEEP"), parent="toolu_b"),
        tool_result("toolu_b", "HELPED", parent="toolu_a"),
    ]
    cli.turns = [background_agent(1), [*inside, *answer(2)], [*inside, *answer(3)]]
    async with ClaudeSDKClient(OPTIONS) as client:
        for sender, expected in (ADA, {ADA}), (ADA, {ADA}), (BOB, {BOB, NO_ONE}):
            await send(moda, client, sender)
            await read(client)
            assert ids(span_exporter) == expected
            last = attributes(span_exporter)
            span_exporter.clear()
    lanes = {(span.get("claude_agent.parent_tool_use_id"), span.get("gen_ai.agent.name")) for span in last}
    assert lanes == {(None, None), ("toolu_a", "scout"), ("toolu_b", "helper")}


@needs_uuids
async def test_a_subagent_belongs_to_the_turn_that_started_it(instrumentor, span_exporter, cli, moda):
    agent = [
        init(),
        assistant("msg_2", tool_use("toolu_a", "Agent", subagent_type="scout", prompt="look")),
        assistant("sub_1", tool_use("toolu_b"), parent="toolu_a"),
        tool_result("toolu_b", "INSIDE", parent="toolu_a"),
        tool_result("toolu_a", "DONE"),
        *answer(3, "bob"),
    ]
    cli.turns = [answer(1, "ada"), agent]
    async with ClaudeSDKClient(OPTIONS) as client:
        await send(moda, client, ADA, "ada")
        await read(client)
        span_exporter.clear()
        await send(moda, client, BOB, "bob")
        await read(client)
    assert ids(span_exporter) == {BOB}
    assert len(attributes(span_exporter)) == 6


@pytest.mark.parametrize("uuids", [False, pytest.param(True, marks=needs_uuids)], ids=["", "with a uuid"])
@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
async def test_late_output_of_a_tool_needs_the_permission_of_everyone(
    instrumentor, span_exporter, cli, moda, monkeypatch, before, after, uuids
):
    """It comes in the turn of a request with another setting."""

    async def request(value, sender):
        context_api.attach(context_api.set_value("override_enable_content_tracing", value))
        await send(moda, client, sender, sender[1] if uuids else None)
        await read(client)

    def listed(uuid):
        return {"user_message_uuids": [uuid]} if uuids else {}

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    ended = {"type": "system", "subtype": "task_notification", "task_id": "task-1", "tool_use_id": "toolu_a"}
    ended |= {"status": "completed", "output_file": "", "summary": "x", "uuid": "x", "session_id": SESSION}
    late = [
        ended,
        assistant("sub_1", text("LATE TEXT"), parent="toolu_a"),
        tool_result("toolu_x", "LATE OUTPUT"),
        ended,
        *answer(2, **listed("bob")),
    ]
    cli.turns = [background_agent(1, **listed("ada")), late]
    async with ClaudeSDKClient(OPTIONS) as client:
        await in_request(moda, request(before, ADA))
        await in_request(moda, request(after, BOB))
    assert "LATE" not in everything(span_exporter)
    assert ("ANSWER_2" in everything(span_exporter)) == (after and uuids)


@pytest.mark.parametrize("ended", [True, False], ids=["", "no result"])
async def test_the_context_of_a_request_is_released(instrumentor, span_exporter, cli, ended):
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
        cli.turns.append(
            [
                init(),
                assistant(f"msg_{n}", tool_use(f"toolu_{n}", "Agent", prompt="look")),
                *([tool_result(f"toolu_{n}", "launched")] if ended else []),
                assistant(f"msg_{n}b", text("DONE")),
                result(usage(1, 0, 0, 1)),
            ]
        )
    async with ClaudeSDKClient(OPTIONS) as client:
        for _ in range(10):
            await asyncio.create_task(request(client))
        gc.collect()
        assert sum(held() is not None for held in requests) <= 1  # the last sender's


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
    # The replies after it can repeat what the other one asked.
    assert messages(span_exporter) == [("user", "allowed")]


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
    assert [json.loads(span["moda.exposures"]) for span in first] == [[exposure]] * 4
    assert [span.get("moda.prompt_version_id") for span in first] == [None, "pv_1", None, "pv_1"]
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
