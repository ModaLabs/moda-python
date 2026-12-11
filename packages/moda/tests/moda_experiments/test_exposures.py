"""A decision is written on the spans the SDK sends for the conversation,
as the wire contract's `moda.exposures` attribute, on every instrumentation
path the SDK has.
"""

import asyncio
import contextvars
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import moda
from moda.experiments import clear_exposures, get_exposures
from moda.experiments._runtime import runtime
from traceloop.sdk.decorators import task, workflow
from traceloop.sdk import exposures as exposures_module
from traceloop.sdk.exposures import MAX_EXPOSURES, MAX_EXPOSURES_CHARS, exposures_attribute, stamp_exposures
from traceloop.sdk.tracing.tracing import default_span_processor_on_start

ATTRIBUTE = "moda.exposures"


@pytest.fixture(autouse=True)
def rules(clean_experiments, example_rules):
    runtime.configure(experiments=False, rules=example_rules)
    return example_rules


@workflow(name="turn")
def turn():
    """Stands for any span the SDK creates while handling a turn."""
    return "done"


def spans_named(exporter, name):
    return [span for span in exporter.get_finished_spans() if span.name == name]


def exposures_on(span):
    return json.loads(span.attributes[ATTRIBUTE])


# --------------------------------------------------- the attribute's format


def test_the_attribute_is_exactly_what_the_contract_specifies(exporter):
    """Form A of the wire contract: one string attribute holding a JSON array
    of exposure objects in snake_case. This is the contract's own example
    decision (salt k3f9, user-1 on a pro plan), byte for byte."""
    moda.conversation_id = "c_1"
    moda.user_id = "user-1"
    moda.decide(
        "support-agent.config",
        attributes={"plan": "pro"},
        default="control",
        default_value={"model": "model-a", "temperature": 0.2},
    )

    turn()

    (span,) = spans_named(exporter, "turn.workflow")
    assert span.attributes[ATTRIBUTE] == (
        '[{"key":"support-agent.config","option":"candidate","unit":"user","unit_id":"user-1",'
        '"probability":0.5,"rules_version":412,"epoch":1,"reason":"experiment",'
        '"context":{"plan":"pro"},"option_version":"51d7a3f0"}]'
    )


def test_several_experiments_in_one_conversation_are_one_array(exporter):
    moda.conversation_id = "c_1"
    moda.user_id = "user-1"
    moda.decide("support-agent.config", attributes={"plan": "pro"})
    moda.decide("support-agent", default="v1")
    moda.prompt("support.triage", default_value="pv_6f1d2c")

    turn()

    exposures = exposures_on(spans_named(exporter, "turn.workflow")[0])
    assert [exposure["key"] for exposure in exposures] == ["support-agent.config", "support-agent", "support.triage"]
    assert [exposure["unit"] for exposure in exposures] == ["user", "conversation", "user"]
    assert exposures[1]["unit_id"] == "c_1"
    assert all(exposure["reason"] == "experiment" for exposure in exposures)


def test_a_later_decision_for_the_same_key_replaces_the_earlier_one(rules, exporter):
    moda.conversation_id = "c_1"
    moda.decide("support-agent", default="v1")
    moda.decide("checkout.tooling", organization="org-1", default="control")
    rules["experiments"]["support-agent"]["status"] = "paused"
    runtime.set_rules(rules)  # as a refresh would: a new document
    moda.decide("support-agent", default="v1")

    turn()

    exposures = exposures_on(spans_named(exporter, "turn.workflow")[0])
    assert [(exposure["key"], exposure["reason"]) for exposure in exposures] == [
        ("checkout.tooling", "disabled"),
        ("support-agent", "disabled"),  # once, with the latest answer
    ]


def test_every_decision_is_stamped_whatever_its_reason(exporter):
    """Analysis counts only `experiment`; the rest show how often decisions fell back, and why."""
    moda.conversation_id = "c_1"
    moda.decide("support-agent.config", user="user-1", attributes={"plan": "free"}, default="control")
    moda.decide("checkout.tooling", organization="org-1", default="control")
    moda.decide("no-such-experiment", default="control")
    moda.decide("support.triage", default_value={"a": 1})  # no user: missing_unit; a value alone has no name
    moda.define_experiment("support-agent", options={"v0": 0}, default="v0").decide()

    turn()

    assert exposures_on(spans_named(exporter, "turn.workflow")[0]) == [
        {
            "key": "support-agent.config",
            "option": "control",
            "unit": "user",
            "unit_id": "user-1",
            "rules_version": 412,
            "epoch": 1,
            "reason": "targeting_miss",
            "context": {"plan": "free"},
        },
        {"key": "checkout.tooling", "option": "control", "rules_version": 412, "epoch": 2, "reason": "disabled"},
        {"key": "no-such-experiment", "option": "control", "rules_version": 412, "reason": "default"},
        {"key": "support.triage", "unit": "user", "rules_version": 412, "epoch": 3, "reason": "missing_unit"},
        {
            "key": "support-agent",
            "option": "v0",
            "unit": "conversation",
            "unit_id": "c_1",
            "rules_version": 412,
            "epoch": 14,
            "reason": "unknown_option",
        },
    ]


def test_with_no_rules_the_decision_is_still_stamped(exporter):
    runtime.configure(experiments=False)
    moda.conversation_id = "c_1"
    moda.decide("support-agent", default="v1")
    turn()
    assert exposures_on(spans_named(exporter, "turn.workflow")[0]) == [
        {"key": "support-agent", "option": "v1", "reason": "no_rules"}
    ]


def test_spans_carry_identity_but_no_exposure_when_no_decision_was_made(exporter):
    """Explicit identity applies independently of experiments; no decision is invented."""
    moda.conversation_id = "c_1"
    turn()
    (span,) = spans_named(exporter, "turn.workflow")
    assert span.attributes["moda.conversation_id"] == "c_1"
    assert "moda.exposures" not in span.attributes
    assert not [name for name in span.attributes if name.startswith("moda.experiment")]
    assert exposures_attribute() is None


def test_the_span_that_is_open_when_the_decision_is_made_gets_it_too(exporter):
    @workflow(name="handler")
    def handler():
        moda.decide("support-agent", conversation="c_1", default="v1")
        return turn()

    handler()
    assert exposures_on(spans_named(exporter, "handler.workflow")[0])[0]["key"] == "support-agent"
    assert exposures_on(spans_named(exporter, "turn.workflow")[0])[0]["key"] == "support-agent"


def test_only_what_targeting_could_see_is_logged_as_context():
    moda.conversation_id = "c_1"
    moda.decide(
        "support-agent",
        attributes={
            "plan": "pro",
            "seats": 12,
            "ratio": 0.5,
            "trial": False,
            "moda.user_id": "spoofed",
            "tags": ["a", "b"],
            "nothing": None,
            "nan": float("nan"),
            "n" * 65: "name too long",
            "essay": "x" * 257,
            "edge": "x" * 256,
        },
    )
    assert get_exposures()[0]["context"] == {
        "plan": "pro",
        "seats": 12,
        "ratio": 0.5,
        "trial": False,
        "edge": "x" * 256,
    }


def test_context_and_exposures_stay_within_what_ingest_keeps():
    moda.conversation_id = "c_1"
    moda.decide("support-agent", attributes={f"attribute-{n}": n for n in range(50)})
    assert len(get_exposures()[0]["context"]) == 32

    for number in range(30):
        moda.decide(f"experiment-{number}")
    kept = [exposure["key"] for exposure in get_exposures()]
    assert len(kept) == MAX_EXPOSURES
    assert kept[-1] == "experiment-29"  # the oldest go, they were already sent


def test_the_attribute_stays_under_the_length_ingest_accepts():
    moda.conversation_id = "c_1"
    big = {f"attribute-{n}": "x" * 256 for n in range(32)}  # about 9,000 characters a decision
    for number in range(12):
        moda.decide(f"experiment-{number}", attributes=big)
    value = exposures_attribute()
    assert len(value) <= MAX_EXPOSURES_CHARS
    kept = [exposure["key"] for exposure in json.loads(value)]
    assert 1 < len(kept) < 12
    assert kept[-1] == "experiment-11"  # the oldest go first


def test_an_id_no_exporter_could_encode_does_not_break_the_span(exporter):
    """A lone surrogate is legal in a Python string and fatal in a protobuf one."""
    moda.conversation_id = "broken-\ud83d-id"
    moda.decide("support-agent", default="v1")
    turn()
    value = spans_named(exporter, "turn.workflow")[0].attributes[ATTRIBUTE]
    value.encode("utf-8")
    assert json.loads(value)[0]["unit_id"] == "broken-\ud83d-id"


# ------------------------------------------------------ the conversation scope


def test_decisions_stop_at_the_end_of_the_conversation(exporter):
    """A thread serves one request after another. The first one's decisions
    must not ride on the second one's spans."""
    moda.conversation_id = "c_1"
    moda.decide("support-agent", default="v1")
    turn()

    moda.conversation_id = "c_2"
    turn()
    moda.decide("support-agent.config", user="user-1", attributes={"plan": "pro"})
    turn()

    first, second, third = spans_named(exporter, "turn.workflow")
    assert [exposure["unit_id"] for exposure in exposures_on(first)] == ["c_1"]
    assert ATTRIBUTE not in second.attributes
    assert [exposure["key"] for exposure in exposures_on(third)] == ["support-agent.config"]


def test_decisions_stop_when_the_user_changes(exporter):
    moda.user_id = "user-1"
    moda.decide("support-agent.config", attributes={"plan": "pro"})
    turn()
    moda.user_id = "user-9"
    turn()
    moda.user_id = None
    turn()

    first, second, third = spans_named(exporter, "turn.workflow")
    assert ATTRIBUTE in first.attributes
    assert ATTRIBUTE not in second.attributes
    assert ATTRIBUTE not in third.attributes


def test_the_conversation_context_manager_scopes_decisions(exporter):
    with moda.set_conversation_id("c_1"):
        moda.decide("support-agent", default="v1")
        turn()
    turn()

    inside, outside = spans_named(exporter, "turn.workflow")
    assert exposures_on(inside)[0]["unit_id"] == "c_1"
    assert ATTRIBUTE not in outside.attributes


def test_a_decision_made_before_the_ids_are_set_still_lands(exporter):
    moda.decide("support-agent", conversation="c_1", default="v1")
    moda.conversation_id = "c_1"
    turn()
    assert exposures_on(spans_named(exporter, "turn.workflow")[0])[0]["unit_id"] == "c_1"


def test_clear_exposures_forgets_the_decisions(exporter):
    moda.conversation_id = "c_1"
    moda.decide("support-agent", default="v1")
    assert get_exposures()
    clear_exposures()
    turn()
    assert ATTRIBUTE not in spans_named(exporter, "turn.workflow")[0].attributes


def test_ids_passed_to_the_call_say_where_the_decision_belongs(exporter):
    """`decide(conversation=...)` for another conversation than the current
    one is not written on the current one's spans."""
    moda.conversation_id = "c_1"
    moda.decide("support-agent", conversation="c_2", default="v1")
    turn()
    moda.conversation_id = "c_2"
    turn()

    first, second = spans_named(exporter, "turn.workflow")
    assert ATTRIBUTE not in first.attributes
    assert exposures_on(second)[0]["unit_id"] == "c_2"


def test_a_decision_for_a_user_joins_that_users_spans(exporter):
    moda.decide("support-agent.config", user="user-1", attributes={"plan": "pro"})
    turn()  # nobody is set yet
    moda.user_id = "user-1"
    moda.conversation_id = "c_1"
    turn()

    first, second = spans_named(exporter, "turn.workflow")
    assert ATTRIBUTE not in first.attributes
    assert exposures_on(second)[0]["unit_id"] == "user-1"


def test_with_no_ids_a_decision_stays_within_the_trace_it_was_made_in(exporter):
    """Automatic conversation IDs: nothing is set in context. A decision made
    while handling a request is written on that request's spans and never on
    the next request's, though the same thread handles both."""

    @workflow(name="request")
    def request(decide):
        if decide:
            moda.decide("no-such-experiment", default="control")
        return turn()

    request(decide=True)
    request(decide=False)

    with_decision, without = spans_named(exporter, "request.workflow")
    inner_with, inner_without = spans_named(exporter, "turn.workflow")
    assert exposures_on(with_decision)[0]["key"] == "no-such-experiment"
    assert exposures_on(inner_with)[0]["key"] == "no-such-experiment"
    assert ATTRIBUTE not in without.attributes
    assert ATTRIBUTE not in inner_without.attributes


def test_a_decision_that_belongs_to_nothing_is_not_written_and_says_so_once(exporter, caplog, monkeypatch):
    monkeypatch.setattr(exposures_module, "_warned_unattached", set())
    with caplog.at_level("WARNING", logger="moda.experiments"):
        first = moda.decide("support-agent", default="v1")  # no conversation, no user, no span
        moda.decide("support-agent", default="v1")
        moda.decide("checkout.tooling", default="control")
    turn()

    assert first.reason == "missing_unit" and first.option == "v1"  # the decision itself is unaffected
    assert ATTRIBUTE not in spans_named(exporter, "turn.workflow")[0].attributes
    warnings = [record for record in caplog.records if "cannot be written on a trace" in record.getMessage()]
    assert len(warnings) == 2  # once per experiment


def test_stamp_false_decides_without_writing_anything(exporter):
    moda.conversation_id = "c_1"
    moda.user_id = "user-1"
    peeked = moda.decide("support-agent", default="v1", stamp=False)
    moda.prompt("support.triage", default_value="pv_6f1d2c", stamp=False)
    moda.define_experiment("support-agent.config", options={"control": 1, "candidate": 2}, default="control").decide(
        attributes={"plan": "pro"}, stamp=False
    )
    turn()

    assert peeked.reason == "experiment"
    assert ATTRIBUTE not in spans_named(exporter, "turn.workflow")[0].attributes
    assert get_exposures() == []


def test_each_thread_has_its_own_decisions(exporter):
    barrier = threading.Barrier(8)
    seen = {}

    def handle(number):
        moda.set_conversation_id_value(f"c_{number}")
        barrier.wait(5)
        moda.decide("support-agent", default="v1")
        barrier.wait(5)
        seen[number] = get_exposures()

    threads = [threading.Thread(target=handle, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert {number: [exposure["unit_id"] for exposure in found] for number, found in seen.items()} == {
        number: [f"c_{number}"] for number in range(8)
    }
    assert get_exposures() == []  # and none of it reached this thread


@pytest.mark.asyncio
async def test_each_asyncio_task_has_its_own_decisions(exporter):
    async def handle(number):
        moda.set_conversation_id_value(f"c_{number}")
        await asyncio.sleep(0)
        moda.decide("support-agent", default="v1")
        await asyncio.sleep(0)
        child = asyncio.ensure_future(asyncio.sleep(0, result=None))  # a child task inherits them
        await child
        turn()
        return get_exposures()

    results = await asyncio.gather(*(asyncio.ensure_future(handle(number)) for number in range(20)))
    assert [[exposure["unit_id"] for exposure in found] for found in results] == [[f"c_{n}"] for n in range(20)]
    stamped = sorted(exposures_on(span)[0]["unit_id"] for span in spans_named(exporter, "turn.workflow"))
    assert stamped == sorted(f"c_{n}" for n in range(20))
    assert get_exposures() == []


# ------------------------------------------- every instrumentation path


CHAT_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello."}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}

RESPONSES_REPLY = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-4o-mini",
    "status": "completed",
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello.", "annotations": []}],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}

ANTHROPIC_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-3-haiku-20240307",
    "content": [{"type": "text", "text": "Hello."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 2},
}


@pytest.fixture
def providers():
    """A local server that answers like the model providers, so the real
    client libraries and the real instrumentation run, with no network and
    whatever HTTP library the client uses."""
    replies = {
        "/chat/completions": CHAT_COMPLETION,
        "/responses": RESPONSES_REPLY,
        "/v1/messages": ANTHROPIC_MESSAGE,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps(replies[self.path.split("?")[0]]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def openai_client(base_url):
    from openai import OpenAI

    return OpenAI(api_key="test", base_url=base_url, max_retries=0)


EXPECTED = [
    {
        "key": "support-agent.config",
        "option": "candidate",
        "unit": "user",
        "unit_id": "user-1",
        "probability": 0.5,
        "rules_version": 412,
        "epoch": 1,
        "reason": "experiment",
        "context": {"plan": "pro"},
        "option_version": "51d7a3f0",
    },
    {
        "key": "support.triage",
        "option": "v6",
        "unit": "user",
        "unit_id": "user-1",
        "probability": 0.9,
        "rules_version": 412,
        "epoch": 3,
        "reason": "experiment",
    },
]


@pytest.fixture
def decided():
    """A conversation in two experiments, as the paths below find it."""
    moda.conversation_id = "c_1"
    moda.user_id = "user-1"
    moda.decide("support-agent.config", attributes={"plan": "pro"})
    moda.prompt("support.triage", default_value="pv_6f1d2c")


def test_path_openai_chat_completions(decided, exporter, providers):
    openai_client(providers).chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}]
    )
    (span,) = spans_named(exporter, "openai.chat")
    assert exposures_on(span) == EXPECTED
    assert span.attributes["moda.conversation_id"] == "c_1"
    assert span.attributes["moda.user_id"] == "user-1"
    # The prompt form attributes the model call to the version used.
    assert span.attributes["moda.prompt_key"] == "support.triage"
    assert span.attributes["moda.prompt_version_id"] == "pv_6f1d2c"


def test_path_openai_responses(decided, exporter, providers):
    openai_client(providers).responses.create(model="gpt-4o-mini", input="Hi")
    (span,) = spans_named(exporter, "openai.response")
    assert exposures_on(span) == EXPECTED
    assert span.attributes["moda.conversation_id"] == "c_1"
    # The prompt form attributes this model call too, as it does a chat completion.
    assert span.attributes["moda.prompt_key"] == "support.triage"
    assert span.attributes["moda.prompt_version_id"] == "pv_6f1d2c"


def test_path_anthropic_messages(decided, exporter, providers):
    from anthropic import Anthropic

    try:
        client = Anthropic(api_key="test", base_url=providers, max_retries=0)
    except TypeError:
        # anthropic releases from before httpx 0.28 cannot build their own HTTP client with it.
        import httpx

        client = Anthropic(api_key="test", base_url=providers, max_retries=0, http_client=httpx.Client())
    client.messages.create(
        model="claude-3-haiku-20240307", max_tokens=16, messages=[{"role": "user", "content": "Hi"}]
    )
    (span,) = spans_named(exporter, "anthropic.chat")
    assert exposures_on(span) == EXPECTED
    assert span.attributes["moda.conversation_id"] == "c_1"
    assert span.attributes["moda.prompt_version_id"] == "pv_6f1d2c"


def test_path_workflow_and_task_decorators(decided, exporter):
    @task(name="lookup")
    def lookup():
        return 1

    @workflow(name="answer")
    def answer():
        return lookup()

    answer()
    assert exposures_on(spans_named(exporter, "answer.workflow")[0]) == EXPECTED
    assert exposures_on(spans_named(exporter, "lookup.task")[0]) == EXPECTED


def test_path_wrapped_option_function(decided, exporter, providers):
    @moda.option("support-agent", "v1")
    def agent_v1():
        return openai_client(providers).chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}]
        )

    moda.experiment("support-agent", default=agent_v1, options=[agent_v1]).run()

    (option_span,) = spans_named(exporter, "moda.experiment.option")
    (chat_span,) = spans_named(exporter, "openai.chat")
    keys = ["support-agent.config", "support.triage", "support-agent"]
    assert [exposure["key"] for exposure in exposures_on(option_span)] == keys
    assert [exposure["key"] for exposure in exposures_on(chat_span)] == keys  # everything inside is tagged
    assert chat_span.parent.span_id == option_span.context.span_id


def test_path_openclaw_operation(decided, exporter):
    with moda.trace_openclaw_operation("agent.run"):
        pass
    assert exposures_on(spans_named(exporter, "openclaw.agent.run")[0]) == EXPECTED


def test_path_vapi_end_of_call_report(decided, exporter):
    from tests.vapi.fixtures import SAMPLE_PAYLOAD

    # The report is for the conversation and user the decisions were made for.
    moda.process_vapi_end_of_call_report(SAMPLE_PAYLOAD, {"conversation_id": "c_1", "user_id": "user-1"})
    spans = [span for span in exporter.get_finished_spans() if span.name.startswith("vapi.")]
    assert spans
    assert all(exposures_on(span) == EXPECTED for span in spans)


def test_path_manual_llm_span(decided, exporter):
    from traceloop.sdk.tracing.manual import LLMMessage, track_llm_call

    with track_llm_call(vendor="custom", type="chat") as span:
        span.report_request(model="m", messages=[LLMMessage(role="user", content="Hi")])
    (llm_span,) = spans_named(exporter, "custom.chat")
    assert exposures_on(llm_span) == EXPECTED
    # The prompt form attributes this model call to the version used.
    assert llm_span.attributes["moda.prompt_key"] == "support.triage"
    assert llm_span.attributes["moda.prompt_version_id"] == "pv_6f1d2c"


# --------------------------- without Moda's span processor, and deferred spans


class RecordingSpan:
    def __init__(self):
        self.attributes = {}

    def is_recording(self):
        return True

    def set_attribute(self, name, value):
        self.attributes[name] = value


def plain_span():
    """A real span from a tracer provider that knows nothing about Moda."""
    return TracerProvider().get_tracer("customer").start_span("llm-call")


@pytest.mark.asyncio
async def test_openai_chat_stamps_where_it_sets_the_conversation_id(decided, providers):
    """The instrumentation writes the decisions itself, next to
    `moda.conversation_id`, so they are there even on a tracer provider that
    does not have Moda's span processor."""
    from opentelemetry.instrumentation.openai.shared.chat_wrappers import _handle_request

    span = plain_span()
    assert ATTRIBUTE not in span.attributes
    await _handle_request(
        span,
        {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
        openai_client(providers).chat.completions,
    )
    assert json.loads(span.attributes[ATTRIBUTE]) == EXPECTED
    assert span.attributes["moda.conversation_id"] == "c_1"


@pytest.mark.asyncio
async def test_anthropic_stamps_where_it_sets_the_conversation_id(decided):
    from opentelemetry.instrumentation.anthropic.span_utils import aset_input_attributes

    span = plain_span()
    await aset_input_attributes(span, {"model": "claude", "messages": [{"role": "user", "content": "Hi"}]})
    assert json.loads(span.attributes[ATTRIBUTE]) == EXPECTED
    assert span.attributes["moda.conversation_id"] == "c_1"


def test_openai_responses_keeps_the_decisions_of_the_request(decided):
    """A Responses span is created when the stream ends, possibly in another
    context. It carries the decisions that were in force when the request was
    made, like the conversation ID."""
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        TracedData,
        _capture_conversation_ids,
        set_data_attributes,
    )

    captured = _capture_conversation_ids()

    def later_in_another_context():
        moda.set_conversation_id_value("another-conversation")
        moda.decide("support-agent", default="v1")
        traced = TracedData.model_construct(
            start_time=0, response_id="resp", tools=None, instructions=None, usage=None, input="Hi",
            output_blocks={}, output_text="Hello.", response_model=None, request_model=None,
            request_reasoning_summary=None, request_reasoning_effort=None, response_reasoning_effort=None,
            request_service_tier=None, response_service_tier=None, conversation_ids=captured,
        )
        span = RecordingSpan()
        set_data_attributes(traced, span)
        return span

    span = contextvars.copy_context().run(later_in_another_context)
    assert json.loads(span.attributes[ATTRIBUTE]) == EXPECTED
    assert span.attributes["moda.conversation_id"] == "c_1"


def test_a_tracer_provider_of_the_customers_own_can_use_the_same_hook(decided):
    """`default_span_processor_on_start` is the SDK's hook for a provider the
    customer builds: it stamps decisions as it stamps everything else."""

    class Processor(SimpleSpanProcessor):
        def on_start(self, span, parent_context=None):
            default_span_processor_on_start(span, parent_context)

    own = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(Processor(own))
    with provider.get_tracer("customer").start_as_current_span("their-span"):
        pass
    assert json.loads(own.get_finished_spans()[0].attributes[ATTRIBUTE]) == EXPECTED


def test_stamping_never_raises():
    class Hostile:
        def set_attribute(self, *args):
            raise RuntimeError("no")

        def is_recording(self):
            raise RuntimeError("no")

    moda.decide("support-agent", conversation="c_1")
    stamp_exposures(Hostile())
    stamp_exposures(None)
    assert trace.get_current_span() is not None


def test_sharing_a_trace_does_not_move_a_decision_to_another_conversation(exporter):
    """A batch job handles several conversations under one trace. Each span
    carries only the decisions made for its own conversation."""

    @workflow(name="batch")
    def batch():
        moda.conversation_id = "c_1"
        moda.decide("support-agent", conversation="c_2", default="v1")  # for another conversation
        moda.prompt("support.triage", user="user-1", conversation="c_2", default_value="pv_6f1d2c")
        turn()
        moda.conversation_id = "c_2"
        turn()

    batch()

    outer = spans_named(exporter, "batch.workflow")[0]
    first, second = spans_named(exporter, "turn.workflow")
    assert first.context.trace_id == second.context.trace_id == outer.context.trace_id
    assert ATTRIBUTE not in first.attributes  # c_1's span, c_2's decisions
    assert ATTRIBUTE not in outer.attributes  # it was c_1's span when they were made
    assert {exposure["key"] for exposure in exposures_on(second)} == {"support-agent", "support.triage"}


def test_sharing_a_trace_does_not_move_a_prompt_version_to_another_conversation(exporter):
    from moda.experiments._options import _tracer

    def model_call():
        _tracer().start_span("custom.chat", attributes={"llm.request.type": "chat"}).end()

    @workflow(name="batch")
    def batch():
        moda.conversation_id = "c_1"
        moda.user_id = "user-1"
        moda.prompt("support.triage", default_value="pv_6f1d2c")
        model_call()
        moda.conversation_id = "c_2"
        model_call()

    batch()
    first, second = spans_named(exporter, "custom.chat")
    assert first.attributes["moda.prompt_version_id"] == "pv_6f1d2c"
    assert "moda.prompt_version_id" not in second.attributes
    assert ATTRIBUTE not in second.attributes


def test_a_decision_for_a_user_does_not_ride_on_another_users_spans_in_one_trace(exporter):
    @workflow(name="batch")
    def batch():
        moda.user_id = "user-1"
        moda.decide("support-agent.config", attributes={"plan": "pro"})
        turn()
        moda.user_id = "user-9"
        turn()

    batch()
    first, second = spans_named(exporter, "turn.workflow")
    assert exposures_on(first)[0]["unit_id"] == "user-1"
    assert ATTRIBUTE not in second.attributes



def test_an_open_span_is_judged_by_its_own_ids_not_by_the_context(exporter):
    """The span says whose it is. A decision for another conversation, made
    after the context moved on, is not written on it."""
    from moda.experiments._options import _tracer

    with _tracer().start_as_current_span("llm-call") as span:
        span.set_attribute("moda.conversation_id", "c_1")
        moda.conversation_id = "c_2"
        moda.decide("support-agent", default="v1")
    assert ATTRIBUTE not in spans_named(exporter, "llm-call")[0].attributes


def _responses_turn(captured):
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import TracedData

    return TracedData.model_construct(
        start_time=0, response_id="resp", tools=None, instructions=None, usage=None, input="Hi",
        output_blocks={}, output_text="Hello.", response_model=None, request_model=None,
        request_reasoning_summary=None, request_reasoning_effort=None, response_reasoning_effort=None,
        request_service_tier=None, response_service_tier=None, conversation_ids=captured,
    )


def test_a_responses_request_with_no_decisions_gets_none_from_whoever_collects_it(exporter):
    """A background response is created for c_1, which decided nothing, and
    collected later while c_2, which did decide, is current. The span is
    c_1's and carries no decision."""
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        _capture_conversation_ids,
        set_data_attributes,
    )
    from moda.experiments._options import _tracer

    moda.conversation_id = "c_1"
    captured = _capture_conversation_ids()
    assert captured["exposures"] is None

    moda.conversation_id = "c_2"
    moda.decide("support-agent", default="v1")
    span = _tracer().start_span("openai.response")  # the span processor stamps c_2's decision
    assert ATTRIBUTE in span.attributes
    set_data_attributes(_responses_turn(captured), span)
    span.end()

    (finished,) = spans_named(exporter, "openai.response")
    assert finished.attributes["moda.conversation_id"] == "c_1"
    assert ATTRIBUTE not in finished.attributes


def test_a_responses_request_keeps_its_own_decisions_over_the_collectors(exporter):
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        _capture_conversation_ids,
        set_data_attributes,
    )
    from moda.experiments._options import _tracer

    moda.conversation_id = "c_1"
    moda.decide("support-agent", default="v1")
    captured = _capture_conversation_ids()

    moda.conversation_id = "c_2"
    moda.decide("no-such-experiment", default="control")
    span = _tracer().start_span("openai.response")
    set_data_attributes(_responses_turn(captured), span)
    span.end()

    (finished,) = spans_named(exporter, "openai.response")
    assert [(e["key"], e["unit_id"]) for e in exposures_on(finished)] == [("support-agent", "c_1")]


# ---------------- ambient identity goes on workflow spans only


def test_vapi_spans_keep_the_calls_identity_under_another_ambient_identity(exporter):
    """A webhook worker has its own conversation and user set. The call's
    turns belong to the caller, like the call span, never to the worker."""
    from tests.vapi.fixtures import SAMPLE_PAYLOAD

    moda.conversation_id = "processing-conversation"
    moda.user_id = "processing-user"
    moda.process_vapi_end_of_call_report(
        SAMPLE_PAYLOAD, {"conversation_id": "caller-conversation", "user_id": "caller-user"}
    )

    spans = [span for span in exporter.get_finished_spans() if span.name.startswith("vapi.")]
    (call,) = [span for span in spans if span.name == "vapi.call"]
    children = [span for span in spans if span is not call]
    assert call.attributes["moda.conversation_id"] == "caller-conversation"
    assert call.attributes["moda.user_id"] == "caller-user"
    assert children
    for span in children:
        assert span.attributes.get("moda.conversation_id") != "processing-conversation", span.name
        assert span.attributes.get("moda.user_id") != "processing-user", span.name


def test_a_collected_response_without_a_user_does_not_take_the_collectors():
    """A Responses request made with no user, finished later under another
    user: the span is created then, and must not be given that user."""
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        TracedData,
        _capture_conversation_ids,
        set_data_attributes,
    )

    own = InMemorySpanExporter()
    provider = TracerProvider()

    class Processor(SimpleSpanProcessor):
        def on_start(self, span, parent_context=None):
            default_span_processor_on_start(span, parent_context)

    provider.add_span_processor(Processor(own))

    moda.conversation_id = "original-conversation"
    captured = _capture_conversation_ids()  # no user at request time

    def collect():
        moda.set_user_id_value("collector-user")
        moda.set_conversation_id_value("collector-conversation")
        traced = TracedData.model_construct(
            start_time=0, response_id="resp", tools=None, instructions=None, usage=None, input="Hi",
            output_blocks={}, output_text="Hello.", response_model=None, request_model=None,
            request_reasoning_summary=None, request_reasoning_effort=None, response_reasoning_effort=None,
            request_service_tier=None, response_service_tier=None, conversation_ids=captured,
        )
        span = provider.get_tracer("openai").start_span("openai.response")
        set_data_attributes(traced, span)
        span.end()

    contextvars.copy_context().run(collect)
    (span,) = own.get_finished_spans()
    assert span.attributes["moda.conversation_id"] == "original-conversation"
    assert "moda.user_id" not in span.attributes


def test_workflow_and_task_spans_still_carry_the_identity_set_in_code(exporter):
    moda.conversation_id = "c_1"
    moda.user_id = "user-1"

    @task(name="step")
    def step():
        return 1

    @workflow(name="root")
    def root():
        return step()

    root()
    for name in ("root.workflow", "step.task"):
        (span,) = spans_named(exporter, name)
        assert span.attributes["moda.conversation_id"] == "c_1"
        assert span.attributes["moda.user_id"] == "user-1"


# ---------------- a span's owner decides what is stamped when it starts


def test_a_vapi_report_does_not_take_the_decisions_of_whoever_processes_it(exporter):
    """A worker made a decision for its own conversation, then processes
    another caller's report. The caller's spans carry none of it."""
    from tests.vapi.fixtures import SAMPLE_PAYLOAD

    moda.conversation_id = "processing-conversation"
    moda.user_id = "user-1"
    moda.decide("support-agent", default="v1")
    moda.decide("support-agent.config", attributes={"plan": "pro"})  # decided for the user
    moda.prompt("support.triage", default_value="pv_6f1d2c")

    moda.process_vapi_end_of_call_report(
        SAMPLE_PAYLOAD, {"conversation_id": "caller-conversation", "user_id": "caller-user"}
    )

    spans = [span for span in exporter.get_finished_spans() if span.name.startswith("vapi.")]
    assert len(spans) > 1
    for span in spans:
        assert ATTRIBUTE not in span.attributes, span.name
        assert "moda.prompt_version_id" not in span.attributes, span.name
    # And the worker's own identity and decisions are back afterwards.
    assert (moda.conversation_id, moda.user_id) == ("processing-conversation", "user-1")
    turn()
    assert len(exposures_on(spans_named(exporter, "turn.workflow")[0])) == 3


def test_a_span_started_for_someone_else_does_not_take_the_current_decisions(exporter):
    moda.conversation_id = "c_1"
    moda.user_id = "user-1"
    moda.decide("support-agent", default="v1")
    moda.prompt("support.triage", default_value="pv_6f1d2c")

    tracer = trace.get_tracer("customer")
    other = {"moda.conversation_id": "other-conversation", "moda.user_id": "other-user", "llm.request.type": "chat"}
    with tracer.start_as_current_span("theirs", attributes=other):
        pass
    with tracer.start_as_current_span("ours", attributes={"moda.conversation_id": "c_1", "llm.request.type": "chat"}):
        pass

    (theirs,) = spans_named(exporter, "theirs")
    (ours,) = spans_named(exporter, "ours")
    assert ATTRIBUTE not in theirs.attributes
    assert "moda.prompt_version_id" not in theirs.attributes
    assert [exposure["key"] for exposure in exposures_on(ours)] == ["support-agent", "support.triage"]
    assert ours.attributes["moda.prompt_version_id"] == "pv_6f1d2c"


def test_a_manual_llm_span_started_without_a_prompt_decision_has_no_prompt_attributes(exporter):
    from traceloop.sdk.tracing.manual import track_llm_call

    moda.conversation_id = "c_1"
    with track_llm_call(vendor="custom", type="chat"):
        pass
    (span,) = spans_named(exporter, "custom.chat")
    assert "moda.prompt_key" not in span.attributes
    assert "moda.prompt_version_id" not in span.attributes
