"""Which copy of a field is used, and which turn a latency belongs to."""

import pytest

import moda
from moda.vapi.parser import extract_turns, normalize_payload
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def test_a_wrong_type_beside_the_call_replaces_nothing():
    own = {"messages": [{"role": "user", "content": "Hi"}]}
    report = {"type": "end-of-call-report", "call": {"artifact": own, "cost": 0}, "artifact": {"messages": "junk"}}
    call = normalize_payload({"message": {**report, "cost": 5}})["call"]
    assert (call["artifact"], call["cost"]) == (own, 0)


def _timings(latencies):
    turns = [{"role": role, "content": "Hello"} for role in ("assistant", "user", "assistant")]
    artifact = {"messages": turns, "performanceMetrics": {"turnLatencies": latencies}}
    return [turn.get("timing") for turn in extract_turns(artifact)]


def test_older_latencies_belong_to_turns_and_documented_ones_to_replies():
    older = [{"totalLatency": 10}, {"totalLatency": 20}]
    assert _timings(older) == older
    assert _timings([{"turnLatency": 10}]) == [None, {"turnLatency": 10}]


@pytest.mark.parametrize(
    "marks",
    [
        {"endpointingLatency": 0, "unmeasured": ["endpointing"]},
        {"unmeasured": ["endpointing"]},
        {"endpointingLatency": 3, "unmeasured": ["endpointing"]},
    ],
)
def test_a_reply_to_a_tool_result_can_have_a_latency_of_its_own(marks):
    call = {"id": "1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    messages = [
        {"role": "bot", "message": "Hello"},
        {"role": "user", "message": "Is it ready?"},
        {"role": "bot", "message": "One moment"},
        {"role": "tool_calls", "toolCalls": [call]},
        {"role": "tool_call_result", "toolCallId": "1", "result": "yes"},
        {"role": "bot", "message": "It is"},
        {"role": "user", "message": "Thanks"},
        {"role": "bot", "message": "Bye"},
    ]
    first, last = ({"turnLatency": total, "endpointingLatency": 5} for total in (10, 30))
    after_tool = {"turnLatency": 20, **marks}

    def timings(*latencies):
        artifact = {"messages": messages, "performanceMetrics": {"turnLatencies": list(latencies)}}
        return [turn.get("timing") for turn in extract_turns(artifact)]

    assert timings(first, after_tool, last) == [None, first, after_tool, last]
    assert timings(first, last) == [None, first, None, last]
    # A 0 that is not listed is a real 0. GPT-Live measures only the turn.
    for endpointing in ({"endpointingLatency": 0}, {"endpointingLatency": False}, {}):
        of_caller = {"turnLatency": 30, **endpointing}
        assert timings(first, of_caller) == [None, first, None, of_caller]


def test_the_first_entry_that_names_a_turn_is_used():
    first, second = {"turnIndex": 1, "modelLatency": 5}, {"turnIndex": 1, "modelLatency": 6}
    assert _timings([{}, first, second]) == [None, first]


def test_older_latencies_without_a_total_belong_to_turns_too():
    older = [{"modelLatency": 10}, {"modelLatency": 20}]
    assert _timings(older) == older
    assert _timings([{"modelLatency": 10}]) == [{"modelLatency": 10}, None]


@pytest.fixture
def record(monkeypatch):
    def run(report):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
        moda.process_vapi_end_of_call_report({"message": {"type": "end-of-call-report", **report}})
        return {span.name: span for span in exporter.get_finished_spans()}

    return run


@pytest.mark.parametrize("messages", [None, []])
def test_the_plain_transcript_is_kept_when_there_are_no_messages(record, messages, monkeypatch):
    text = "AI: Hi\nUser: I need help"
    report = {"artifact": {"messages": messages, "transcript": text}}
    spans = record(report)
    assert list(spans) == ["vapi.call"]
    assert spans["vapi.call"].attributes["vapi.call.transcript"] == text

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    assert "vapi.call.transcript" not in record(report)["vapi.call"].attributes


def test_the_plain_transcript_is_not_sent_next_to_the_messages(record):
    spans = record({"artifact": {"messages": [{"role": "user", "message": "Hi"}], "transcript": "User: Hi"}})
    assert "vapi.user.0" in spans
    assert "vapi.call.transcript" not in spans["vapi.call"].attributes


@pytest.mark.parametrize("messages", [None, []])
def test_openai_formatted_messages_are_used_when_there_are_no_others(record, messages):
    formatted = [
        {"role": "system", "content": "Be brief"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Hi"},
    ]
    report = {
        "artifact": {"messages": messages, "messagesOpenAIFormatted": formatted},
        "transcript": [{"role": "user", "message": "Not this"}],
    }
    spans = record(report)
    assert spans["vapi.turn.0"].attributes["llm.completions.0.content"] == "Hello"
    assert spans["vapi.user.0"].attributes["llm.prompts.0.content"] == "Hi"
    assert len(spans) == 3


@pytest.mark.parametrize("unusable", [[], ["junk"], None])
def test_the_latency_of_an_empty_turn_is_not_given_to_a_later_tool(record, unusable):
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", "tool_calls": unusable},
        {"role": "user", "content": "Hello?"},
        {"role": "assistant", "content": "Looking", "tool_calls": [{"id": "1", "function": {"name": "lookup"}}]},
    ]
    latencies = [{"turnIndex": 0, "modelLatency": 10}, {"turnIndex": 1, "modelLatency": 20}]
    spans = record({"artifact": {"messages": messages, "performanceMetrics": {"turnLatencies": latencies}}})
    assert spans["vapi.turn.1"].attributes["vapi.turn.model_latency_ms"] == 20
    assert "vapi.turn.model_latency_ms" not in spans["vapi.tool.lookup"].attributes


@pytest.mark.parametrize("result", [{"result": ""}, {"content": ""}])
def test_an_empty_tool_result_still_answers_its_call(record, result):
    """Moda stores no message without content."""
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "hold"}}]}
    spans = record({"artifact": {"messages": [call, {"role": "tool", "toolCallId": "1", **result}]}})
    attributes = spans["vapi.tool_result.hold"].attributes
    assert (attributes["llm.prompts.0.content"], attributes["llm.prompts.0.tool_call_id"]) == ('""', "1")

    missing = record({"artifact": {"messages": [call, {"role": "tool", "toolCallId": "1", "result": None}]}})
    assert "vapi.tool_result.hold" not in missing


def test_a_cost_type_that_cannot_be_encoded_does_not_lose_the_export(record):
    spans = record({"call": {"id": "c", "costs": [{"type": "od\ud83dd\n", "cost": 1}]}})
    assert spans["vapi.call"].attributes["vapi.cost.od?d?"] == 1
    assert encode_spans(list(spans.values())).SerializeToString()
