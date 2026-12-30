"""Vapi's documented end-of-call report, from the payload to the exported spans.

The report and what must be recorded for it are in end_of_call_report.json,
which moda-node uses too.
"""

import copy
import json
import logging
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import moda
from moda.vapi.parser import extract_costs, extract_tool_calls, extract_turns, get_turn_timing, normalize_payload
from tests.vapi.fixtures import SAMPLE_PAYLOAD
from traceloop.sdk.tracing.tracing import get_default_span_processor

FIXTURE = json.loads((Path(__file__).parent / "end_of_call_report.json").read_text())
EXPECTED = FIXTURE["expected"]
JUNK = ["junk", 7, -1.5, True, [], {}, [None], ["junk"], [[]], {"junk": None}, float("nan"), 10**400]


@pytest.fixture
def payload():
    return copy.deepcopy(FIXTURE["payload"])


@pytest.fixture
def exporter(monkeypatch):
    """What Moda's own span processor exports, apart from the processors other tests add to the global provider."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    return exporter


@pytest.fixture
def record(exporter, caplog):
    """Process a payload and return its spans, oldest first. Fails if the last-resort guard was needed."""

    def run(report, options=None):
        exporter.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert moda.process_vapi_end_of_call_report(report, options) is None
        assert [r.getMessage() for r in caplog.records if r.name == "moda.vapi"] == []
        # An attribute of a type OpenTelemetry cannot send is dropped with a warning.
        assert [r.getMessage() for r in caplog.records if "Invalid type" in r.getMessage()] == []
        return sorted(exporter.get_finished_spans(), key=lambda span: span.start_time)

    return run


def messages(spans):
    found = [span for span in spans if "moda.message_order" in span.attributes]
    return sorted(found, key=lambda span: span.attributes["moda.message_order"])


def text_of(span):
    attributes = span.attributes
    return attributes.get("llm.prompts.0.content") or attributes.get("llm.completions.0.content")


def texts(spans):
    return [text_of(span) for span in messages(spans)]


def paths(value, prefix=()):
    """The path of every field and list item, outermost first."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, item in items:
        yield (*prefix, key)
        yield from paths(item, (*prefix, key))


def replaced(report, path, value):
    changed = copy.deepcopy(report)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return changed


class TestSharedFixture:
    def test_every_message_is_recorded_in_order(self, record, payload):
        spans = messages(record(payload))

        assert [span.name for span in spans] == [message["span"] for message in EXPECTED["messages"]]
        for span, message in zip(spans, EXPECTED["messages"]):
            attributes = dict(span.attributes)
            assert attributes["moda.message_order"] == message["order"]
            assert span.start_time == message["time"] * 1_000_000
            side = "completions" if message["role"] == "assistant" else "prompts"
            assert attributes[f"llm.{side}.0.role"] == message["role"]
            assert text_of(span) == message.get("text", message.get("tool_result", {}).get("content"))
            if "tool_call" in message:
                for name, value in message["tool_call"].items():
                    assert attributes[f"llm.completions.0.tool_calls.0.{name}"] == value
                assert attributes["tool.name"] == message["tool_call"]["name"]
                assert attributes["tool.call_id"] == message["tool_call"]["id"]
                assert attributes["tool.parameters"] == message["tool_call"]["arguments"]
                assert attributes["tool.result"]
            if "tool_result" in message:
                assert attributes["llm.prompts.0.tool_call_id"] == message["tool_result"]["tool_call_id"]
            latency = {name: value for name, value in attributes.items() if name.startswith("vapi.turn.")}
            assert latency == message.get("latency", {})

    def test_call_and_transfers_are_recorded(self, record, payload):
        spans = record(payload)

        call = dict(next(span for span in spans if span.name == "vapi.call").attributes)
        assert json.loads(call.pop("vapi.analysis.structured_data")) == EXPECTED["structured_data"]
        assert {name: value for name, value in call.items() if not name.startswith("moda.")} == EXPECTED["call"]

        transfers = [span for span in spans if span.name == "vapi.transfer"]
        assert [
            {name: value for name, value in span.attributes.items() if name.startswith("vapi.")} for span in transfers
        ] == EXPECTED["transfers"]

    def test_everything_is_in_the_calls_conversation_and_trace(self, record, payload):
        spans = record(payload)

        assert len(spans) == 1 + len(EXPECTED["messages"]) + len(EXPECTED["transfers"])
        assert {span.attributes["moda.conversation_id"] for span in spans} == {EXPECTED["conversation_id"]}
        assert {span.attributes["moda.user_id"] for span in spans} == {EXPECTED["user_id"]}
        assert len({span.context.trace_id for span in spans}) == 1

        overridden = record(payload, {"conversation_id": "session", "user_id": "customer"})
        assert {span.attributes["moda.conversation_id"] for span in overridden} == {"session"}
        assert {span.attributes["moda.user_id"] for span in overridden} == {"customer"}

    def test_each_message_has_its_own_id_and_time(self, record, payload):
        """Moda drops one of two messages with the same text, unless their IDs differ."""
        spans = record(payload)

        assert texts(spans).count("Yes.") == 2
        ids = [span.attributes["moda.external_message_id"] for span in messages(spans)]
        assert len(set(ids)) == len(ids)
        children = [span for span in spans if span.parent]
        assert all(a.end_time // 1_000_000 < b.start_time // 1_000_000 for a, b in zip(children, children[1:]))
        parent = next(span for span in spans if not span.parent)
        assert parent.start_time <= children[0].start_time and parent.end_time >= children[-1].end_time

    def test_a_report_sent_twice_is_recorded_twice(self, record, payload):
        first, second = record(payload), record(payload)

        assert texts(first) == texts(second)
        ids = [{span.attributes["moda.external_message_id"] for span in messages(spans)} for spans in (first, second)]
        assert not ids[0] & ids[1]
        assert first[0].context.trace_id != second[0].context.trace_id

    def test_calls_that_share_a_conversation_do_not_mix(self, record, payload):
        """Moda sorts the messages of a conversation by their order, whatever call they are from."""
        later = copy.deepcopy(payload)
        report = later["message"]
        report["startedAt"], report["endedAt"] = "2025-01-15T10:32:00.000Z", "2025-01-15T10:32:32.000Z"
        for message in report["artifact"]["messages"]:
            message["time"] += 120_000
        options = {"conversation_id": "session"}
        orders = [[span.attributes["moda.message_order"] for span in messages(record(report, options))]
                  for report in (payload, later)]
        assert max(orders[0]) < min(orders[1])
        assert [order + 120 for order in orders[0]] == orders[1]

    def test_the_payload_is_not_changed(self, record, payload):
        record(payload)
        assert payload == FIXTURE["payload"]

    def test_message_object_without_its_wrapper(self, record, payload):
        assert texts(record(payload["message"])) == texts(record(payload))

    def test_content_opt_out(self, record, payload, monkeypatch):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
        spans = record(payload)

        sent = json.dumps([dict(span.attributes) for span in spans])
        said = [message["text"] for message in EXPECTED["messages"] if "text" in message]
        said += ["A-17", '{\\"ok\\"', "repaired bike", "asking about a bike repair", "Transfer initiated"]
        said += [transfer["vapi.transfer.destination"] for transfer in EXPECTED["transfers"]]
        assert [text for text in said if text in sent] == []
        assert [span.name for span in messages(spans)] == [
            message["span"] for message in EXPECTED["messages"] if message["role"] == "assistant"
        ]
        assert {span.attributes["moda.conversation_id"] for span in spans} == {EXPECTED["conversation_id"]}


class TestMalformedReports:
    def test_every_field_null_or_missing_in_turn(self, record, payload):
        baseline = [span.name for span in record(payload)]

        for path in paths(payload):
            spans = [span.name for span in record(replaced(payload, path, None))]
            if path in (("message",), ("message", "type")):
                assert spans == []
            elif path == ("message", "artifact"):
                # What is left names where the call went.
                assert spans == ["vapi.call", "vapi.transfer"], path
            elif path == ("message", "artifact", "messages"):
                # The OpenAI-formatted copy, which in the fixture is only the greeting.
                assert spans == ["vapi.call", "vapi.turn.0", "vapi.transfer", "vapi.transfer"], path
            elif path == ("message", "artifact", "transfers"):
                assert spans == baseline[:-1], path
            else:
                # One bad field costs at most its own message (or a message's tool calls).
                assert spans[0] == "vapi.call", path
                assert len(spans) >= len(baseline) - 2, path

            if isinstance(path[-1], str):
                missing = replaced(payload, path, None)
                parent = missing
                for key in path[:-1]:
                    parent = parent[key]
                del parent[path[-1]]
                assert [span.name for span in record(missing)] == spans, path

    def test_every_field_of_a_wrong_type_in_turn(self, record, payload):
        for path in paths(payload):
            for junk in JUNK:
                record(replaced(payload, path, junk))

    def test_every_field_of_the_older_shape_null_or_wrong_in_turn(self, record):
        for path in paths(SAMPLE_PAYLOAD):
            for junk in [None, *JUNK]:
                record(replaced(SAMPLE_PAYLOAD, path, junk))

    @pytest.mark.parametrize("field", ["customer", "performanceMetrics"])
    def test_null_customer_and_performance_metrics_in_the_older_shape(self, record, field):
        path = ("call", "customer") if field == "customer" else ("call", "artifact", field)
        assert texts(record(replaced(SAMPLE_PAYLOAD, path, None))) == texts(record(SAMPLE_PAYLOAD))

    def test_half_an_emoji_costs_one_character(self, record, payload):
        found = payload["message"]["artifact"]["messages"]
        found[2]["message"] = "Hello \ud83d there"
        found[3]["toolCalls"][0]["function"]["name"] = "look\ud83dup"
        spans = record(payload)
        assert "Hello ? there" in texts(spans)
        assert "vapi.tool.look?up" in [span.name for span in spans]
        assert encode_spans(spans).SerializeToString()

    def test_a_wrong_time_moves_no_other_message(self, record, payload):
        for wrong in (946_684_800_000, 1_745_577_000_000):
            spans = record(replaced(payload, ("message", "artifact", "messages", 6, "time"), wrong))
            times = [span.start_time // 1_000_000 for span in messages(spans)]
            stated = [message["time"] for message in EXPECTED["messages"]]
            assert [i for i, (a, b) in enumerate(zip(times, stated)) if a != b] == [5]
            call = next(span for span in spans if span.name == "vapi.call")
            assert (call.end_time - call.start_time) // 1_000_000_000 == 32

    def test_not_a_report_at_all(self, record):
        for junk in [None, *JUNK, {"message": None}, {"message": "junk"}, {"type": "end-of-call-report", "call": None}]:
            assert moda.is_end_of_call_report(junk) is False
            assert record(junk) == []

    def test_a_report_without_call_data_keeps_its_transcript(self, record, payload):
        """Vapi's schema requires the artifact, not the call."""
        payload["message"]["call"] = None
        assert moda.is_end_of_call_report(payload) is True

        spans = record(payload)
        assert texts(spans) == [message.get("text", message.get("tool_result", {}).get("content"))
                                for message in EXPECTED["messages"]]
        # Moda falls back to the trace, which all of them share.
        assert not any("moda.conversation_id" in span.attributes for span in spans)

    def test_reports_without_a_call_id_have_a_trace_each(self, record, payload):
        """Not the trace of the webhook: a job can process many reports in one."""
        payload["message"]["call"] = None
        with trace.get_tracer("app").start_as_current_span("job") as job:
            traces = [{span.context.trace_id for span in record(payload)} for _ in range(2)]
        assert [len(ids) for ids in traces] == [1, 1]
        assert len(traces[0] | traces[1] | {job.get_span_context().trace_id}) == 3

    def test_a_span_name_is_one_short_line(self, record, payload):
        name = "look\nup" + "x" * 5000
        payload["message"]["artifact"]["messages"][3]["toolCalls"][0]["function"]["name"] = name
        span = next(span for span in record(payload) if span.attributes.get("tool.name") == name)
        assert span.name.startswith("vapi.tool.look?up") and len(span.name) == 128

    def test_an_unexpected_error_does_not_reach_the_webhook(self, exporter, payload, monkeypatch, caplog):
        def fail(*_):
            raise RuntimeError("secret words of the caller")

        monkeypatch.setattr("moda.vapi.spans._latency_attributes", fail)
        moda.process_vapi_end_of_call_report(payload)

        assert "RuntimeError" in caplog.text and "secret" not in caplog.text
        call = next(span for span in exporter.get_finished_spans() if span.name == "vapi.call")
        assert (call.status.status_code, call.status.description) == (trace.StatusCode.ERROR, "RuntimeError")


class TestShapes:
    def test_documented_and_older_names_give_the_same_messages(self, record, payload):
        """The same call with `assistant`, `content` and `tool_calls`, everything inside `call`."""
        report = payload["message"]
        older = []
        for message in report["artifact"]["messages"]:
            message = dict(message)
            message["role"] = {"bot": "assistant", "tool_calls": "assistant", "tool_call_result": "tool"}.get(
                message["role"], message["role"]
            )
            for old, new in (("message", "content"), ("result", "content"), ("toolCallId", "tool_call_id"),
                             ("toolCalls", "tool_calls")):
                if old in message:
                    message[new] = message.pop(old)
            older.append(message)
        call = {**report["call"], "customer": report["customer"], "artifact": {"messages": older}}

        spans = messages(record({"type": "end-of-call-report", "call": call}))
        assert [span.attributes["moda.message_order"] for span in spans] == [
            message["order"] for message in EXPECTED["messages"]
        ]
        assert [text_of(span) for span in spans] == texts(record(payload))
        assert [span.attributes.get("tool.parameters") for span in spans] == [
            message.get("tool_call", {}).get("arguments") for message in EXPECTED["messages"]
        ]

    def test_artifact_beside_the_call_fills_in_what_the_call_lacks(self, payload):
        artifact = payload["message"]["artifact"]
        own = [{"role": "user", "content": "From the call"}]
        payload["message"]["call"].update(artifact={"messages": own, "transfers": None}, cost=1, endedReason="own")

        call = normalize_payload(payload)["call"]
        assert call["artifact"]["messages"] == own
        assert call["artifact"]["transfers"] == artifact["transfers"]
        assert (call["cost"], call["endedReason"], call["customer"]) == (1, "own", {"number": "+14155550123"})

    def test_messages_without_times_stay_in_order(self, record, payload):
        for message in payload["message"]["artifact"]["messages"]:
            for field in ("time", "endTime"):
                message.pop(field, None)
        spans = record(payload)

        children = [span for span in spans if span.parent and span.name != "vapi.transfer"]
        assert [text_of(span) for span in children] == texts(spans)

    def test_text_parts_and_object_values(self):
        artifact = {"messages": [
            {"role": "assistant", "content": [{"type": "text", "text": "One "}, {"type": "text", "text": "two"}]},
            {"role": "tool_calls", "toolCalls": [{"id": 12, "function": {"name": "f", "arguments": {"a": 1}}}]},
            {"role": "tool_call_result", "toolCallId": 12, "result": {"ok": True}},
        ]}
        assert extract_turns(artifact)[0]["assistantMessage"]["content"] == "One two"
        assert extract_tool_calls(artifact) == [
            {"name": "f", "index": 0, "id": "12", "parameters": '{"a": 1}', "result": '{"ok": true}'}
        ]

    def test_latencies_belong_to_replies(self):
        """Vapi has no latency for a greeting, unless an entry names its turn."""
        turns = [{"role": role, "message": "Hello"} for role in ("bot", "user", "bot")]
        documented = {"messages": turns, "performanceMetrics": {"turnLatencies": [{"turnLatency": 5}]}}
        assert get_turn_timing(documented, 0) is None
        assert get_turn_timing(documented, 1) == {"turnLatency": 5}

        named = {"messages": turns, "performanceMetrics": {"turnLatencies": [{"turnIndex": 0, "modelLatency": 5}]}}
        assert get_turn_timing(named, 0) == {"turnIndex": 0, "modelLatency": 5}
        assert get_turn_timing(named, 1) is None

    def test_openai_style_tool_calls(self, record):
        """An assistant message can hold calls next to, or in place of, its text. Results name only the call."""
        start = 1736937000000

        def report(first, latency):
            messages = [
                {"role": "user", "content": "Hi", "time": start},
                {"role": "assistant", "time": start + 1000, **first,
                 "tool_calls": [{"id": "1", "function": {"name": "lookup", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "1", "content": "found", "time": start + 5000},
                {"role": "assistant", "content": "Found it", "time": start + 6000},
            ]
            artifact = {"messages": messages, "performanceMetrics": {"turnLatencies": [latency]}}
            return {"type": "end-of-call-report", "call": {"id": "c", "artifact": artifact}}

        def latencies(spans):
            return {span.name: span.attributes.get("vapi.turn.model_latency_ms") for span in messages(spans)}

        tool = {"vapi.user.0": None, "vapi.tool.lookup": None, "vapi.tool_result.lookup": None}
        spans = record(report({"content": None}, {"modelLatency": 5, "turnLatency": 5}))
        assert latencies(spans) == {**tool, "vapi.turn.1": 5}
        spans = record(report({"content": None}, {"turnIndex": 0, "modelLatency": 5}))
        assert latencies(spans) == {**tool, "vapi.tool.lookup": 5, "vapi.turn.1": None}

        spans = record(report({"content": "Let me look", "endTime": start + 4000}, {"modelLatency": 5}))
        assert latencies(spans) == {**tool, "vapi.turn.0": 5, "vapi.turn.1": None}
        spoken = next(span for span in spans if span.name == "vapi.turn.0")
        assert (spoken.end_time - spoken.start_time) // 1_000_000 == 2999

    def test_voicemail_detection_is_not_a_voice_cost(self):
        costs = [{"type": "voice", "cost": 1}, {"type": "voicemail-detection", "cost": 2}]
        assert extract_costs(costs) == {"voice": 1, "voicemail-detection": 2}
