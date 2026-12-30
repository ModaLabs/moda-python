import json

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

import traceloop.sdk.tracing.tracing as tracing
from moda import state

ROW = {"store": "memories", "op": "upsert"}


@pytest.fixture
def turn(monkeypatch):
    """Starts spans in a provider with Moda's own processor, whose exporter keeps them in memory."""
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(tracing, "init_spans_exporter", lambda endpoint, headers: exporter)

    def start(limits=None, sampler=None, scope="customer.app", processor=None, attributes=None):
        options = {"span_limits": limits} if limits else {}
        provider = TracerProvider(sampler=sampler, **options)
        provider.add_span_processor(
            processor or tracing.get_default_span_processor(disable_batch=True, api_endpoint="http://localhost")
        )
        return provider.get_tracer(scope).start_as_current_span("turn", attributes=attributes)

    start.exporter = exporter
    return start


def events(exporter):
    return [
        json.loads(event.attributes[state.STATE_WRITE_ATTRIBUTE])
        for span in exporter.get_finished_spans()
        for event in span.events
        if event.name == state.STATE_WRITE_EVENT
    ]


@pytest.mark.parametrize("scope", ["customer.app", "traceloop.tracer"])
def test_a_write_in_a_span_moda_exports_is_an_event(turn, ingest, make_writer, scope):
    writer = make_writer()
    writer.record_state_write(**ROW, key="before", value=1)
    with turn(scope=scope):
        writer.record_state_write(**ROW, key="inside", value={"text": "é", "token": "t"}, user_id="u1")
    writer.record_state_write(**ROW, key="after", value=1)
    assert writer.flush(10)
    (event,) = events(turn.exporter)
    assert event["key"] == "inside" and event["value"] == {"text": "é"} and event["userId"] == "u1"
    assert "traceId" not in event
    assert [(write["key"], write["sequence"]) for write in ingest.writes] == [("before", 0), ("after", 2)]
    assert event["sequence"] == 1


def other_processor():
    return SimpleSpanProcessor(InMemorySpanExporter())


def custom_exporter():
    return tracing.get_default_span_processor(disable_batch=True, exporter=InMemorySpanExporter())


@pytest.mark.parametrize("processor", [other_processor, custom_exporter])
def test_a_span_that_does_not_reach_moda_is_only_linked(turn, ingest, make_writer, processor):
    writer = make_writer()
    with turn(processor=processor()) as span:
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10)
    assert not span.events
    assert ingest.writes[0]["traceId"] == trace.format_trace_id(span.get_span_context().trace_id)


@pytest.mark.parametrize("choice", [True, lambda span: span.name == "turn"])
def test_the_caller_can_opt_a_span_in(turn, ingest, make_writer, choice):
    writer = make_writer(span_events=choice)
    with turn(processor=other_processor()) as span:
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10)
    assert len(span.events) == 1 and not ingest.requests


def failing_choice(span):
    raise RuntimeError


@pytest.mark.parametrize("choice", [False, failing_choice])
def test_the_caller_can_opt_out(turn, ingest, make_writer, choice):
    writer = make_writer(span_events=choice)
    with turn() as span:
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10)
    assert not span.events and len(ingest.writes) == 1


def test_a_named_trace_goes_over_http(turn, ingest, make_writer):
    writer = make_writer()
    with turn() as span:
        writer.record_state_write(**ROW, key="a", value=1, trace_id="other")
        writer.record_state_write(**ROW, key="b", value=1, trace_id=span.get_span_context().trace_id)
    assert writer.flush(10)
    assert not span.events
    assert [write["traceId"] for write in ingest.writes] == [
        "other",
        trace.format_trace_id(span.get_span_context().trace_id),
    ]


@pytest.mark.parametrize("limit", [128, 3, 1, 0])
def test_writes_past_the_event_limit_go_over_http(turn, ingest, make_writer, limit):
    writers = [make_writer(), make_writer()]
    attributes = {"moda.user_id": "u1", "moda.conversation_id": "c1"}
    with turn(limits=SpanLimits(max_events=limit), attributes=attributes) as span:
        for i in range(300):
            writers[i % 2].record_state_write(**ROW, key=str(i), value=1)
        for _ in range(limit // 2):
            span.add_event("a later event")
    assert all(writer.flush() for writer in writers)
    kept = events(turn.exporter)
    assert len(kept) == limit // 2
    assert sorted(int(write["key"]) for write in kept + ingest.writes) == list(range(300))
    # Moda gives the events the span's owner, so the others must have it too.
    trace_id = trace.format_trace_id(span.get_span_context().trace_id)
    assert {(w["userId"], w["conversationId"], w["traceId"]) for w in ingest.writes} == {("u1", "c1", trace_id)}


@pytest.mark.parametrize("limits", [SpanLimits(max_attribute_length=50), SpanLimits(max_event_attributes=0)])
def test_a_write_the_span_would_cut_goes_over_http(turn, ingest, make_writer, limits):
    writer = make_writer()
    with turn(limits=limits):
        writer.record_state_write(**ROW, key="k", value="x" * 100)
    assert writer.flush(10)
    assert not events(turn.exporter) and ingest.writes[0]["value"] == "x" * 100


def test_a_span_carries_a_bounded_amount_of_state(turn, ingest, make_writer):
    writer = make_writer()
    with turn():
        for i in range(10):
            writer.record_state_write(**ROW, key=str(i), value="x" * 60_000)
    assert writer.flush(10)
    assert len(events(turn.exporter)) == 4 and len(ingest.writes) == 6


class RecordOnly(Sampler):
    def should_sample(self, *args, **kwargs):
        return SamplingResult(Decision.RECORD_ONLY)

    def get_description(self):
        return "record only"


def test_a_span_that_will_not_be_exported_goes_over_http(turn, ingest, make_writer):
    writer = make_writer()
    with turn(sampler=RecordOnly()) as span:
        assert span.is_recording()
        writer.record_state_write(**ROW, key="k", value=1)
    with turn() as ended:
        ended.end()
        writer.record_state_write(**ROW, key="k", value=2)
    remote = SpanContext(int("1234567890abcdef" * 2, 16), 1, True, TraceFlags(0))
    with trace.use_span(NonRecordingSpan(remote)):
        writer.record_state_write(**ROW, key="k", value=3)
    writer.record_state_write(**ROW, key="k", value=4)
    assert writer.flush(10)
    assert not events(turn.exporter)
    assert [write["value"] for write in ingest.writes] == [1, 2, 3, 4]
    assert ingest.writes[2]["traceId"] == "1234567890abcdef" * 2
    assert "traceId" not in ingest.writes[3]
