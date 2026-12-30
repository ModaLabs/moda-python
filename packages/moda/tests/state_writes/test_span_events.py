import asyncio
import contextvars
import copy
import functools
import gc
import json
import threading
from collections import deque

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import Event, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

import traceloop.sdk.tracing.tracing as tracing
import moda
from moda import state
from traceloop.sdk.tracing.state_events import Route

ROW = {"store": "memories", "op": "upsert"}


@pytest.fixture
def turn(monkeypatch, ingest):
    """Starts spans in a provider with Moda's own processor, whose exporter keeps them in memory."""
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(tracing, "init_spans_exporter", lambda endpoint, headers: exporter)

    def start(limits=None, sampler=None, scope="customer.app", processors=None, attributes=None):
        options = {"span_limits": limits} if limits else {}
        provider = TracerProvider(sampler=sampler, **options)
        for processor in processors or [moda_processor(ingest.url)]:
            provider.add_span_processor(processor)
        return provider.get_tracer(scope).start_as_current_span("turn", attributes=attributes)

    start.exporter = exporter
    return start


def moda_processor(url, key="test-key"):
    headers = {"Authorization": f"Bearer {key}"}
    return tracing.get_default_span_processor(disable_batch=True, api_endpoint=f"{url}/v1/traces", headers=headers)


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
    with turn(processors=[processor()]) as span:
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10)
    assert not span.events
    assert ingest.writes[0]["traceId"] == trace.format_trace_id(span.get_span_context().trace_id)


@pytest.mark.parametrize("choice", [True, lambda span: span.name == "turn"])
def test_the_caller_can_opt_a_span_in(turn, ingest, make_writer, choice):
    writer = make_writer(span_events=choice)
    with turn(processors=[other_processor()]) as span:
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


def test_only_moda_gets_the_event(turn, ingest, make_writer):
    backend = InMemorySpanExporter()
    writer = make_writer()
    with turn(
        processors=[SimpleSpanProcessor(backend), moda_processor(ingest.url), SimpleSpanProcessor(backend)]
    ) as span:
        writer.record_state_write(**ROW, key="k", value="PRIVATE")
        assert not span.events
    assert [event["value"] for event in events(turn.exporter)] == ["PRIVATE"]
    assert len(backend.get_finished_spans()) == 2 and not any(s.events for s in backend.get_finished_spans())
    assert writer.flush(10) and not ingest.requests


@pytest.mark.parametrize("url,key", [(None, "another workspace"), ("https://another.example", "test-key")])
def test_a_span_that_goes_elsewhere_in_moda_does_not_carry_the_write(turn, ingest, make_writer, url, key):
    writer = make_writer()
    with turn(processors=[moda_processor(url or ingest.url, key)]):
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10)
    assert not events(turn.exporter) and len(ingest.writes) == 1


@pytest.mark.parametrize(
    "limits", [SpanLimits(max_events=4), SpanLimits(max_events=0), SpanLimits(max_attribute_length=50)]
)
def test_the_spans_own_limits_do_not_touch_the_writes(turn, ingest, make_writer, limits):
    writer = make_writer()
    with turn(limits=limits) as span:
        for i in range(300):
            writer.record_state_write(**ROW, key=str(i), value="x" * 100)
        for _ in range(9):
            span.add_event("a later event")
    assert writer.flush(10) and not ingest.requests
    kept = events(turn.exporter)
    assert [write["key"] for write in kept] == [str(i) for i in range(300)]
    assert {write["value"] for write in kept} == {"x" * 100}
    (exported,) = turn.exporter.get_finished_spans()
    assert exported.dropped_events == span.dropped_events


@pytest.mark.parametrize("limit", [128, 3, 1, 0])
def test_another_exporters_span_carries_what_it_keeps(turn, ingest, make_writer, limit):
    writer = make_writer(span_events=True)
    attributes = {"moda.user_id": "u1", "moda.conversation_id": "c1"}
    with turn(processors=[other_processor()], limits=SpanLimits(max_events=limit), attributes=attributes) as span:
        for i in range(300):
            writer.record_state_write(**ROW, key=str(i), value=1)
        for _ in range(limit // 2):
            span.add_event("a later event")
    assert writer.flush(10)
    kept = [
        json.loads(e.attributes[state.STATE_WRITE_ATTRIBUTE]) for e in span.events if e.name == state.STATE_WRITE_EVENT
    ]
    assert len(kept) == limit // 2
    assert sorted(int(write["key"]) for write in kept + ingest.writes) == list(range(300))
    # Moda gives the events the span's owner, so the others must have it too.
    trace_id = trace.format_trace_id(span.get_span_context().trace_id)
    assert {(w["userId"], w["conversationId"], w["traceId"]) for w in ingest.writes} == {("u1", "c1", trace_id)}


@pytest.mark.parametrize("limits", [SpanLimits(max_attribute_length=50), SpanLimits(max_event_attributes=0)])
def test_a_write_another_exporters_span_would_cut_goes_over_http(turn, ingest, make_writer, limits):
    writer = make_writer(span_events=True)
    with turn(processors=[other_processor()], limits=limits) as span:
        writer.record_state_write(**ROW, key="k", value="x" * 100)
    assert writer.flush(10)
    assert not span.events and ingest.writes[0]["value"] == "x" * 100


@pytest.mark.parametrize("choice", [None, True])
def test_a_span_moda_skips_goes_over_http(turn, ingest, make_writer, monkeypatch, choice):
    monkeypatch.setattr(tracing.NativeDuplicates, "skips", lambda self, context: True)
    writer = make_writer(span_events=choice)
    with turn():
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10) and len(ingest.writes) == 1


@pytest.mark.parametrize(
    "write",
    [
        {"op": "upsert"},
        {"op": "update"},
        {"op": "update", "value": "text"},
        {"value": 1, "fields": "text"},
        {"value": functools.reduce(lambda inner, _: {"child": inner}, range(33), 1)},
        {"value": 1, "store": "a b"},
        {"value": 1, "key": "*"},
        {"value": 1, "write_id": "has space"},
        {"value": 1, "at": 0},
        {"value": 1, "user_id": "u" * 600},
        {"value": [1.2e-6] * 7500},
    ],
)
def test_a_write_moda_may_refuse_goes_over_http_to_hear_of_it(turn, ingest, make_writer, write):
    writer = make_writer()
    with turn():
        writer.record_state_write({**ROW, "key": "k", **write})
    assert writer.flush(10)
    assert not events(turn.exporter) and len(ingest.writes) == 1


def test_no_write_is_lost_or_doubled_as_a_span_ends(turn, ingest, make_writer):
    writer = make_writer(flush_delay=0.05)
    for round_ in range(100):
        with turn() as span:
            context = contextvars.copy_context()

            def report(context=context, round_=round_):
                for i in range(20):
                    context.run(writer.record_state_write, **ROW, key=f"{round_}/{i}", value=1)

            thread = threading.Thread(target=report)
            thread.start()
            span.end()
            thread.join()
    assert writer.flush(10)
    keys = [write["key"] for write in events(turn.exporter) + ingest.writes]
    assert sorted(keys) == sorted(f"{r}/{i}" for r in range(100) for i in range(20))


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


def test_writes_of_a_span_that_never_ends_are_freed(ingest, make_writer):
    processor = moda_processor(ingest.url)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    writer = make_writer()
    span = provider.get_tracer("t").start_span("abandoned")
    with trace.use_span(span):
        writer.record_state_write(**ROW, key="k", value=1)
    waiting = processor._moda_state_events._waiting
    assert len(waiting) == 1
    del span
    gc.collect()
    assert not waiting


def test_moda_flush_sends_writes_on_finished_spans(turn, ingest, make_writer, monkeypatch):
    """`flush_state_writes_async` waits for the HTTP queue only, so asyncio code needs `to_thread(moda.flush)`."""
    processor = tracing.get_default_span_processor(
        api_endpoint=ingest.url, headers={"Authorization": "Bearer test-key"}
    )

    class Instance:
        flush = staticmethod(processor.force_flush)

    monkeypatch.setitem(moda.flush.__globals__, "_moda_instance", Instance)
    writer = make_writer()

    async def main():
        with turn(processors=[processor]):
            writer.record_state_write(**ROW, key="k", value=1)
        assert await state.flush_state_writes_async()
        assert not events(turn.exporter)
        await asyncio.to_thread(moda.flush)

    asyncio.run(main())
    assert [write["key"] for write in events(turn.exporter)] == ["k"]


@pytest.mark.parametrize(
    "spans,writes,text,ordinary",
    [(24, 4, "x" * 60_000, 0), (20, 1, "x" * 20_000, 240_000), (30, 4, "😀" * 15_000, 0)],
    ids=["much state", "much else", "not ASCII"],
)
def test_a_large_batch_is_sent_in_several_requests(ingest, make_writer, spans, writes, text, ordinary):
    """With the real exporter: ingest refuses a request over 5 MB, and its traces with it."""
    processor = tracing.get_default_span_processor(
        api_endpoint=ingest.url, headers={"Authorization": "Bearer test-key"}
    )
    ingest.respond = lambda n: (200, "")
    provider = TracerProvider()
    provider.add_span_processor(processor)
    writer = make_writer()
    for turn in range(spans):
        with provider.get_tracer("t").start_as_current_span("turn", attributes={"ordinary": "o" * ordinary}):
            for i in range(writes):
                writer.record_state_write(**ROW, key=f"{turn}/{i}", value=text)
    processor.force_flush()
    assert {path for path, _, _ in ingest.requests} == {"/v1/traces"}
    sizes = [len(body) for _, _, body in ingest.requests]
    assert max(sizes) <= 4_000_000 and 1 < len(sizes) <= 4
    bodies = b"".join(body for _, _, body in ingest.requests)
    assert all(bodies.count(f'"key":"{turn}/{i}"'.encode()) == 1 for turn in range(spans) for i in range(writes))
    processor.shutdown()


def test_a_span_that_is_too_large_leaves_its_writes_to_http(ingest, make_writer):
    """With the real exporter: the span is within ingest's limit, and with its writes would not be."""

    def mask(span):
        for event in span.events:
            if event.name == state.STATE_WRITE_EVENT:
                text = event.attributes[state.STATE_WRITE_ATTRIBUTE].replace("PRIVATE", "masked")
                event._attributes = {state.STATE_WRITE_ATTRIBUTE: text}

    processor = tracing.get_default_span_processor(
        api_endpoint=ingest.url, headers={"Authorization": "Bearer test-key"}, before_end=mask
    )
    traces = []

    def respond(n):
        path, _, body = ingest.requests[n - 1]
        if path == "/v1/traces":
            traces.append(body)
            return 200, ""
        return 202

    ingest.respond = respond
    provider = TracerProvider()
    provider.add_span_processor(processor)
    writer = make_writer()
    writer.record_state_write(**ROW, key="before", value=1)
    attributes = {"ordinary": "o" * 4_900_000, "moda.user_id": "u1", "moda.conversation_id": "c1"}
    with provider.get_tracer("t").start_as_current_span("turn", attributes=attributes) as span:
        span.add_event("the app's own")
        for i in range(3):
            writer.record_state_write(**ROW, key=str(i), value="PRIVATE" + "x" * 60_000)
    processor.force_flush()
    assert writer.flush(10)
    (body,) = traces
    assert 4_900_000 < len(body) < 5_000_000
    assert b"the app's own" in body and state.STATE_WRITE_EVENT.encode() not in body
    sent = [w for path, _, b in ingest.requests if path != "/v1/traces" for w in json.loads(b)["writes"]][1:]
    assert [(w["key"], w["sequence"], w["userId"], w["conversationId"]) for w in sent] == [
        (str(i), i + 1, "u1", "c1") for i in range(3)
    ]
    assert {w["traceId"] for w in sent} == {trace.format_trace_id(span.get_span_context().trace_id)}
    assert all(w["value"].startswith("masked") for w in sent)
    processor.shutdown()


def made_anew(event):
    return Event(event.name, dict(event.attributes), event.timestamp)


@pytest.mark.parametrize("copied", [copy.copy, made_anew])
@pytest.mark.parametrize("own_first", [True, False])
def test_each_writer_sends_its_own_writes_of_a_span_that_is_too_large(ingest, monkeypatch, own_first, copied):
    state._use_init_settings("test-key", ingest.url, True)
    follows, own = state.StateWriter(), state.StateWriter(api_key="test-key")

    def copies(span):
        span._events = [copied(event) for event in span.events]

    processor = tracing.get_default_span_processor(
        api_endpoint=ingest.url, headers={"Authorization": "Bearer test-key"}, before_end=copies
    )
    ingest.respond = lambda n: (200, "") if ingest.requests[n - 1][0] == "/v1/traces" else 202
    provider = TracerProvider()
    provider.add_span_processor(processor)
    with provider.get_tracer("t").start_as_current_span("turn", attributes={"ordinary": "o" * 4_900_000}):
        for writer in (own, follows) if own_first else (follows, own):
            writer.record_state_write(**ROW, key="own" if writer is own else "follows", value="x" * 60_000)
    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    processor.force_flush()
    assert own.flush(10) and follows.flush(10)
    sent = [json.loads(body)["writes"] for path, _, body in ingest.requests if path != "/v1/traces"]
    assert [write["key"] for writes in sent for write in writes] == ["own"]
    processor.shutdown()


@pytest.mark.parametrize("choice,owner", [(None, "u1"), (failing_choice, "u1"), (False, None)])
def test_a_write_has_the_owner_of_its_span_wherever_the_span_goes(turn, ingest, make_writer, choice, owner):
    writer = make_writer(span_events=choice)
    with turn(processors=[custom_exporter()], attributes={"moda.user_id": "u1"}) as span:
        writer.record_state_write(**ROW, key="inside", value=1)
        writer.record_state_write(**ROW, key="named", value=1, user_id="u2")
        trace_id = trace.format_trace_id(span.get_span_context().trace_id)
        writer.record_state_write(**ROW, key="same trace", value=1, trace_id=trace_id)
        writer.record_state_write(**ROW, key="another trace", value=1, trace_id="other")
        span.end()
        writer.record_state_write(**ROW, key="ended", value=1)
    assert writer.flush(10)
    assert [write.get("userId") for write in ingest.writes] == [owner, "u2", owner, None, owner]


@pytest.mark.parametrize("user,sent", [("😀" * 256, True), ("😀" * 257, False), ("", False)])
def test_an_owner_that_ingest_ignores_on_a_span_is_not_sent(turn, ingest, make_writer, user, sent):
    writer = make_writer()
    with turn(processors=[custom_exporter()], attributes={"moda.user_id": user}):
        writer.record_state_write(**ROW, key="k", value=1)
    assert writer.flush(10)
    assert ingest.writes[0].get("userId") == (user if sent else None)


def test_a_write_taken_back_while_its_span_ends_does_not_raise(ingest):
    """`add`, on another thread, can empty the queue between any two steps of `attach`."""

    class Emptied(deque):
        def __bool__(self):
            return True

    events_ = moda_processor(ingest.url)._moda_state_events
    span = TracerProvider().get_tracer("t").start_span("turn")
    context = span.get_span_context()
    events_._waiting[context.trace_id, context.span_id] = Emptied()
    assert events_.attach(span) is span


def test_span_postprocess_callback_can_filter_the_writes(turn, ingest, make_writer):
    seen = []

    def scrub(span):
        seen.extend(event.name for event in span.events)
        span._events = []

    processor = tracing.get_default_span_processor(
        disable_batch=True, api_endpoint=ingest.url, headers={"Authorization": "Bearer test-key"}, before_end=scrub
    )
    writer = make_writer()
    with turn(processors=[processor]):
        writer.record_state_write(**ROW, key="k", value="PRIVATE")
    assert seen == [state.STATE_WRITE_EVENT]
    assert len(turn.exporter.get_finished_spans()) == 1 and not events(turn.exporter)


@pytest.mark.parametrize("keep", [lambda event: event, copy.copy], ids=["the same events", "copies"])
def test_later_processors_see_what_the_callback_changed(turn, ingest, make_writer, keep):
    def scrub(span):
        span._events = [keep(event) for event in span.events if event.name != "private"]
        span._attributes = {"scrubbed": True}

    processor = tracing.get_default_span_processor(
        disable_batch=True, api_endpoint=ingest.url, headers={"Authorization": "Bearer test-key"}, before_end=scrub
    )
    later = InMemorySpanExporter()
    writer = make_writer()
    with turn(processors=[processor, SimpleSpanProcessor(later)]) as span:
        span.add_event("private")
        span.add_event("public")
        writer.record_state_write(**ROW, key="k", value=1)
    (seen,), (exported,) = later.get_finished_spans(), turn.exporter.get_finished_spans()
    assert [event.name for event in seen.events] == ["public"]
    assert [event.name for event in exported.events] == ["public", state.STATE_WRITE_EVENT]
    assert seen.attributes == exported.attributes == {"scrubbed": True}


def test_a_write_that_comes_as_the_span_ends_does_not_remove_earlier_ones(turn, ingest, make_writer):
    writer = make_writer()

    class LateWrite(SpanProcessor):
        """Runs before Moda's processor, when the span has ended but Moda has not taken its writes."""

        def on_end(self, ended):
            events_ = processor._moda_state_events
            # What a thread does that saw the span still recording a moment ago.
            assert events_.add(live, state.STATE_WRITE_EVENT, state.STATE_WRITE_ATTRIBUTE, "{}", route) is False

    route = Route("w", lambda: True, lambda event, span: None)
    processor = moda_processor(ingest.url)
    with turn(processors=[LateWrite(), processor]) as live:
        writer.record_state_write(**ROW, key="earlier", value=1)
    assert [write["key"] for write in events(turn.exporter)] == ["earlier"]


def test_turning_moda_off_stops_writes_waiting_on_a_span(turn, ingest, monkeypatch):
    state._use_init_settings("test-key", ingest.url, True)
    follows, own = state.StateWriter(), state.StateWriter(api_key="test-key")
    with turn():
        follows.record_state_write(**ROW, key="follows", value=1)
        own.record_state_write(**ROW, key="own", value=1)
        monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    assert [write["key"] for write in events(turn.exporter)] == ["own"]
    assert len(turn.exporter.get_finished_spans()) == 1
