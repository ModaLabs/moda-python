"""Batches over Moda's request size limit, sent to a local server that enforces it."""

import gzip
import json
import logging
import random
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as GRPCExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as HTTPExporter
from opentelemetry.instrumentation.utils import suppress_instrumentation
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Link, Status, StatusCode

from traceloop.sdk.tracing import split_exporter
from traceloop.sdk.tracing.split_exporter import MAX_REQUEST_BYTES, SplittingSpanExporter
from traceloop.sdk.tracing.tracing import get_default_span_processor, init_spans_exporter

LOGGER = "traceloop.sdk.tracing.split_exporter"
SECRET = "do-not-log-me "


class Moda:
    """Answers like Moda's ingest: 413 for a body over the limit, otherwise the spans have arrived."""

    def __init__(self):
        self.limit = MAX_REQUEST_BYTES
        self.requests = []  # (status, bytes on the wire, encoding, names of the spans)
        self.bodies = []
        self.answers = []  # statuses for the next requests, None for the usual answer
        self.on_request = lambda: None
        moda = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                encoding = self.headers.get("Content-Encoding")
                plain = {"gzip": gzip.decompress, "deflate": zlib.decompress}.get(encoding, bytes)(body)
                names = [
                    span.name
                    for resource in ExportTraceServiceRequest.FromString(plain).resource_spans
                    for scope in resource.scope_spans
                    for span in scope.spans
                ]
                status = moda.answers.pop(0) if moda.answers else None
                status = status or (413 if len(body) > moda.limit else 200)
                moda.requests.append((status, len(body), encoding, names))
                moda.bodies.append(body)
                moda.on_request()
                answer = b"" if status == 200 else json.dumps({"message": "refused"}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def statuses(self):
        return [request[0] for request in self.requests]

    @property
    def arrived(self):
        return [name for request in self.requests if request[0] == 200 for name in request[3]]


@pytest.fixture
def server():
    moda = Moda()
    yield moda
    moda.server.shutdown()
    moda.server.server_close()


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    for name in ("COMPRESSION", "TRACES_COMPRESSION", "TIMEOUT", "TRACES_TIMEOUT"):
        monkeypatch.delenv(f"OTEL_EXPORTER_OTLP_{name}", raising=False)
    monkeypatch.setattr("random.uniform", lambda low, high: 0.05)  # the exporter's backoff
    # As span processors do. Otherwise the requests instrumentation records these exports in other tests' spans.
    with suppress_instrumentation():
        yield


def make_spans(*sizes, resource=None):
    memory = InMemorySpanExporter()
    provider = TracerProvider(resource=resource or Resource({"service.name": "app"}))
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer("test", "1.0")
    for index, size in enumerate(sizes):
        content = (SECRET * (size // len(SECRET) + 1))[:size]
        tracer.start_span(f"call-{index}", attributes={"gen_ai.completion.0.content": content}).end()
    return list(memory.get_finished_spans())


def encoded(spans):
    return encode_spans(spans).SerializeToString()


def spans_of_exactly(total):
    """Four spans whose request is `total` bytes."""
    spans = make_spans(1_000_000, 1_000_000, 1_000_000, 1_000_000)
    return make_spans(1_000_000, 1_000_000, 1_000_000, 1_000_000 + total - len(encoded(spans)))


def names(count):
    return [f"call-{index}" for index in range(count)]


@pytest.mark.parametrize("total", [None, MAX_REQUEST_BYTES - 1, MAX_REQUEST_BYTES])
def test_batch_within_the_limit_is_sent_unchanged(server, total):
    spans = spans_of_exactly(total) if total else make_spans(10, 20, 30)

    assert HTTPExporter(endpoint=f"{server.url}/v1/traces").export(spans) is SpanExportResult.SUCCESS
    assert init_spans_exporter(server.url, {}).export(spans) is SpanExportResult.SUCCESS

    assert server.statuses == [200, 200]
    assert server.bodies[0] == server.bodies[1]
    if total:
        assert len(server.bodies[1]) == total


def test_batch_one_byte_over_the_limit_is_split(server, caplog):
    spans = spans_of_exactly(MAX_REQUEST_BYTES + 1)

    assert HTTPExporter(endpoint=f"{server.url}/v1/traces").export(spans) is SpanExportResult.FAILURE
    assert server.arrived == []
    caplog.clear()

    assert init_spans_exporter(server.url, {}).export(spans) is SpanExportResult.SUCCESS
    assert server.statuses == [413, 200, 200]
    assert server.arrived == names(4)
    assert not caplog.records


def test_small_batch_is_not_encoded_twice(server, monkeypatch):
    monkeypatch.setattr(split_exporter, "encode_spans", lambda spans: pytest.fail("encoded to measure"))
    assert split_exporter._split(make_spans(*[2_000] * 512)) is None


def test_each_span_of_a_large_batch_arrives_once_and_unchanged(server):
    spans = make_spans(*[490_000] * 30)

    assert init_spans_exporter(server.url, {}).export(spans) is SpanExportResult.SUCCESS

    assert server.statuses == [200, 200, 200]
    assert server.arrived == names(30)
    received = [
        span.SerializeToString(deterministic=True)
        for body in server.bodies
        for resource in ExportTraceServiceRequest.FromString(body).resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ]
    sent = [span.SerializeToString(deterministic=True)
            for span in encode_spans(spans).resource_spans[0].scope_spans[0].spans]
    assert received == sent


def make_trace(tracer, name, *sizes):
    with tracer.start_as_current_span(f"{name}-root", attributes={"content": "x" * sizes[0]}):
        for index, size in enumerate(sizes[1:]):
            tracer.start_span(f"{name}-{index}", attributes={"content": "x" * size}).end()


def test_trace_that_fits_in_one_request_is_not_split(server):
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer("test")
    make_trace(tracer, "a", 1_000_000, 2_000_000)
    make_trace(tracer, "b", 10, 1_500_000, 1_500_000)
    make_trace(tracer, "large", 10, 3_000_000, 3_000_000)
    spans = list(memory.get_finished_spans())
    mixed = spans[::2] + spans[1::2]  # traces that ran at the same time

    assert init_spans_exporter(server.url, {}).export(mixed) is SpanExportResult.SUCCESS

    assert sorted(server.arrived) == sorted(span.name for span in spans)
    for trace, requests in (("a", 1), ("b", 1), ("large", 2)):
        assert sum(any(name.startswith(trace) for name in request[3]) for request in server.requests) == requests


def test_trace_is_measured_with_its_resource_once(server):
    memory = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource({"note": "x" * 1_000_000}))
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer("test")
    make_trace(tracer, "a", 1_700_000, 1_700_000)  # 4.4 MB together, 5.4 MB as the sum of single spans
    make_trace(tracer, "b", 1_700_000)

    assert init_spans_exporter(server.url, {}).export(memory.get_finished_spans()) is SpanExportResult.SUCCESS

    assert [request[3] for request in server.requests] == [["a-0", "a-root"], ["b-root"]]


def test_scope_shared_by_two_resources_is_counted_for_each():
    scope = InstrumentationScope("s", attributes={"note": "x" * 1_000_000})
    spans = [
        ReadableSpan(
            "call",
            context=make_spans(1)[0].get_span_context(),
            resource=Resource({"index": index}),
            instrumentation_scope=scope,
            start_time=1,
            end_time=2,
        )
        for index in range(6)
    ]
    assert split_exporter._at_most(spans) >= encode_spans(spans).ByteSize()


def test_oversized_span_does_not_take_down_the_others(server, caplog):
    spans = make_spans(100, 3_000_000, 6_000_000, 100, 3_000_000, 100)

    assert init_spans_exporter(server.url, {}).export(spans) is SpanExportResult.FAILURE

    assert server.arrived == ["call-0", "call-1", "call-3", "call-4", "call-5"]
    assert server.statuses == [200, 200, 413]  # the oversized one last
    warnings = [record.getMessage() for record in caplog.records if record.name == LOGGER]
    assert len(warnings) == 1
    assert "'call-2'" in warnings[0]
    assert f"{spans[2].get_span_context().span_id:016x}" in warnings[0]
    assert str(len(encoded([spans[2]]))) in warnings[0]
    assert SECRET.strip() not in caplog.text


def test_warning_shortens_a_long_span_name(server, caplog):
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    provider.get_tracer("test").start_span("n" * 6_000_000).end()

    init_spans_exporter(server.url, {}).export(memory.get_finished_spans())

    warning = next(record.getMessage() for record in caplog.records if record.name == LOGGER)
    assert len(warning) < 300


def test_oversized_span_still_reaches_a_server_with_a_higher_limit(server, caplog):
    server.limit = 20_000_000

    assert init_spans_exporter(server.url, {}).export(make_spans(6_000_000)) is SpanExportResult.SUCCESS

    assert server.arrived == ["call-0"]
    assert not caplog.records


def test_retryable_error_on_the_second_part_resends_only_that_part(server):
    server.answers = [None, 503, None]

    assert init_spans_exporter(server.url, {}).export(make_spans(*[2_000_000] * 6)) is SpanExportResult.SUCCESS

    assert server.statuses == [200, 503, 200, 200]
    assert server.requests[1][3] == server.requests[2][3] == ["call-2", "call-3"]
    assert server.arrived == names(6)


def test_refused_part_does_not_stop_the_others(server):
    server.answers = [None, 400]

    assert init_spans_exporter(server.url, {}).export(make_spans(*[2_000_000] * 6)) is SpanExportResult.FAILURE

    assert server.arrived == ["call-0", "call-1", "call-4", "call-5"]


def test_part_that_raises_does_not_stop_the_others(server, monkeypatch):
    export = HTTPExporter.export

    def fail_once(self, spans):
        if spans[0].name == "call-0":
            raise RuntimeError("no connection")
        return export(self, spans)

    monkeypatch.setattr(HTTPExporter, "export", fail_once)

    assert init_spans_exporter(server.url, {}).export(make_spans(*[2_000_000] * 4)) is SpanExportResult.FAILURE
    assert server.arrived == ["call-2", "call-3"]


def test_outage_does_not_cost_one_timeout_per_part(server, caplog, monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    monkeypatch.setattr("random.uniform", lambda low, high: 0.6)
    server.answers = [503] * 100

    started = time.monotonic()
    result = init_spans_exporter(server.url, {}).export(make_spans(*[4_900_000] * 8))

    assert result is SpanExportResult.FAILURE
    assert time.monotonic() - started < 4
    assert "gave up on" in caplog.text


def test_flush_sends_every_part(server):
    processor = get_default_span_processor(api_endpoint=server.url, headers={"Authorization": "Bearer test"})
    for span in make_spans(*[1_500_000] * 10):
        processor.on_end(span)

    assert processor.force_flush()

    assert sorted(server.arrived) == sorted(names(10))
    assert set(server.statuses) == {200}
    processor.shutdown()


def test_shutdown_sends_every_part(server):
    processor = get_default_span_processor(api_endpoint=server.url, headers={"Authorization": "Bearer test"})
    for span in make_spans(*[1_500_000] * 10):
        processor.on_end(span)

    processor.shutdown()

    assert sorted(server.arrived) == sorted(names(10))
    assert set(server.statuses) == {200}


def test_exporter_shut_down_between_parts_stops_without_raising(server, caplog):
    exporter = init_spans_exporter(server.url, {})
    server.on_request = exporter.shutdown

    assert exporter.export(make_spans(*[2_000_000] * 6)) is SpanExportResult.FAILURE

    assert len(server.requests) == 1
    warnings = [record.getMessage() for record in caplog.records if record.name == LOGGER]
    assert len(warnings) == 1
    assert "gave up on 4 spans" in warnings[0]


@pytest.mark.parametrize("compression", ["gzip", "deflate"])
def test_compressed_parts_hold_at_most_the_limit_before_compression(server, monkeypatch, compression):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", compression)

    assert init_spans_exporter(server.url, {}).export(make_spans(*[2_000_000] * 5)) is SpanExportResult.SUCCESS

    assert [(status, encoding) for status, _, encoding, _ in server.requests] == [(200, compression)] * 3
    assert server.arrived == names(5)


def test_simple_processor_reports_an_oversized_span(server, caplog):
    processor = get_default_span_processor(disable_batch=True, api_endpoint=server.url)
    processor.on_end(make_spans(6_000_000)[0])

    assert [record.name for record in caplog.records].count(LOGGER) == 1


def test_custom_and_grpc_exporters_are_not_wrapped(server):
    custom = HTTPExporter(endpoint=f"{server.url}/v1/traces")
    processor = get_default_span_processor(disable_batch=True, exporter=custom)
    assert processor.span_exporter is custom
    assert type(init_spans_exporter("grpc://127.0.0.1:4317", {})) is GRPCExporter
    assert type(init_spans_exporter(server.url, {})) is SplittingSpanExporter


def test_span_that_cannot_be_measured_is_left_to_the_exporter(server, monkeypatch):
    def fail(spans):
        raise ValueError

    monkeypatch.setattr(split_exporter, "_at_most", fail)
    assert init_spans_exporter(server.url, {}).export(make_spans(10, 10)) is SpanExportResult.SUCCESS
    assert server.arrived == names(2)


def test_quick_size_is_never_below_the_encoded_size():
    pick = random.Random(7)
    values = [
        lambda: "a" * pick.randrange(300),
        lambda: "é😀中" * pick.randrange(100),
        lambda: pick.randrange(-(2**62), 2**62),
        lambda: pick.random(),
        lambda: pick.random() < 0.5,
        lambda: ["x" * pick.randrange(200) for _ in range(pick.randrange(20))],
        lambda: [pick.random() for _ in range(pick.randrange(200))],
        lambda: [-1] * pick.randrange(50),
        lambda: b"\x00raw" * pick.randrange(50),
    ]

    def attributes():
        return {f"key.{index}" * pick.randrange(1, 9): pick.choice(values)() for index in range(pick.randrange(12))}

    for _ in range(150):
        memory = InMemorySpanExporter()
        provider = TracerProvider(resource=Resource(attributes(), schema_url="https://example.com/r"))
        provider.add_span_processor(SimpleSpanProcessor(memory))
        for scope in range(pick.randrange(1, 4)):
            tracer = provider.get_tracer(f"s{scope}", "1", schema_url="https://example.com/s", attributes=attributes())
            links = []
            for _ in range(pick.randrange(1, 5)):
                span = tracer.start_span("näme" * pick.randrange(9), attributes=attributes(), links=links)
                for _ in range(pick.randrange(3)):
                    span.add_event("event", attributes())
                span.set_status(Status(StatusCode.ERROR, "wrong 中" * pick.randrange(9)))
                span.end()
                links = [*links, Link(span.get_span_context(), attributes())]
        spans = memory.get_finished_spans()
        assert split_exporter._at_most(spans) >= encode_spans(spans).ByteSize()


def test_nested_attribute_values_are_counted():
    assert split_exporter._value_at_most({"a": [{"b": "x" * 100}, None]}) > 100
    assert split_exporter._value_at_most(object()) > MAX_REQUEST_BYTES


def test_default_logger_is_quiet_for_normal_exports(server, caplog):
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        init_spans_exporter(server.url, {}).export(make_spans(10))
    assert not [record for record in caplog.records if record.name == LOGGER]
