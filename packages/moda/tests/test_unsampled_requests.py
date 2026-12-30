"""Model calls are recorded when a request arrives marked as not sampled, and the app's own tracing stays as it was.

The apps run in processes of their own, because Moda is set up once in a process. MODA_TEST_PYTHON runs them with
another interpreter, such as one with FastAPI 0.142.0 or later, or with the built wheel.
"""

import json
import os
import subprocess
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.instrumentation.anthropic.recorded_call import recorded_call
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, DEFAULT_ON, Decision, ParentBased, TraceIdRatioBased
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, set_span_in_context

from traceloop.sdk.tracing.native_spans import NATIVE_SCOPE, NATIVE_SPAN_NAME
from traceloop.sdk.tracing import sampling
from traceloop.sdk.tracing.sampling import ModaTracerProvider, RecordUnsampled, reporting_left_out_calls
from traceloop.sdk.tracing.tracing import get_default_span_processor

CHUNKS = [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None},
          {"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]
REPLY = {"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-test",
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}]}

# 45 requests at once, each of another user: every kind of call with every kind of `traceparent`.
APP = '''
import asyncio, json, sys
from importlib.metadata import PackageNotFoundError, version
import httpx, moda, openai
from opentelemetry import propagate, trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
BASE, FRAMEWORK, OWNER, KINDS = sys.argv[1], sys.argv[2], sys.argv[3], ("sync", "async", "stream")
if FRAMEWORK == "fastapi":
    try: found = tuple(map(int, version("fastapi").split(".")[:2]))
    except PackageNotFoundError: found = (0, 0)
    if found < (0, 142): sys.exit(77)
own = InMemorySpanExporter()
if OWNER == "app":
    trace.set_tracer_provider(TracerProvider())
if OWNER == "readme":
    exec(open(sys.argv[4]).read())
moda.init("test-key", endpoint=BASE + "/v1/traces")
trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(own))
sync, client = openai.OpenAI(api_key="x", base_url=BASE), openai.AsyncOpenAI(api_key="x", base_url=BASE)

async def answer(kind, name):
    moda.conversation_id, moda.user_id = "conv-" + name, name
    asked = {"model": "gpt-test", "messages": [{"role": "user", "content": name}]}
    if kind == "sync": await asyncio.to_thread(sync.chat.completions.create, **asked)
    elif kind == "async": await client.chat.completions.create(**asked)
    else: [chunk async for chunk in await client.chat.completions.create(stream=True, **asked)]
    carrier = {}
    propagate.inject(carrier)
    return {"sent on": carrier.get("traceparent")}

if FRAMEWORK == "fastapi":
    from fastapi import FastAPI
    app = FastAPI()
    app.post("/{kind}/{name}")(answer)
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app")
    async def request(kind, name, headers):
        return (await http.post(f"/{kind}/{name}", headers=headers)).json()
else:
    async def request(kind, name, headers):
        with trace.get_tracer("server").start_as_current_span("request", context=propagate.extract(headers)):
            return await answer(kind, name)

async def main():
    names = [(kind, flag, n) for kind in KINDS for flag in ("none", "00", "01") for n in range(5)]
    answers = await asyncio.gather(*(asyncio.create_task(request(kind, f"{kind}-{flag}-{n}", {} if flag == "none" else {
        "traceparent": f"00-{i + 1:032x}-{i + 1:016x}-{flag}"})) for i, (kind, flag, n) in enumerate(names)))
    return {f"{kind}-{flag}-{n}": answer["sent on"] for (kind, flag, n), answer in zip(names, answers)}
sent_on = asyncio.run(main())
moda.flush()
traces = [f"{span.context.trace_id:032x}" for span in own.get_finished_spans()]
print("OWN", json.dumps({"sent on": sent_on, "traces": traces}))
'''


@pytest.fixture
def run_app(tmp_path):
    exports = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            kind, answer = "application/json", b""
            if self.path == "/v1/traces":
                exports.append(body)
            elif json.loads(body).get("stream"):
                kind = "text/event-stream"
                reply = {**REPLY, "object": "chat.completion.chunk"}
                chunks = [json.dumps({**reply, "choices": [chunk]}) for chunk in CHUNKS]
                answer = "".join(f"data: {chunk}\n\n" for chunk in [*chunks, "[DONE]"]).encode()
            else:
                answer = json.dumps(REPLY).encode()
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    class Server(ThreadingHTTPServer):
        request_queue_size = 128

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def run(framework, owner, **env):
        # The example of the README, up to its call of `moda.init`.
        readme = (Path(__file__).parents[1] / "README.md").read_text()
        example = next(block for block in readme.split("```python\n") if "class RecordForModa" in block)
        (tmp_path / "example.py").write_text(example.split("moda.init(")[0])
        ours = ("MODA_", "TRACELOOP_", "OTEL_")
        clean = {key: value for key, value in os.environ.items() if not key.startswith(ours)}
        other = os.getenv("MODA_TEST_PYTHON")
        # Without `-I`, `-c` imports Moda from the working directory, and not the wheel installed there.
        python = [other, "-I"] if other else [sys.executable]
        result = subprocess.run(
            [*python, "-c", APP, f"http://127.0.0.1:{server.server_port}", framework, owner,
             str(tmp_path / "example.py")],
            env={**clean, "TRACELOOP_METRICS_ENABLED": "false", **env}, capture_output=True, text=True, timeout=60)
        if result.returncode == 77:
            pytest.skip("this FastAPI makes no spans")
        assert result.returncode == 0, result.stderr
        calls = [
            {item.key: item.value.string_value for item in span.attributes} | {"trace": span.trace_id.hex()}
            for request in map(ExportTraceServiceRequest.FromString, exports)
            for resource in request.resource_spans for scope in resource.scope_spans for span in scope.spans
            if span.name == "openai.chat"]
        for call in calls:
            assert call["moda.conversation_id"] == "conv-" + call["moda.user_id"]
            assert call["gen_ai.prompt.0.content"] == call["moda.user_id"]
        app = json.loads(result.stdout.split("OWN ", 1)[1])
        flags = {flag: {(value or "")[-2:] for name, value in app["sent on"].items() if f"-{flag}-" in name}
                 for flag in ("none", "00", "01")}
        return SimpleNamespace(
            sent=Counter(call["moda.user_id"].rsplit("-", 1)[0] for call in calls), flags=flags,
            own={trace for trace in app["traces"]}, stderr=result.stderr,
            unsampled={value.split("-")[1] for name, value in app["sent on"].items() if "-00-" in name and value})

    yield run
    server.shutdown()
    server.server_close()


ALL = {f"{kind}-{flag}": 5 for kind in ("sync", "async", "stream") for flag in ("none", "00", "01")}
SAMPLED = {name: count for name, count in ALL.items() if not name.endswith("-00")}
WARNING = "Some LLM calls are not being sent to Moda"


@pytest.mark.parametrize("framework", ["none", "fastapi"])
@pytest.mark.parametrize("owner,sent,warnings", [("moda", ALL, 0), ("app", SAMPLED, 1), ("readme", ALL, 0)])
def test_calls_in_requests_that_are_not_sampled(run_app, framework, owner, sent, warnings):
    app = run_app(framework, owner)
    assert app.sent == sent
    assert app.stderr.count(WARNING) == warnings
    # The app's exporter gets nothing of those requests, and the next service gets the flag as it came.
    assert len(app.unsampled) == 15 and not app.own & app.unsampled
    assert len(app.own) == 30
    assert app.flags["00"] == {"00"} and app.flags["01"] == {"01"}


@pytest.mark.parametrize("sampler,argument,sent", [
    ("always_off", "", 0), ("parentbased_traceidratio", "0", 15), ("parentbased_traceidratio", "1", 45)])
def test_the_rate_an_app_sets_in_its_environment_still_counts(run_app, sampler, argument, sent):
    # At a rate of 0, only the 15 requests that arrive sampled are left.
    app = run_app("none", "moda", OTEL_TRACES_SAMPLER=sampler, OTEL_TRACES_SAMPLER_ARG=argument)
    assert app.sent.total() == sent


def parent(flags, is_remote=True):
    return set_span_in_context(NonRecordingSpan(SpanContext(1 << 63, 1, is_remote, TraceFlags(flags))))


@pytest.mark.parametrize("sampler,context,decision", [
    (DEFAULT_ON, None, Decision.RECORD_AND_SAMPLE),
    (DEFAULT_ON, parent(1), Decision.RECORD_AND_SAMPLE),
    (DEFAULT_ON, parent(0), Decision.RECORD_ONLY),
    (DEFAULT_ON, parent(0, is_remote=False), Decision.RECORD_ONLY),
    (ParentBased(TraceIdRatioBased(0.9)), parent(0), Decision.RECORD_ONLY),
    (ParentBased(TraceIdRatioBased(0.1)), parent(0), Decision.DROP),
    (ALWAYS_OFF, parent(0), Decision.DROP),
    (ALWAYS_OFF, parent(1), Decision.DROP),
])
def test_the_sampler_only_overrules_the_parent(sampler, context, decision):
    result = RecordUnsampled(sampler).should_sample(context, 1 << 63, "span", attributes={"a": 1})
    assert result.decision is decision
    assert dict(result.attributes) == ({} if decision is Decision.DROP else {"a": 1})


def test_a_call_that_is_not_sampled_is_sent_once_and_its_span_is_not_changed():
    moda, seen = InMemorySpanExporter(), []
    provider = TracerProvider(sampler=RecordUnsampled(DEFAULT_ON))
    provider.add_span_processor(get_default_span_processor(True, exporter=moda, before_end=seen.append))
    call = provider.get_tracer("moda").start_span("anthropic.chat", context=parent(0))
    with recorded_call(call):
        # What Anthropic's SDK records of the same call.
        provider.get_tracer(NATIVE_SCOPE).start_span(NATIVE_SPAN_NAME).end()
    call.end()
    assert [span.name for span in moda.get_finished_spans()] == ["anthropic.chat"]
    assert moda.get_finished_spans()[0].context.trace_flags.sampled
    assert [span.context.trace_flags for span in seen] == [0] and call.get_span_context().trace_flags == 0


class Redacting(SpanProcessor):
    """Changes what is exported. It takes OpenTelemetry's arguments by name."""

    def on_start(self, span, **kwargs):
        span.set_attribute("tenant", "acme")

    def on_end(self, span):
        span._attributes = {**span.attributes, "answer": "[redacted]"}


class Unaware(SpanProcessor):
    """Exports without checking the sampled flag, as Sentry's does."""

    def __init__(self):
        self.seen = []

    def on_start(self, span, *, parent_context):
        self.seen.append("start " + span.name)

    def on_end(self, span):
        self.seen.append("end " + span.name)


Unaware.__module__ = "sentry_sdk.integrations.opentelemetry.span_processor"


def test_processors_of_the_app_on_the_provider_that_moda_makes():
    provider, sentry, redacting, moda = ModaTracerProvider(Resource({})), Unaware(), Redacting(), InMemorySpanExporter()
    for processor in (sentry, redacting, get_default_span_processor(True, exporter=moda)):
        provider.add_span_processor(processor)
    for flags in (0, 1):
        span = provider.get_tracer("app").start_span(f"span {flags}", context=parent(flags))
        span.set_attribute("answer", "ok")
        span.end()
    # What Moda sends is redacted either way, and Sentry gets what it got before.
    assert [(span.name, dict(span.attributes)) for span in moda.get_finished_spans()] == [
        (name, {"tenant": "acme", "answer": "[redacted]"}) for name in ("span 0", "span 1")]
    assert sentry.seen == ["start span 1", "end span 1"]
    # Libraries look for their own processor in this list.
    assert redacting in provider._active_span_processor._span_processors


@pytest.mark.parametrize("wrapped", [False, True])
def test_the_app_gets_its_sampler_back(monkeypatch, caplog, wrapped):
    monkeypatch.setattr(sampling, "_warned", False)
    provider = TracerProvider(sampler=DEFAULT_ON)
    with reporting_left_out_calls(SimpleNamespace(provider=provider) if wrapped else provider):
        tracer = provider.get_tracer("instrumentation")
    assert provider.sampler is DEFAULT_ON
    for flags in (1, 0, 0):
        assert tracer.start_span("call", context=parent(flags)).is_recording() == bool(flags)
    assert [record.message[:len(WARNING)] for record in caplog.records] == [WARNING]


def test_a_provider_that_keeps_its_sampler_does_not_stop_moda():
    class Fixed(TracerProvider):
        sampler = property(lambda self: DEFAULT_ON, lambda self, value: self.refuse(value))

        def refuse(self, value):
            if isinstance(value, sampling._Reporting):
                raise AttributeError("sampler")

    with reporting_left_out_calls(Fixed()) as entered:
        assert entered is None
