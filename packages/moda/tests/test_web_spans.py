"""Spans that only describe web requests stay out of Moda, whichever library makes them, and all else is sent.

The apps run in processes of their own, with FastAPI and Starlette themselves if the interpreter has versions that
make spans. MODA_TEST_PYTHON runs them with another one, such as one with the built wheel installed.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from traceloop.sdk.instruments import DEFAULT_INSTRUMENTS, Instruments
from traceloop.sdk.tracing import web_spans
from traceloop.sdk.tracing.capture import limit_capture

REPLY = {"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-test",
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}]}

APP = '''
import asyncio, json, sys
from importlib.metadata import PackageNotFoundError, version
import httpx, moda, openai
from moda import DEFAULT_INSTRUMENTS, Instruments
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
BASE, NEEDS = sys.argv[1], (0, 142) if "FRAMEWORK" == "fastapi" else (1, 11)
try: found = tuple(map(int, version("FRAMEWORK").split(".")[:2]))
except PackageNotFoundError: found = (0, 0)
if found < NEEDS:
    sys.exit(77)
own = InMemorySpanExporter()
trace.set_tracer_provider(TracerProvider())
trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(own))
moda.init("test-key", endpoint=BASE + "/v1/traces", disable_batch=True, INIT)
tracer = trace.get_tracer("shop.orders", "1.0")

def ask(text):
    client = openai.OpenAI(api_key="x", base_url=BASE)
    client.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": text}])

def fastapi():
    from fastapi import Depends, FastAPI
    app = FastAPI()
    def account(): return "a"
    @app.post("/hook/{uid}")
    def hook(uid: str, account: str = Depends(account)):
        IDS
        ask("One")
        with tracer.start_as_current_span("load order"):
            ask("Two")
        return {"ok": True}
    return app

def starlette():
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.opentelemetry import OpenTelemetryMiddleware
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    def hook(request):
        IDS
        ask("One")
        with tracer.start_as_current_span("load order"):
            ask("Two")
        return JSONResponse({})
    return Starlette(routes=[Route("/hook/{uid}", hook, methods=["POST"])],
                     middleware=[Middleware(OpenTelemetryMiddleware)])

async def request(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app") as client:
        response = await client.post("/hook/alice?token=S3CRET")
        assert response.status_code == 200, response.text
asyncio.run(request(FRAMEWORK()))
moda.flush()
print("OWN", json.dumps([[span.name, dict(span.attributes)] for span in own.get_finished_spans()]))
'''


@pytest.fixture
def run_app():
    exports = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            traces = self.path == "/v1/traces"
            if traces:
                exports.append(body)
            answer = b"" if traces else json.dumps(REPLY).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def run(framework, init="", ids="moda.conversation_id, moda.user_id = 'conv', 'alice'"):
        ours = ("MODA_", "TRACELOOP_", "OTEL_")
        clean = {key: value for key, value in os.environ.items() if not key.startswith(ours)}
        other = os.getenv("MODA_TEST_PYTHON")
        # Without `-I`, `-c` imports Moda from the working directory, and not the wheel installed there.
        python = [other, "-I"] if other else [sys.executable]
        app = APP.replace("FRAMEWORK", framework).replace("INIT", init).replace("IDS", ids)
        result = subprocess.run(
            [*python, "-c", app, f"http://127.0.0.1:{server.server_port}"],
            env={**clean, "TRACELOOP_METRICS_ENABLED": "false"}, capture_output=True, text=True, timeout=60)
        if result.returncode == 77:
            pytest.skip(f"this {framework} makes no spans")
        assert result.returncode == 0, result.stderr
        spans = [
            SimpleNamespace(
                name=span.name, trace_id=span.trace_id, parent=span.parent_span_id, id=span.span_id,
                attributes={item.key: item.value.string_value or item.value.int_value for item in span.attributes})
            for request in map(ExportTraceServiceRequest.FromString, exports)
            for resource in request.resource_spans for scope in resource.scope_spans for span in scope.spans]
        own = json.loads(result.stdout.split("OWN ", 1)[1])
        return SimpleNamespace(spans=spans, names=sorted(span.name for span in spans), sent=b"".join(exports), own=own)

    yield run
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("framework", ["fastapi", "starlette"])
def test_a_request_with_two_model_calls_sends_only_those(run_app, framework):
    app = run_app(framework)
    assert app.names == ["load order", "openai.chat", "openai.chat"]
    assert b"S3CRET" not in app.sent
    # One trace, so also one conversation in an app that sets no ID, and no parent that was never sent.
    assert len({span.trace_id for span in app.spans}) == 1
    ids = {span.name: span.id for span in app.spans}
    assert sorted(span.parent for span in app.spans) == [b"", b"", ids["load order"]]
    for span in (span for span in app.spans if span.name == "openai.chat"):
        assert (span.attributes["moda.conversation_id"], span.attributes["moda.user_id"]) == ("conv", "alice")
        assert span.attributes["gen_ai.usage.input_tokens"] == 3
    # The app's own exporter still gets all of it.
    server = next(attributes for name, attributes in app.own if name == "POST /hook/{uid}")
    assert server["url.query"] == "token=S3CRET"


@pytest.mark.parametrize("framework", ["fastapi", "starlette"])
def test_web_spans_can_be_turned_on(run_app, framework):
    app = run_app(framework, "instruments=DEFAULT_INSTRUMENTS | {Instruments.WEB}")
    assert app.names == sorted(name for name, _ in app.own)
    server = next(span for span in app.spans if span.name == "POST /hook/{uid}")
    assert server.attributes["url.path"] == "/hook/alice"
    assert "url.query" not in server.attributes and b"S3CRET" not in app.sent


def test_an_experiment_decided_in_an_endpoint_is_still_reported(run_app):
    # The decision goes on the current span, which is one of FastAPI's.
    app = run_app("fastapi", ids="moda.decide('size', default='small'); return {}")
    assert [(span.name, list(span.attributes)) for span in app.spans] == [("fastapi.endpoint", ["moda.exposures"])]


class Package:
    """An installed package, as `importlib.metadata` describes it."""

    def __init__(self, version="2.0", classifiers=("Topic :: Internet :: WWW/HTTP",), direct_url=None):
        self.version, self.direct_url = version, direct_url
        self.metadata = SimpleNamespace(get_all=lambda name: list(classifiers) or None)

    def read_text(self, name):
        return self.direct_url if name == "direct_url.json" else None


@pytest.fixture
def packages(monkeypatch):
    installed = {
        "webby": Package(),
        "acme-web": Package(),
        "agentic": Package(classifiers=("Topic :: Internet",)),
        "shop": Package(direct_url='{"url": "file:///app", "dir_info": {}}'),
    }

    def distribution(name):
        if name not in installed:
            raise web_spans.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(web_spans, "distribution", distribution)
    web_spans.is_web_library.cache_clear()
    yield
    web_spans.is_web_library.cache_clear()


def pipeline(instruments=DEFAULT_INSTRUMENTS):
    moda, own = InMemorySpanExporter(), InMemorySpanExporter()
    provider, processor = TracerProvider(), SimpleSpanProcessor(moda)
    limit_capture(processor, instruments)
    provider.add_span_processor(processor)
    provider.add_span_processor(SimpleSpanProcessor(own))
    return provider, moda, own


SERVER = {"http.request.method": "GET", "url.path": "/x"}


@pytest.mark.parametrize("scope,version,attributes,sent", [
    ("webby", "2.0", SERVER, False),
    ("webby", "2.0", {}, False),  # an internal step of the framework
    ("webby.server.otel", None, {}, False),
    ("acme.web", "2.0", {}, False),
    ("webby", None, SERVER, True),  # can be a name the app chose
    ("webby", "1.0", SERVER, True),
    ("webby", "2.0", {"gen_ai.request.model": "m"}, True),
    ("agentic", "2.0", SERVER, True),
    ("shop", "2.0", SERVER, True),  # the app itself, installed from its folder
    ("shop.orders", None, SERVER, True),
    ("__main__", None, SERVER, True),
    ("", None, SERVER, True),
    ("opentelemetry.instrumentation.httpx", "1", {"http.method": "GET"}, False),
    ("opentelemetry.instrumentation.redis", "1", {"db.system": "redis"}, True),
    ("opentelemetry.instrumentation.openai.v1", "1", {}, True),
    ("opentelemetry.instrumentation.agents", "1", {"url.full": "http://x", "gen_ai.system": "x"}, True),
])
def test_only_spans_of_web_libraries_are_left_out(packages, scope, version, attributes, sent):
    provider, moda, own = pipeline()
    provider.get_tracer(scope, version).start_span("span", attributes=attributes).end()
    assert len(moda.get_finished_spans()) == sent
    assert len(own.get_finished_spans()) == 1


def test_steps_of_an_instrumented_web_server_are_left_out_too():
    provider, moda, _ = pipeline()
    asgi, app = provider.get_tracer("opentelemetry.instrumentation.asgi"), provider.get_tracer("app")
    with asgi.start_as_current_span("GET /x", kind=SpanKind.SERVER, attributes=SERVER):
        with app.start_as_current_span("middleware"):
            asgi.start_span("GET /x http send").end()
    assert [(span.name, span.parent) for span in moda.get_finished_spans()] == [("middleware", None)]


@pytest.mark.parametrize("library", ["requests", "urllib3"])
def test_requests_and_urllib3_follow_their_own_instruments(library):
    for instruments, sent in ((DEFAULT_INSTRUMENTS, 0), ({Instruments[library.upper()]}, 1), ({Instruments.WEB}, 1)):
        provider, moda, _ = pipeline(instruments)
        tracer = provider.get_tracer("opentelemetry.instrumentation." + library)
        tracer.start_span("GET", kind=SpanKind.CLIENT, attributes={"http.method": "GET"}).end()
        assert len(moda.get_finished_spans()) == sent


def test_steps_of_a_web_server_are_cleaned_when_they_are_recorded():
    provider, moda, _ = pipeline({Instruments.WEB})
    asgi = provider.get_tracer("opentelemetry.instrumentation.asgi")
    with asgi.start_as_current_span("GET /x", kind=SpanKind.SERVER, attributes=SERVER):
        step = asgi.start_span("GET /x http send")
        step.record_exception(ValueError("https://user:S3CRET@host/x?token=S3CRET"))
        step.end()
    step, _ = moda.get_finished_spans()
    assert step.events[0].attributes["exception.message"] == "https://host/x"


def test_a_scope_is_not_taken_for_a_web_server_by_how_its_spans_end():
    provider, moda, _ = pipeline()
    agents = provider.get_tracer("opentelemetry.instrumentation.agents")
    for name in ("first", "second"):
        span = agents.start_span(name)
        span.set_attribute("http.response.status_code", 200)
        span.end()
    assert [span.name for span in moda.get_finished_spans()] == ["first", "second"]


def test_what_the_app_puts_on_a_web_span_is_sent_without_changing_the_span(packages):
    seen = []

    class Stamping(SpanProcessor):
        def on_start(self, span, parent_context=None):
            seen.append(("start", span.name))
            span.set_attribute("stamped", True)

        def on_end(self, span):
            events = [event.name for event in span.events]
            seen.append(("end", span.name, dict(span.attributes), events, span.parent, span.end_time))

    provider, own, stamping = TracerProvider(), InMemorySpanExporter(), Stamping()
    limit_capture(stamping, DEFAULT_INSTRUMENTS)
    provider.add_span_processor(stamping)
    provider.add_span_processor(SimpleSpanProcessor(own))
    web = provider.get_tracer("webby", "2.0")
    with web.start_as_current_span("GET /x", attributes={**SERVER, "url.query": "token=S3CRET"}):
        with web.start_as_current_span("endpoint") as endpoint:
            endpoint.set_attributes({"gen_ai.usage.input_tokens": 7, "client.address": "S3CRET"})
            endpoint.add_event("gen_ai.choice")
            endpoint.record_exception(ValueError("S3CRET"))
    endpoint, server = own.get_finished_spans()
    # Neither callback for the request, and both for the step the app wrote on.
    data = {"gen_ai.usage.input_tokens": 7, "stamped": True}
    assert seen == [("start", "endpoint"), ("end", "endpoint", data, ["gen_ai.choice"], None, endpoint.end_time)]
    assert dict(endpoint.attributes) == {"gen_ai.usage.input_tokens": 7, "client.address": "S3CRET"}
    assert len(endpoint.events) == 2 and endpoint.parent == server.context
    assert server.attributes["url.query"] == "token=S3CRET"


def test_urls_are_cleaned_on_every_span_and_nothing_else_is():
    provider, moda, own = pipeline()
    url = "https://user:S3CRET@host/x?token=S3CRET#S3CRET"
    urls = {"http.url": url, "http.target": "/x?token=S3CRET", "url.full": url, "url.original": url,
            "url.query": "token=S3CRET", "url.fragment": "S3CRET", "http.request.header.referer": (url,),
            "user_agent.original": f"Bot (+{url})"}
    other = {"gen_ai.prompt.0.content": "What is https://a:b@host/?q=1", "url": "a?b"}
    span = provider.get_tracer("app").start_span("fetch", attributes={**urls, **other})
    span.add_event("note", {"text": "a?b"})
    span.end()
    clean = "https://host/x"
    assert dict(moda.get_finished_spans()[0].attributes) == {
        "http.url": clean, "http.target": "/x", "url.full": clean, "url.original": clean,
        "http.request.header.referer": (clean,), "user_agent.original": f"Bot (+{clean})", **other}
    assert moda.get_finished_spans()[0].events[0].attributes["text"] == "a?b"
    assert dict(own.get_finished_spans()[0].attributes) == {**urls, **other}
