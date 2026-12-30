"""What `moda.init` records by default, what it records when asked, and what never leaves the process.

Each run is a process of its own, because instrumentation is global. It exports over HTTP to a local fake of Moda.
MODA_TEST_PYTHON runs them with another interpreter, such as one with the built wheel installed.
"""

import gc
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, set_span_in_context

from traceloop.sdk.instruments import DEFAULT_INSTRUMENTS, Instruments
from traceloop.sdk.tracing.capture import _without_source_lines, limit_capture

USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
CHAT = {"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-test", "usage": USAGE, "choices": [
    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}]}
MESSAGE = {"id": "m", "type": "message", "role": "assistant", "model": "claude-test", "stop_reason": "end_turn",
           "stop_sequence": None, "content": [{"type": "text", "text": "Hello"}],
           "usage": {"input_tokens": 3, "output_tokens": 2}}
EMBEDDING = {"object": "list", "model": "embed-test", "usage": USAGE,
             "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]}

# The app: `KIND()` makes one call. DOWN refuses connections.
APP = '''
import asyncio, sys
import anthropic, httpx, moda, openai, requests, urllib3
from moda import DEFAULT_INSTRUMENTS, Instruments
BASE, DOWN = sys.argv[1], "http://user:S3CRET@127.0.0.1:9/down?token=S3CRET'S3CRET)#S3CRET"
AUTH = BASE.replace("//", "//user:S3CRET@")
messages = [{"role": "user", "content": "Hi"}]
def before_init():
    """The app turns LlamaIndex's instrumentation on itself, for the provider that Moda then uses too."""
    from opentelemetry import trace
    from opentelemetry.instrumentation.llamaindex import LlamaIndexInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    trace.set_tracer_provider(TracerProvider())
    LlamaIndexInstrumentor().instrument()
moda.init("test-key", endpoint=BASE + "/v1/traces", disable_batch=True, INIT)
moda.conversation_id = "conv?1"

def openai_chat():
    openai.OpenAI(api_key="x", base_url=BASE).chat.completions.create(model="gpt-test", messages=messages)
def anthropic_chat():
    # The locked version needs a client of its own with a current httpx.
    client = {"http_client": httpx.Client()} if anthropic.__version__.startswith("0.25.") else {}
    anthropic.Anthropic(api_key="x", base_url=BASE, **client).messages.create(
        model="claude-test", max_tokens=5, messages=messages)
def langchain():
    from langchain_openai import ChatOpenAI
    ChatOpenAI(model="gpt-test", api_key="x", base_url=BASE).invoke("Hi")
def embeddings():
    openai.OpenAI(api_key="x", base_url=BASE).embeddings.create(model="embed-test", input="S3CRET")
    asyncio.run(openai.AsyncOpenAI(api_key="x", base_url=BASE).embeddings.create(model="embed-test", input="S3CRET"))
    try: openai.OpenAI(api_key="x", base_url=DOWN, max_retries=0).embeddings.create(model="embed-test", input="S3CRET")
    except openai.APIConnectionError: pass
def bedrock_client():
    import boto3
    return boto3.client("bedrock-runtime", region_name="us-east-1", endpoint_url=BASE,
                        aws_access_key_id="x", aws_secret_access_key="x")
def bedrock():
    from opentelemetry import trace
    client = bedrock_client()
    with trace.get_tracer("app").start_as_current_span("app"):
        for model in ("amazon.titan-embed-text-v2:0", "cohere.embed-invalid-v3"):
            try: client.invoke_model(modelId=model, body='{"inputText": "S3CRET"}')
            except client.exceptions.ValidationException: pass
def bedrock_chat():
    bedrock_client().invoke_model(modelId="amazon.titan-text-lite-v1", body='{"inputText": "Hi"}')
def own_provider(instrumentor):
    """The app takes an instrumentation over from Moda, and counts the spans it gets."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    provider, exporter = TracerProvider(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor.uninstrument()
    instrumentor.instrument(tracer_provider=provider)
    return exporter
def bedrock_handover():
    from opentelemetry.instrumentation.bedrock import BedrockInstrumentor
    exporter = own_provider(BedrockInstrumentor())
    bedrock()
    print("OWN SPANS", len(exporter.get_finished_spans()))
def ollama():
    import ollama
    ollama.Client(host=BASE).embeddings(model="embed-test", prompt="S3CRET")
    asyncio.run(ollama.AsyncClient(host=BASE).embeddings(model="embed-test", prompt="S3CRET"))
def ollama_chat():
    import ollama
    ollama.Client(host=BASE).generate(model="llama-test", prompt="Hi")
    asyncio.run(ollama.AsyncClient(host=BASE).generate(model="llama-test", prompt="Hi"))
def ollama_handover():
    from opentelemetry.instrumentation.ollama import OllamaInstrumentor
    exporter = own_provider(OllamaInstrumentor())
    ollama()
    print("OWN SPANS", len(exporter.get_finished_spans()))
def llama_index():
    from llama_index.core import MockEmbedding
    from llama_index.core.llms import MockLLM
    class Vectorizer(MockEmbedding): pass
    Vectorizer(embed_dim=2).get_query_embedding("S3CRET")
    MockLLM().complete("Hi")
def http_user_agent():
    requests.get(BASE + "/ok", headers={"user-agent": "Client/1.0 (+https://user:S3CRET@host/help?token=S3CRET)"})
def http_requests():
    requests.get(AUTH + "/ok?token=S3CRET#S3CRET")
    requests.get(BASE + "/redirect", params={"token": "S3CRET"})
    try: requests.get("http://127.0.0.1:9/down", params={"token": "S3CRET"}, auth=("user", "S3CRET"))
    except requests.ConnectionError: pass
    try: requests.get(DOWN)
    except requests.ConnectionError: pass
def http_urllib3():
    pool = urllib3.PoolManager()
    pool.request("GET", AUTH + "/ok?token=S3CRET")
    pool.request("GET", BASE + "/redirect?token=S3CRET")
    try: pool.request("GET", DOWN, retries=0)
    except urllib3.exceptions.HTTPError: pass
    pool = urllib3.HTTPConnectionPool("127.0.0.1", 9)
    try: pool.urlopen("GET", "/down?token=a S3CRET", retries=0)
    except urllib3.exceptions.HTTPError: pass
def sql():
    import sqlalchemy
    with sqlalchemy.create_engine("sqlite://").connect() as connection:
        connection.execute(sqlalchemy.text("select 'S3CRET'"))
def redis():
    import redis
    try: redis.Redis(port=9).get("S3CRET")
    except redis.ConnectionError: pass

for kind in "CALLS".split():
    globals()[kind]()
moda.flush()
'''
EVERYTHING = "openai_chat anthropic_chat langchain embeddings bedrock ollama http_requests http_urllib3 sql redis"


@pytest.fixture
def run_app():
    exports, metrics, traceparents = [], [], {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            path = self.path.split("?")[0]
            if path.startswith("/v1/traces"):
                exports.append(body)
            elif path.startswith("/v1/metrics"):
                metrics.append(body)
            else:
                traceparents[path] = self.headers.get("traceparent")
            answer = {"/chat/completions": CHAT, "/v1/messages": MESSAGE, "/embeddings": EMBEDDING,
                      "/api/embeddings": {"embedding": [0.1]},
                      "/api/generate": {"model": "llama-test", "response": "Hello"}}.get(path, {})
            invalid = "embed-invalid" in path
            if invalid:
                answer = {"message": "Malformed input: S3CRET"}
            body = b"" if path.startswith(("/v1/traces", "/v1/metrics")) else json.dumps(answer).encode()
            self.send_response(302 if path == "/redirect" else 400 if invalid else 200)
            if invalid:
                self.send_header("x-amzn-errortype", "ValidationException")
            if path == "/redirect":
                self.send_header("location", f"//user:S3CRET@{self.headers['host']}/landed?token=S3CRET")
            self.send_header("content-type", "application/json")
            self.send_header("content-location", "/ok?token=two S3CRET")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def run(calls, init="", **env):
        base = f"http://127.0.0.1:{server.server_port}"
        other = os.getenv("MODA_TEST_PYTHON")
        # Without `-I`, `-c` imports Moda from the working directory, and not the wheel installed there.
        python = [other, "-I"] if other else [sys.executable]
        ours = ("MODA_", "TRACELOOP_", "OTEL_")
        clean = {key: value for key, value in os.environ.items() if not key.startswith(ours)}
        result = subprocess.run(
            [*python, "-c", APP.replace("INIT", init).replace("CALLS", calls), base],
            env={**clean, "TRACELOOP_METRICS_ENABLED": "false", **env}, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        spans = []
        for request in map(ExportTraceServiceRequest.FromString, exports):
            for scope in (scope for resource in request.resource_spans for scope in resource.scope_spans):
                for span in scope.spans:
                    attributes = {item.key: item.value.string_value or item.value.int_value for item in span.attributes}
                    spans.append(SimpleNamespace(
                        name=span.name, scope=scope.scope.name, attributes=attributes, trace_id=span.trace_id.hex(),
                        span_id=span.span_id.hex(), parent=span.parent_span_id.hex(), status=span.status,
                        events=span.events))
        return SimpleNamespace(
            spans=spans, names=sorted(span.name for span in spans), sent=b"".join(exports), metrics=b"".join(metrics),
            traceparents=traceparents, output=result.stdout)

    yield run
    server.shutdown()
    server.server_close()


def test_the_default_records_model_calls_and_nothing_else(run_app):
    app = run_app(EVERYTHING)
    assert app.names == ["anthropic.chat", "app", "openai.chat", "openai.chat"]
    assert b"S3CRET" not in app.sent
    for span in (span for span in app.spans if span.name != "app"):
        assert span.attributes["moda.conversation_id"] == "conv?1"
        assert span.attributes["gen_ai.prompt.0.content"] == "Hi"
        assert span.attributes["gen_ai.completion.0.content"] == "Hello"
        assert span.attributes["gen_ai.usage.input_tokens"] == 3
    # Model calls still carry their own trace to the provider. Other requests carry none.
    assert app.traceparents["/chat/completions"].split("-")[1:3] in [[s.trace_id, s.span_id] for s in app.spans]
    assert app.traceparents["/ok"] is None


def test_each_instrument_needs_a_decision():
    assert {instrument.name for instrument in set(Instruments) - DEFAULT_INSTRUMENTS} == {
        "EMBEDDINGS", "PYMYSQL", "REDIS", "REQUESTS", "URLLIB3", "WEB",
        "CHROMA", "LANCEDB", "MARQO", "MILVUS", "PINECONE", "QDRANT", "WEAVIATE"}


@pytest.mark.parametrize("semconv,url_keys", [
    ("", {"http.url"}), ("http", {"url.full"}), ("http/dup", {"http.url", "url.full"})])
@pytest.mark.parametrize("instrument,call,paths", [
    # `requests` follows a redirect inside the call that is recorded.
    ("REQUESTS", "http_requests", ["/down", "/down", "/ok", "/redirect"]),
    ("URLLIB3", "http_urllib3", ["/down", "/down", "/landed", "/ok", "/redirect"])])
def test_http_calls_are_sent_without_queries_or_credentials(run_app, semconv, url_keys, instrument, call, paths):
    app = run_app(call, "instruments={Instruments.%s}" % instrument, OTEL_SEMCONV_STABILITY_OPT_IN=semconv,
                  OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_RESPONSE="location,content-location")
    assert b"S3CRET" not in app.sent and b"token" not in app.sent and b"user:" not in app.sent
    for key in {"http.url", "url.full"}:
        found = sorted("/" + span.attributes[key].split("/", 3)[3] for span in app.spans if key in span.attributes)
        assert found == (paths if key in url_keys else [])
    failed = [span for span in app.spans if span.events]
    assert len(failed) == 2
    for span in failed:
        event = {item.key: item.value.string_value for item in span.events[0].attributes}
        assert "127.0.0.1" in event["exception.message"] and "127.0.0.1" in span.status.message
        assert 'File "' in event["exception.stacktrace"] and "raise " not in event["exception.stacktrace"]
    assert app.traceparents["/ok"]


def test_naming_an_instrument_replaces_the_defaults(run_app):
    app = run_app("openai_chat embeddings http_requests sql redis",
                  "instruments={Instruments.PYMYSQL, Instruments.REDIS}")
    assert app.names == ["GET", "connect", "select"]


def test_adding_to_the_defaults_keeps_model_calls(run_app):
    app = run_app("openai_chat anthropic_chat embeddings http_requests",
                  "instruments=DEFAULT_INSTRUMENTS | {Instruments.REQUESTS, Instruments.EMBEDDINGS}")
    assert app.names == ["GET"] * 4 + ["anthropic.chat", "openai.chat"] + ["openai.embeddings"] * 3


def test_embeddings_need_their_own_name(run_app):
    assert run_app("openai_chat embeddings", "instruments={Instruments.OPENAI}").names == ["openai.chat"]


def test_embedding_metrics_follow_the_same_switch(run_app):
    default = run_app("openai_chat embeddings bedrock ollama", TRACELOOP_METRICS_ENABLED="true").metrics
    assert b"gpt-test" in default
    assert b"embed" not in default
    chosen = run_app("embeddings", "instruments={Instruments.OPENAI, Instruments.EMBEDDINGS}",
                     TRACELOOP_METRICS_ENABLED="true").metrics
    assert b"embed-test" in chosen


def bedrock_as_one_name(app):
    """Span IDs by name. The names of Bedrock's spans depend on the version of its instrumentation."""
    return sorted(("bedrock" if "bedrock" in span.scope else span.name, span.span_id) for span in app.spans)


def test_bedrock_embeddings_leave_no_span_and_keep_the_trace(run_app):
    app = run_app("bedrock bedrock_chat", "instruments={Instruments.BEDROCK, Instruments.URLLIB3}")
    spans = bedrock_as_one_name(app)
    assert [name for name, _ in spans] == ["POST"] * 3 + ["app", "bedrock"]
    assert b"S3CRET" not in app.sent
    ids = dict(spans)
    assert sorted(span.parent for span in app.spans if span.name == "POST") == sorted(
        [ids["app"], ids["app"], ids["bedrock"]])


def test_bedrock_embeddings_can_be_recorded(run_app):
    app = run_app("bedrock", "instruments={Instruments.BEDROCK, Instruments.EMBEDDINGS}")
    assert [name for name, _ in bedrock_as_one_name(app)] == ["app", "bedrock", "bedrock"]


def test_llama_index_instrumented_before_init(run_app):
    app = run_app("llama_index", "instruments=(before_init(), {Instruments.LLAMA_INDEX})[1]")
    assert any(name.startswith("MockLLM.") for name in app.names)
    assert b"S3CRET" not in app.sent


def test_ollama_embeddings_are_left_out(run_app):
    assert run_app("ollama ollama_chat", "instruments={Instruments.OLLAMA}").names == ["ollama.completion"] * 2


@pytest.mark.parametrize("instrument", ["bedrock", "ollama"])
def test_an_app_that_takes_over_an_instrumentation_gets_embeddings(run_app, instrument):
    app = run_app(instrument + "_handover", "instruments={Instruments.%s}" % instrument.upper())
    assert "OWN SPANS 2" in app.output
    assert b"S3CRET" not in app.sent


@pytest.mark.parametrize("extra,recorded", [("", False), (", Instruments.EMBEDDINGS", True)])
def test_llama_index_embeddings_are_found_by_type(run_app, extra, recorded):
    app = run_app("llama_index", "instruments={Instruments.LLAMA_INDEX%s}" % extra)
    assert any(name.startswith("MockLLM.") for name in app.names)
    assert any(name.startswith("Vectorizer.") for name in app.names) == recorded
    assert (b"S3CRET" in app.sent) == recorded


def test_the_user_agent_is_sent_without_url_secrets(run_app):
    app = run_app("http_user_agent", "instruments={Instruments.REQUESTS}", OTEL_SEMCONV_STABILITY_OPT_IN="http")
    assert app.names == ["GET"]
    assert app.spans[0].attributes["user_agent.original"] == "Client/1.0 (+https://host/help"


def test_blocking_still_removes_from_the_defaults(run_app):
    app = run_app("openai_chat anthropic_chat", "block_instruments={Instruments.OPENAI, Instruments.REQUESTS}")
    assert app.names == ["anthropic.chat"]


@pytest.mark.parametrize("init,warns", [
    ("block_instruments=set(DEFAULT_INSTRUMENTS)", False), ("instruments={Instruments.EMBEDDINGS}", True)])
def test_only_a_chosen_set_that_records_nothing_is_warned_about(run_app, init, warns):
    assert ("No valid instruments set" in run_app("", init).output) == warns


def pipeline(record_embeddings=False, limits=None):
    """A provider that exports to Moda and to the app, and what each received."""
    moda, own = InMemorySpanExporter(), InMemorySpanExporter()
    provider, processor = TracerProvider(span_limits=limits), SimpleSpanProcessor(moda)
    limit_capture(processor, set(Instruments) - (set() if record_embeddings else {Instruments.EMBEDDINGS}))
    provider.add_span_processor(processor)
    provider.add_span_processor(SimpleSpanProcessor(own))
    return provider, moda, own


@pytest.mark.parametrize("scope,name,attributes,embedding", [
    ("openai.v1", "openai.embeddings", {"llm.request.type": "embedding"}, True),
    ("cohere", "cohere.embed", {"llm.request.type": "embedding"}, True),
    ("mistralai", "embeddings", {"gen_ai.operation.name": "embeddings"}, True),
    ("mistralai_sdk_tracer", "embeddings_v1_embeddings_post", {}, True),
    ("mistralai_sdk_tracer", "chat_completion_v1_chat_completions_post", {}, False),
    ("llamaindex", "get_query_embedding.task", {}, True),
    ("llamaindex", "OpenAI.task", {}, False),
    ("cohere", "cohere.rerank", {"llm.request.type": "rerank"}, False),
    ("openai_v2", "an app's own instrumentation", {"gen_ai.operation.name": "embeddings"}, False),
])
def test_embedding_calls_by_instrumentation(scope, name, attributes, embedding):
    scope = scope if scope == "mistralai_sdk_tracer" else "opentelemetry.instrumentation." + scope
    for record_embeddings in (False, True):
        provider, moda, own = pipeline(record_embeddings)
        span = provider.get_tracer(scope).start_span(name, attributes=attributes)
        span.end()
        assert len(moda.get_finished_spans()) == (0 if embedding and not record_embeddings else 1)
        assert len(own.get_finished_spans()) == 1


def test_spans_inside_an_embedding_call_move_to_its_parent():
    provider, moda, own = pipeline()
    app = provider.get_tracer("app")
    embeddings = provider.get_tracer("opentelemetry.instrumentation.openai.v1")
    attributes = {"llm.request.type": "embedding"}
    with app.start_as_current_span("workflow") as workflow:
        with embeddings.start_as_current_span("openai.embeddings", attributes=attributes) as embedding:
            app.start_span("http").end()
    with embeddings.start_as_current_span("openai.embeddings", attributes=attributes):
        app.start_span("root").end()

    parents = {span.name: span.parent for span in moda.get_finished_spans()}
    assert parents == {"http": workflow.get_span_context(), "workflow": None, "root": None}
    assert own.get_finished_spans()[0].parent == embedding.get_span_context()


def test_a_span_that_outlives_the_embedding_call_still_moves():
    provider, moda, own = pipeline()
    embedding = provider.get_tracer("opentelemetry.instrumentation.openai.v1").start_span(
        "openai.embeddings", attributes={"llm.request.type": "embedding"})
    child = provider.get_tracer("app").start_span("http", context=set_span_in_context(embedding))
    embedding.end()
    gone = weakref.ref(embedding)
    del embedding
    gc.collect()
    assert gone() is None
    child.end()
    assert [span.parent for span in moda.get_finished_spans()] == [None]


@pytest.mark.parametrize("key,recorded,sent", [
    ("http.url", "http://h/projects//team@example/items", "http://h/projects//team@example/items"),
    ("http.url", "http://user:pass@h/a//b@c?q=a b#c", "http://h/a//b@c"),
    ("http.target", "//team@example/items?q=1", "//team@example/items"),
    ("http.response.header.content-location", ("/example?q=two WORD",), ("/example",)),
    ("http.response.header.content_location", ("example?q=two WORD",), ("example",)),
    ("http.response.header.location", ("//user:pass@h/a//b@c",), ("//h/a//b@c",)),
    ("http.response.header.content-location", ("https://h/s3://team@x/items",), ("https://h/s3://team@x/items",)),
    ("http.request.header.referer", (' "https://user:pass@h/x"',), (' "https://h/x"',)),
    ("http.request.header.x-from", ("a https://user:pass@h/x",), ("a https://h/x",)),
    ("http.response.header.link", ("<https://user:pass@h/x>; rel=next",), ("<https://h/x>; rel=next",)),
    ("http.request.method", "GET", "GET"),
])
def test_only_the_secret_parts_of_a_url_are_removed(key, recorded, sent):
    provider, moda, _ = pipeline()
    provider.get_tracer("opentelemetry.instrumentation.requests").start_span("GET", attributes={key: recorded}).end()
    assert dict(moda.get_finished_spans()[0].attributes) == {key: sent}


def test_tracebacks_keep_frames_without_their_source():
    group = """  + Exception Group Traceback (most recent call last):
  |   File "a.py", line 1, in f
  |     get("S3CRET",
  | 
  |         "S3CRET")
  |     ~~~^^^
  | ExceptionGroup: two (2 sub-exceptions)
  +-+---------------- 1 ----------------
    | Traceback (most recent call last):
    |   File "b.py", line 2, in g
    |     | S3CRET
    | ValueError: one
    +------------------------------------

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "c.py", line 3, in h
    + "S3CRET"

    | "S3CRET"
  [Previous line repeated 3 more times]
KeyError: 'x'
"""  # noqa: W291
    secret_or_marks = ("S3CRET", "~~~")
    kept = _without_source_lines(group).split("\n")
    assert kept == [line for number, line in enumerate(group.split("\n"))
                    if not any(text in line for text in secret_or_marks) and number not in (3, 19)]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="needs exception groups")
def test_a_real_exception_group_is_sent_without_source_lines():
    provider, moda, _ = pipeline()
    with pytest.raises(ExceptionGroup):  # noqa: F821
        with provider.get_tracer("opentelemetry.instrumentation.requests").start_as_current_span("GET"):
            try:
                raise ValueError("inner")  # S3CRET
            except ValueError as error:
                raise ExceptionGroup("S3CRET"[:0] + "outer", [error])  # noqa: F821
    stacktrace = moda.get_finished_spans()[0].events[0].attributes["exception.stacktrace"]
    assert "S3CRET" not in stacktrace and "ValueError: inner" in stacktrace and stacktrace.count('File "') >= 2


def test_long_values_are_cleaned_in_linear_time():
    provider, moda, _ = pipeline()
    header = "a" * 300_000
    tracer = provider.get_tracer("opentelemetry.instrumentation.requests")
    started = time.process_time()
    tracer.start_span("GET", attributes={"http.response.header.x": (header, ":" * 300_000, "//" * 150_000)}).end()
    assert time.process_time() - started < 2  # the quadratic one took minutes
    assert moda.get_finished_spans()[0].attributes["http.response.header.x"][0] == header


@pytest.mark.parametrize("url", ["https://user:S3CRET@host/path", "https://host/path?token=S3CRET a S3CRET"])
def test_values_that_can_be_cut_short_are_left_out(url):
    for limit in range(1, 200):
        provider, moda, _ = pipeline(limits=SpanLimits(max_attribute_length=limit))
        span = provider.get_tracer("opentelemetry.instrumentation.requests").start_span("GET", attributes={
            "http.url": url, "http.response.header.x": (f"see {url}",), "http.request.method": "GET"})
        span.set_status(StatusCode.ERROR, f"Failed: {url}")
        span.add_event("exception", {
            "exception.message": f"Failed: {url}", "exception.stacktrace": f"ValueError: Failed: {url}"})
        span.end()
        sent = moda.get_finished_spans()[0]
        event = sent.events[0].attributes
        whole = {
            "http.url": sent.attributes.get("http.url") == "https://host/path",
            "message": event.get("exception.message") == "Failed: https://host/path",
            "stack": event.get("exception.stacktrace") == "ValueError: Failed: https://host/path"}
        assert whole == {"http.url": limit > len(url), "message": limit > len(url) + 8, "stack": limit > len(url) + 20}
        assert sent.status.description == ("Failed: https://host/path" if limit > len(url) else None)
        left_out = "http.url" not in sent.attributes and not event and "http.response.header.x" not in sent.attributes
        assert left_out == (limit <= len(url))
        assert "http.request.method" in sent.attributes


def test_a_url_that_cannot_be_parsed_is_left_out():
    provider, moda, _ = pipeline()
    url = "http://user:S3CRET@[host/x"
    span = provider.get_tracer("opentelemetry.instrumentation.requests").start_span("GET", attributes={
        "http.url": url, "http.response.header.location": (url,)})
    span.set_status(StatusCode.ERROR, f"Failed: {url}")
    span.end()
    sent = moda.get_finished_spans()[0]
    assert (dict(sent.attributes), sent.status.description) == ({}, None)


@pytest.mark.parametrize("key", ["http.url", "http.response.header.location"])
@pytest.mark.parametrize("value", [204, (1, 2), True])
def test_a_url_that_is_not_text_does_not_break_the_request(key, value):
    provider, moda, _ = pipeline()
    provider.get_tracer("opentelemetry.instrumentation.requests").start_span("GET", attributes={
        key: value, "http.status_code": 204}).end()
    assert dict(moda.get_finished_spans()[0].attributes) == {"http.status_code": 204}


def test_a_processor_sees_a_start_for_each_end():
    seen = []

    class Tracker(SpanProcessor):
        def on_start(self, span, parent_context=None):
            seen.append(("start", span.name))

        def on_end(self, span):
            seen.append(("end", span.name))

    provider, tracker = TracerProvider(), Tracker()
    limit_capture(tracker, DEFAULT_INSTRUMENTS)
    provider.add_span_processor(tracker)
    embeddings = provider.get_tracer("opentelemetry.instrumentation.cohere")
    with embeddings.start_as_current_span("cohere.embed", attributes={"llm.request.type": "embedding"}):
        provider.get_tracer("app").start_span("http").end()
    assert seen == [("start", "http"), ("end", "http")]


def test_dropped_counts_are_kept():
    limits = SpanLimits(max_span_attributes=1, max_events=1, max_event_attributes=1)
    provider, moda, own = pipeline(limits=limits)
    span = provider.get_tracer("opentelemetry.instrumentation.requests").start_span("GET", attributes={"a": 1, "b": 2})
    for _ in range(2):
        span.add_event("event", {"a": 1, "b": 2})
    span.end()
    for exporter in (moda, own):
        sent = exporter.get_finished_spans()[0]
        assert (sent.dropped_attributes, sent.dropped_events, sent.events[0].dropped_attributes) == (1, 1, 1)


def test_the_app_still_exports_the_whole_url():
    provider, moda, own = pipeline()
    url, redirect = "http://user:pass@host/x?q=1", ("//user:pass@host/x?q=1",)
    attributes = {"http.response.header.location": redirect, "http.target": "/x?q=1",
                  "url.query": "q=1", "url.full": url,
                  "moda.conversation_id": "a?b"}
    provider.get_tracer("opentelemetry.instrumentation.requests").start_span("GET", attributes=attributes).end()
    assert dict(own.get_finished_spans()[0].attributes) == attributes
    assert dict(moda.get_finished_spans()[0].attributes) == {
        "http.response.header.location": ("//host/x",), "http.target": "/x", "url.full": "http://host/x",
        "moda.conversation_id": "a?b"}
