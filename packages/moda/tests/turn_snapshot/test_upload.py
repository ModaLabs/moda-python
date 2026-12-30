"""Files, failures, retries, endpoints and process exit."""

import json
import logging
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time

import httpx
import pytest

import moda
from moda.turn_snapshot import _upload, sha256_hex

PAGE = {"page": "x" * 9000}
PAGE_FILE = json.dumps(PAGE["page"]).encode()


def test_upload_media_returns_a_reference_block(make, ingest, errors):
    snapshots = make()
    block = snapshots.upload_media(bytearray(b"image"), "Image/PNG", file_name="chart.png")
    assert block == {
        "type": "artifact_ref",
        "sha256": sha256_hex(b"image"),
        "mime_type": "image/png",
        "size_bytes": 5,
        "name": "chart.png",
    }
    assert "name" not in snapshots.upload_media(b"image", "image/png")
    assert snapshots.flush()
    ((method, path, headers, body),) = ingest.requests
    assert (method, path, body) == ("PUT", f"/v1/files/{sha256_hex(b'image')}", b"image")
    assert headers["Content-Type"] == "image/png" and headers["x-moda-content-size"] == "5"
    assert headers["User-Agent"].startswith("moda-ai-python")


def test_upload_media_refuses_what_cannot_be_sent(make, ingest, errors):
    snapshots = make()
    assert snapshots.upload_media("text", "text/plain") is None
    assert snapshots.upload_media(b"", "text/plain") is None
    assert snapshots.upload_media(bytes(16 * 1024 * 1024 + 1), "video/mp4") is None
    assert snapshots.upload_media(b"x", "") is None
    assert snapshots.upload_media(b"x", "image/png\r\nX: y") is None
    assert snapshots.upload_media(b"x", "not a type") is None
    assert snapshots.upload_media(b"x", "image/") is None
    assert len(errors) == 7 and snapshots.flush() and ingest.requests == []


def test_upload_media_leaves_out_type_parameters(make, ingest, errors):
    """Ingest refuses a reference whose type has any."""
    snapshots = make()
    assert snapshots.upload_media(b"text", "Text/Plain; charset=utf-8")["mime_type"] == "text/plain"
    assert snapshots.flush() and errors == [] and ingest.requests[0][2]["Content-Type"] == "text/plain"


def test_an_uploaded_file_in_a_recorded_message(make, ingest, exporter):
    """The README example: the block reaches the span as ingest reads it."""
    from opentelemetry import trace
    from traceloop.sdk.tracing.manual import LLMMessage, track_llm_call

    moda.conversation_id = "c"
    block = make().upload_media(b"image", "image/png", file_name="chart.png")
    content = [{"type": "text", "text": "What does this chart show?"}, block]
    with track_llm_call(vendor="my-provider", type="chat") as span:
        trace.get_current_span().set_attribute("moda.conversation_id", moda.conversation_id)
        span.report_request(model="my-model", messages=[LLMMessage(role="user", content=json.dumps(content))])
        span.report_response(model="my-model", completions=["Rising sales."])
    (span,) = exporter.get_finished_spans()
    assert json.loads(span.attributes["gen_ai.prompt.0.content"]) == content
    assert span.attributes["gen_ai.completion.0.content"] == "Rising sales."
    assert span.attributes["moda.conversation_id"] == "c"


def test_files_are_sent_once_across_turns_and_recorders(make, ingest, errors):
    for name in ("one", "two"):
        snapshots = make(name)
        snapshots.record_tool_list("mcp", "server", [{"name": "listed"}])
        for turn in range(3):
            snapshots.capture(str(turn), conversation_id="c", state=PAGE)
        assert snapshots.flush()
    assert len(ingest.snapshots) == 6 and len(ingest.files) == 2


def test_a_file_is_sent_again_after_the_refresh_window(make, ingest, errors, monkeypatch):
    snapshots = make()
    snapshots.capture("1", conversation_id="c", state=PAGE)
    assert snapshots.flush()
    monkeypatch.setattr(_upload, "REFRESH_SECONDS", 0.0)
    snapshots.capture("2", conversation_id="c", state=PAGE)
    assert snapshots.flush() and len(ingest.files) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429])
def test_a_4xx_is_reported_once_and_not_repeated(make, ingest, errors, status):
    ingest.answer = lambda method, path: status
    ingest.reason = "bad\r\nreason" + "x" * 1000
    snapshots = make()
    snapshots.capture("t", conversation_id="c")
    snapshots.flush()
    assert len(ingest.requests) == 1
    (error,) = errors
    assert f"HTTP {status}" in error and "\n" not in error and len(error) < 320


def test_a_5xx_is_tried_once_more(make, ingest, errors):
    answers = iter([503, None])
    ingest.answer = lambda method, path: next(answers)
    snapshots = make()
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == [] and len(ingest.requests) == 2
    ingest.answer = lambda method, path: 500
    snapshots.capture("u", conversation_id="c")
    assert snapshots.flush()
    assert len(ingest.requests) == 4 and len(errors) == 1


def test_a_redirect_is_not_followed(make, ingest, errors):
    ingest.answer = lambda method, path: 302
    snapshots = make()
    snapshots.capture("t", conversation_id="c")
    snapshots.flush()
    assert [path for _, path, _, _ in ingest.requests] == ["/v1/turn-snapshots"] and "HTTP 302" in errors[0]


def test_failed_files_are_kept_and_sent_by_flush(make, ingest, errors):
    down = [True]
    ingest.answer = lambda method, path: 503 if method == "PUT" and down[0] else None
    snapshots = make()
    snapshots.capture("1", conversation_id="c", state=PAGE)
    assert snapshots.upload_media(b"image", "image/png") is not None
    assert snapshots.flush() is False
    assert len(ingest.snapshots) == 1
    assert snapshots.upload_media(b"image", "image/png") is not None  # still queued
    down[0] = False
    before = len(ingest.files)
    moda.flush()
    assert sorted(body for _, body in ingest.files[before:]) == sorted([PAGE_FILE, b"image"])
    assert snapshots.flush() is True and len(ingest.files) == before + 2


@pytest.fixture(params=["init", "environment"])
def disable(request, monkeypatch):
    from traceloop.sdk.tracing.tracing import TracerWrapper

    if request.param == "init":
        monkeypatch.setattr(TracerWrapper, "_TracerWrapper__disabled", False)  # put back afterwards
        return lambda: moda.init(enabled=False)
    return lambda: monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")


def test_failed_files_are_dropped_once_moda_is_disabled(make, ingest, errors, disable):
    ingest.answer = lambda method, path: 503 if method == "PUT" else None
    snapshots = make()
    snapshots.capture("1", conversation_id="c", state=PAGE)
    assert snapshots.flush() is False
    ingest.answer = lambda method, path: None
    ingest.requests.clear()
    errors.clear()
    disable()
    snapshots.retry_pending()
    assert snapshots.flush() is True
    assert ingest.requests == [] and errors == []


def test_queued_work_is_dropped_once_moda_is_disabled(make, ingest, errors, disable, monkeypatch):
    monkeypatch.setattr(_upload, "WORKERS", 1)
    release = threading.Event()
    assert _upload.background.submit(lambda: release.wait(10), 0)
    snapshots = make()
    snapshots.upload_media(b"image", "image/png")
    snapshots.capture("1", conversation_id="c", state=PAGE)
    disable()
    release.set()
    assert snapshots.flush() is True
    assert ingest.requests == [] and errors == []


def test_a_request_is_not_tried_again_once_moda_is_disabled(make, ingest, errors, disable):
    def answer(method, path):
        disable()
        return 503

    ingest.answer = answer
    snapshots = make()
    snapshots.capture("1", conversation_id="c")
    assert snapshots.flush() is True
    assert len(ingest.requests) == 1 and errors == []


def test_flush_tries_every_failed_file_once(make, ingest, errors):
    ingest.answer = lambda method, path: 503
    snapshots = make()
    images = {f"image-{number}".encode() for number in range(2 * _upload.MAX_RETRIES_PER_PASS + 1)}
    for image in images:
        snapshots.upload_media(image, "image/png")
    assert _upload.background.flush(10)
    ingest.requests.clear()
    assert snapshots.flush() is False
    assert len(ingest.files) == 2 * len(images)  # each request is tried once more after a 5xx
    ingest.requests.clear()
    ingest.answer = lambda method, path: None
    assert snapshots.flush() is True
    assert len(ingest.files) == len(images) and {body for _, body in ingest.files} == images


def test_failed_files_are_sent_by_a_later_capture_or_retry_pending(make, ingest, errors, monkeypatch):
    ingest.answer = lambda method, path: 503 if method == "PUT" else None
    snapshots = make()
    snapshots.upload_media(b"image", "image/png")
    assert _upload.background.flush(5)
    tried = len(ingest.files)
    snapshots.capture("1", conversation_id="c")
    assert _upload.background.flush(5) and len(ingest.files) == tried  # it failed a moment ago
    snapshots.retry_pending()
    assert _upload.background.flush(5) and len(ingest.files) == tried * 2
    ingest.answer = lambda method, path: None
    monkeypatch.setattr(_upload, "RETRY_INTERVAL_SECONDS", 0.0)
    snapshots.capture("2", conversation_id="c")
    assert _upload.background.flush(5) and len(ingest.files) == tried * 2 + 1
    assert snapshots.flush() is True


@pytest.mark.parametrize("status", [410, 413, 422])
def test_a_permanent_refusal_leaves_the_queue(make, ingest, errors, status):
    ingest.answer = lambda method, path: status if method == "PUT" else None
    snapshots = make()
    assert snapshots.upload_media(b"image", "image/png") is not None
    assert snapshots.flush() is True and len(ingest.files) == 1 and len(errors) == 1
    assert snapshots.upload_media(b"image", "image/png") is None


def test_failed_files_are_bounded_in_size_and_age(make, ingest, errors, monkeypatch):
    ingest.answer = lambda method, path: 503
    monkeypatch.setattr(_upload, "MAX_WAITING_BYTES", 2500)
    snapshots = make()
    for letter in b"abc":
        snapshots.upload_media(bytes([letter]) * 1000, "image/png")
        _upload.background.flush(5)
    (target,) = _upload._ingests.values()
    assert len(target._failed) == 2 and target._failed_bytes == 2000
    assert any("dropped 1 file" in error for error in errors)
    monkeypatch.setattr(_upload, "KEEP_FAILED_SECONDS", 0.0)
    snapshots.retry_pending()
    assert target._failed_bytes == 0 and not target.failed_files()


def test_timeouts(make, ingest, errors):
    ingest.delay = 0.5
    snapshots = make(timeout=0.1)
    snapshots.capture("t", conversation_id="c", state=PAGE)
    started = time.monotonic()
    assert snapshots.flush(10) is False
    assert time.monotonic() - started < 5
    assert len(errors) == 3 and all("Timeout" in error for error in errors)  # the snapshot, and the file twice


def test_a_response_that_never_ends_times_out(make, ingest, errors):
    ingest.trickle = True
    snapshots = make(timeout=0.2)
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush(10)
    assert "ReadTimeout" in errors[0]


def test_unreachable(make, errors):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    snapshots = make(endpoint=f"http://127.0.0.1:{port}")
    snapshots.capture("t", conversation_id="c")
    assert snapshots.upload_media(b"image", "image/png")["sha256"]
    snapshots.flush(10)
    assert errors and all("ConnectError" in error and "test-key" not in error for error in errors)


@pytest.mark.parametrize(
    "endpoint, base",
    [
        ("https://ingest.example", "https://ingest.example"),
        ("https://ingest.example/", "https://ingest.example"),
        ("https://ingest.example/v1/traces", "https://ingest.example"),
        (" HTTPS://ingest.example/v1/traces/ \n", "https://ingest.example"),
        ("http://collector:8080/moda/v1/traces", "http://collector:8080/moda"),
        ("https://user:pw@ingest.example:8443/v1/traces?x=1#y", "https://ingest.example:8443"),
        ("http://[::1]:4318", "http://[::1]:4318"),
    ],
)
def test_endpoints(endpoint, base):
    assert _upload.ingest_base(endpoint) == base


@pytest.mark.parametrize("endpoint", ["grpc://ingest.example:4317", "ingest.example:4317", "https://", "file:///x"])
def test_an_endpoint_without_http_is_reported_once(make, errors, endpoint):
    snapshots = make(endpoint=endpoint)
    snapshots.capture("1", conversation_id="c")
    snapshots.capture("2", conversation_id="c")
    assert len(errors) == 1 and "http" in errors[0]


def test_the_key_comes_from_the_argument_then_the_environment(make, ingest, errors, monkeypatch):
    make(api_key=None).capture("t", conversation_id="c")
    assert "API key" in errors.pop()
    make(api_key="test-key\u20ac").capture("t", conversation_id="c")
    assert "test-key" not in errors.pop()
    monkeypatch.setenv("MODA_API_KEY", "test-key\n")
    monkeypatch.setenv("MODA_BASE_URL", f"{ingest.url}/v1/traces")
    snapshots = make(api_key=None, endpoint="https://elsewhere.invalid")  # the variable wins, as in moda.init
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == [] and len(ingest.snapshots) == 1


@pytest.fixture
def init(ingest, exporter, monkeypatch):
    """What moda.init leaves behind for the trace exporter, without starting a second tracer."""
    from traceloop.sdk.tracing.tracing import TracerWrapper

    def configure(headers, endpoint=None):
        endpoint = f"{ingest.url}/v1/traces" if endpoint is None else endpoint
        monkeypatch.setattr(TracerWrapper, "exports_to", (endpoint, headers))

    return configure


def test_snapshots_and_files_use_the_headers_of_the_traces(make, ingest, errors, init, monkeypatch):
    monkeypatch.setenv("MODA_API_KEY", "another-tenant")
    init({"authorization": "Bearer test-key", "X-Route": "eu", "content-type": "x"})
    snapshots = make(api_key=None, endpoint=None)
    snapshots.capture("t", conversation_id="c", state=PAGE)
    assert snapshots.flush() and errors == [] and len(ingest.requests) == 2
    for _, _, headers, _ in ingest.requests:
        headers = {name.lower(): value for name, value in headers.items()}
        assert headers["x-route"] == "eu" and headers["content-type"] == "application/json"
    # The same ingest given explicitly is still the traces' own.
    make(api_key=None).capture("u", conversation_id="c")
    assert snapshots.flush() and errors == []


def test_an_explicit_key_wins_over_the_headers_of_the_traces(make, ingest, errors, init):
    init({"Authorization": "Bearer another-tenant"})
    snapshots = make()
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == []


@pytest.mark.parametrize("moved_by", ["argument", "environment"])
def test_another_endpoint_does_not_get_the_credentials_of_the_traces(
    make, ingest, errors, init, monkeypatch, moved_by
):
    init({"Authorization": "Bearer secret-header"}, "https://elsewhere.invalid/v1/traces")
    monkeypatch.setenv("MODA_API_KEY", "secret-key")
    if moved_by == "environment":  # after moda.init, so the traces still go to the first one
        monkeypatch.setenv("MODA_BASE_URL", ingest.url)
    snapshots = make(api_key=None, endpoint=ingest.url if moved_by == "argument" else None)
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and ingest.requests == []
    assert len(errors) == 1 and "their own api_key" in errors[0] and "secret" not in errors[0]
    make().capture("t", conversation_id="c")
    assert snapshots.flush() and len(errors) == 1 and len(ingest.snapshots) == 1


def test_of_header_names_that_differ_in_case_the_last_counts(make, ingest, errors, init):
    init({"Authorization": "Bearer old-key", "authorization": "Bearer test-key"})
    snapshots = make(api_key=None, endpoint=None)
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == [] and len(ingest.snapshots) == 1


@pytest.mark.parametrize("given", [{}, {"api_key": "test-key"}, {"endpoint": "ingest"}])
def test_a_custom_trace_exporter_needs_an_explicit_key_and_endpoint(make, ingest, errors, init, monkeypatch, given):
    monkeypatch.setenv("MODA_API_KEY", "secret-key")
    init({}, "")
    options = {"api_key": None, "endpoint": None, **given}
    snapshots = make(**{**options, "endpoint": options["endpoint"] and ingest.url})
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and ingest.requests == []
    assert len(errors) == 1 and "api_key and endpoint" in errors[0] and "secret" not in errors[0]
    make(api_key="test-key", endpoint=ingest.url).capture("t", conversation_id="c")
    assert snapshots.flush() and len(errors) == 1 and len(ingest.snapshots) == 1


def test_an_endpoint_before_init_uses_the_key_in_the_environment(make, ingest, errors, monkeypatch):
    monkeypatch.setenv("MODA_API_KEY", "test-key")
    snapshots = make(api_key=None)
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == [] and len(ingest.snapshots) == 1


def test_headers_from_the_environment(make, ingest, errors, monkeypatch):
    monkeypatch.setenv("MODA_API_KEY", "another-tenant")
    monkeypatch.setenv("MODA_BASE_URL", f"{ingest.url}/v1/traces")
    monkeypatch.setenv("MODA_HEADERS", "authorization=Bearer%20test-key")
    snapshots = make(api_key=None, endpoint=None)  # before moda.init, which would use the same ones
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == [] and len(ingest.snapshots) == 1


def test_unusable_headers_are_reported_without_their_values(make, ingest, errors, init):
    init({"Authorization": "Bearer secret\nheader"})
    snapshots = make(api_key=None, endpoint=None)
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and ingest.requests == []
    assert "headers of moda.init" in errors[0] and "secret" not in errors[0]


def test_flush_is_true_when_ingest_refused_the_snapshot(make, ingest, errors):
    ingest.answer = lambda method, path: 400
    snapshots = make()
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() is True and "HTTP 400" in errors[0]


def test_racing_uploads_of_one_file_send_it_once(make, ingest, errors):
    ingest.delay = 0.02
    snapshots = make()
    for number in range(20):
        data = f"image-{number}".encode()
        barrier = threading.Barrier(8)

        def upload():
            barrier.wait()
            snapshots.upload_media(data, "image/png")

        threads = [threading.Thread(target=upload) for _ in range(8)]
        [thread.start() for thread in threads]
        [thread.join() for thread in threads]
    assert snapshots.flush() and errors == [] and len(ingest.files) == 20


def test_a_file_is_claimed_where_it_is_found_unsent(make, ingest, errors, monkeypatch):
    """A second upload that starts and finishes before the first is queued does not repeat it."""
    snapshots = make()
    start, nested = _upload.Ingest._start, []

    def paused(self, sha256, file):
        if not nested:
            nested.append(True)
            snapshots.upload_media(b"image", "image/png")
            assert _upload.background.flush(5)
        return start(self, sha256, file)

    monkeypatch.setattr(_upload.Ingest, "_start", paused)
    snapshots.upload_media(b"image", "image/png")
    assert snapshots.flush() and len(ingest.files) == 1


def test_failures_are_logged_without_a_callback(make, ingest, caplog):
    ingest.answer = lambda method, path: 400
    snapshots = make(on_error=None)
    with caplog.at_level(logging.WARNING, "moda.turn_snapshot"):
        snapshots.capture("t", conversation_id="c")
        snapshots.flush()
    assert "HTTP 400" in caplog.text


def test_flush_waits_only_for_what_came_before_it(make, ingest):
    ingest.delay = 0.2
    snapshots = make()
    snapshots.capture("first", conversation_id="c")
    stop = time.monotonic() + 3

    def keep_going(error=None):
        if time.monotonic() < stop:
            _upload.background.submit(lambda: time.sleep(0.01), 0)

    def busy():
        while time.monotonic() < stop:
            keep_going()
            time.sleep(0.005)

    thread = threading.Thread(target=busy, daemon=True)
    thread.start()
    started = time.monotonic()
    assert snapshots.flush(3)
    assert time.monotonic() - started < 1.5
    stop = 0
    thread.join()


def test_flush_from_the_error_callback_does_not_deadlock(ingest):
    ingest.answer = lambda method, path: 400
    seen = []
    snapshots = moda.TurnSnapshots(
        "agent", api_key="test-key", endpoint=ingest.url, on_error=lambda error: seen.append(snapshots.flush(30))
    )
    snapshots.capture("t", conversation_id="c")
    started = time.monotonic()
    snapshots.flush(30)
    assert seen == [False] and time.monotonic() - started < 5


def test_own_requests_are_not_traced(make, ingest, errors, exporter):
    from opentelemetry import context
    from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY

    seen = []
    _upload.background.submit(lambda: seen.append(context.get_value(_SUPPRESS_INSTRUMENTATION_KEY)), 0)
    assert _upload.background.flush(5) and seen == [True]


def test_own_requests_are_not_logged_but_the_apps_are(make, ingest, errors, caplog):
    snapshots = make()
    with caplog.at_level(logging.INFO):
        snapshots.capture("t", conversation_id="c")
        assert snapshots.flush()
        assert "HTTP Request" not in caplog.text
        httpx.put(f"{ingest.url}/app", content=b"x")
    assert caplog.text.count("HTTP Request") == 1


def run(ingest, code, **environment):
    env = {**os.environ, "MODA_API_KEY": "test-key", "MODA_BASE_URL": f"{ingest.url}/v1/traces", **environment}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=60
    )


def test_a_script_that_exits_right_away(ingest):
    ingest.delay = 0.1
    result = run(
        ingest,
        """
        import moda
        snapshots = moda.TurnSnapshots("script")
        snapshots.capture("flushed", conversation_id="c", state={"page": "x" * 9000})
        moda.flush()
        snapshots.capture("at-exit", conversation_id="c")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert sorted(body["turnId"] for body in ingest.snapshots) == ["at-exit", "flushed"]
    assert len(ingest.files) == 1


def credentials(ingest):
    """The Authorization header of every request, by path."""
    return {
        path: next(value for name, value in headers.items() if name.lower() == "authorization")
        for _, path, headers, _ in ingest.requests
    }


SPAN_AND_SNAPSHOT = """
        from opentelemetry import trace
        with trace.get_tracer("test").start_as_current_span("turn"):
            pass
        moda.TurnSnapshots("script").capture("t", conversation_id="c")
        moda.flush()
"""


CUSTOM = """
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        custom = OTLPSpanExporter(endpoint="{first}/v1/traces", headers={{"Authorization": "Bearer custom-key"}})
"""
TRACES_AND_SNAPSHOTS = ["/v1/traces", "/v1/turn-snapshots"]


@pytest.mark.parametrize(
    "inits, first_gets, second_gets",
    [
        pytest.param(
            """
        moda.init("first-key", endpoint="{first}")
        moda.init("second-key", endpoint="{second}")
        """,
            dict.fromkeys(TRACES_AND_SNAPSHOTS, "Bearer first-key"),
            {},
            id="second-init",
        ),
        # Where a custom exporter sends is unknown, so a snapshot needs its own key and endpoint.
        pytest.param(
            CUSTOM
            + """
        moda.init("first-key", endpoint="{second}", exporter=custom)
        moda.init("second-key", endpoint="{second}")
        """,
            {"/v1/traces": "Bearer custom-key"},
            {},
            id="custom-exporter",
        ),
        pytest.param(
            CUSTOM
            + """
        moda.init("first-key", endpoint="{second}", processor=SimpleSpanProcessor(custom))
        moda.init("second-key", endpoint="{second}")
        """,
            {"/v1/traces": "Bearer custom-key"},
            {},
            id="custom-processor",
        ),
        pytest.param(
            CUSTOM
            + """
        class Empty(SimpleSpanProcessor):
            def __len__(self):
                return 0
        moda.init("first-key", endpoint="{second}", processor=Empty(custom))
        """,
            {"/v1/traces": "Bearer custom-key"},
            {},
            id="custom-processor-that-is-falsy",
        ),
        pytest.param(
            """
        moda.init("first-key", endpoint="{first}", enabled=False)
        moda.init("second-key", endpoint="{second}")
        """,
            {},
            dict.fromkeys(TRACES_AND_SNAPSHOTS, "Bearer second-key"),
            id="disabled-then-enabled",
        ),
        pytest.param(
            """
        moda.init("first-key", endpoint="{first}")
        moda.init("second-key", endpoint="{second}", enabled=False)
        """,
            {"/v1/traces": "Bearer first-key"},  # the tracer cannot be stopped, but a snapshot can
            {},
            id="enabled-then-disabled",
        ),
        pytest.param('moda.init("first-key", endpoint="{first}", enabled=False)', {}, {}, id="disabled"),
        # An init that stops for want of a key turns nothing back on.
        pytest.param(
            """
        moda.init("first-key", endpoint="{first}")
        moda.init("first-key", endpoint="{first}", enabled=False)
        moda.init()
        """,
            {"/v1/traces": "Bearer first-key"},
            {},
            id="disabled-then-an-init-without-a-key",
        ),
        # Nor does one that raises.
        pytest.param(
            """
        import os
        moda.init("first-key", endpoint="{first}", enabled=False)
        os.environ["OTEL_EXPORTER_OTLP_TRACES_TIMEOUT"] = "invalid"
        try:
            moda.init("first-key", endpoint="{first}")
        except ValueError:
            pass
        else:
            raise AssertionError("init did not raise")
        """,
            {},
            {},
            id="disabled-then-an-init-that-raises",
        ),
    ],
)
def test_where_traces_and_snapshots_go(ingest, inits, first_gets, second_gets):
    second = type(ingest)()
    try:
        code = "import moda\n" + textwrap.dedent(inits.format(first=ingest.url, second=second.url))
        result = run(
            ingest,
            code + textwrap.dedent(SPAN_AND_SNAPSHOT),
            MODA_API_KEY="",
            MODA_BASE_URL="",
            TRACELOOP_METRICS_ENABLED="false",
            OTEL_EXPORTER_OTLP_HEADERS="authorization=Bearer another-backend",
        )
        assert result.returncode == 0, result.stderr
        assert (credentials(ingest), credentials(second)) == (first_gets, second_gets)
    finally:
        second.close()


def test_decorators_and_snapshots_come_back_together(ingest):
    result = run(
        ingest,
        """
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk.decorators import task
        spans = InMemorySpanExporter()
        moda.init(enabled=False)
        moda.init(exporter=spans, disable_batch=True)

        @task(name="turn")
        def turn():
            moda.TurnSnapshots("script", api_key="test-key").capture("t", conversation_id="c")

        turn()
        moda.flush()
        assert [span.name for span in spans.get_finished_spans()] == ["turn.task"]
        """,
    )
    assert result.returncode == 0, result.stderr
    assert len(ingest.snapshots) == 1


@pytest.mark.parametrize("variable", ["OTEL_EXPORTER_OTLP_TRACES_HEADERS", "OTEL_EXPORTER_OTLP_HEADERS"])
def test_snapshots_use_the_opentelemetry_headers_the_traces_use(ingest, variable):
    result = run(
        ingest,
        f"""
        import moda
        moda.init()
        {SPAN_AND_SNAPSHOT}""",
        MODA_API_KEY="",
        TRACELOOP_METRICS_ENABLED="false",
        **{variable: "authorization=Bearer test-key"},
    )
    assert result.returncode == 0, result.stderr
    assert credentials(ingest) == dict.fromkeys(TRACES_AND_SNAPSHOTS, "Bearer test-key")
    assert len(ingest.snapshots) == 1


def test_a_hanging_ingest_does_not_hold_the_process_for_long(ingest):
    ingest.delay = 30
    started = time.monotonic()
    result = run(
        ingest,
        """
        import moda
        from moda.turn_snapshot import _upload
        snapshots = moda.TurnSnapshots("script")
        for turn in range(50):
            snapshots.capture(str(turn), conversation_id="c")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 20


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_sends_its_own_and_not_its_parents(ingest):
    result = run(
        ingest,
        """
        import os, moda
        from moda.turn_snapshot import _snapshots, _upload
        snapshots = moda.TurnSnapshots("server")
        snapshots.capture("warm", conversation_id="c")
        moda.flush()
        snapshots.record_tool_list("mcp", "server", [{"name": "listed"}])
        locks = [_upload.background._changed, _snapshots._lock, _snapshots._hashing]
        for lock in locks:
            lock.acquire()  # as if other threads held them at the fork
        child = os.fork()
        if child:
            for lock in locks:
                lock.release()
        snapshots.capture("child" if child == 0 else "parent", conversation_id="c")
        moda.flush()
        if child == 0:
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        """,
    )
    assert result.returncode == 0, result.stderr
    assert sorted(body["turnId"] for body in ingest.snapshots) == ["child", "parent", "warm"]
