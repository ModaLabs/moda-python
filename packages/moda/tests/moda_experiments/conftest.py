"""Fixtures for the experiments tests: a clean slate and a stub rules server."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from moda.experiments import _registry
from moda.experiments._runtime import runtime
from traceloop.sdk.context import set_conversation_id_value, set_user_id_value
from traceloop.sdk.exposures import clear_exposures

VECTORS = Path(__file__).parent / "vectors"


@pytest.fixture
def example_rules():
    """The wire contract's example rules document. A fresh copy each time."""
    return json.loads((VECTORS / "rules.example.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def clean_experiments():
    """No rules, no definitions, no conversation and no decisions before and after each test."""

    def clean():
        runtime.reset()
        _registry.clear()
        clear_exposures()
        set_conversation_id_value(None)
        set_user_id_value(None)

    clean()
    yield
    clean()


class RulesStub:
    """A local stand-in for `GET /v1/rules`.

    Serves `document` with an ETag made from its `version`, answers a matching
    `If-None-Match` with 304, and can be told to fail, stall or talk nonsense.
    Every request is kept in `requests`. It also accepts any POST, keeps it in
    `posts` and answers with `post_replies[path]`, so one address can stand in
    for the whole of Moda's ingest and for a model provider.
    """

    def __init__(self):
        self.document = None
        self.status = 200
        self.body = None  # raw bytes to send instead of the document
        self.delay = 0.0
        self.redirect_to = None
        self.send_etag = True
        self.cache_control = None  # e.g. "max-age=30"
        self.retry_after = None  # sent with an error status
        self.requests = []
        self.posts = []  # everything POSTed here: OTLP exports, model calls
        self.post_replies = {}  # path -> JSON to answer with
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                stub.requests.append({"path": self.path, "headers": dict(self.headers)})
                if stub.delay:
                    time.sleep(stub.delay)
                try:
                    stub.respond(self)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = self.path.split("?")[0]
                stub.posts.append({"path": path, "headers": dict(self.headers), "body": body})
                reply = json.dumps(stub.post_replies.get(path, {})).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def url(self):
        return f"{self.base}/v1/rules"

    @property
    def etag(self):
        if isinstance(self.document, dict) and "version" in self.document:
            return f'"v{self.document["version"]}"'
        return '"x"'

    def respond(self, handler):
        if self.redirect_to:
            handler.send_response(302)
            handler.send_header("Location", self.redirect_to)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        if self.status != 200:
            handler.send_response(self.status)
            if self.retry_after:
                handler.send_header("Retry-After", self.retry_after)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        if self.body is None and self.send_etag and handler.headers.get("If-None-Match") == self.etag:
            handler.send_response(304)
            handler.send_header("ETag", self.etag)
            if self.cache_control:
                handler.send_header("Cache-Control", self.cache_control)
            handler.end_headers()
            return
        body = self.body if self.body is not None else json.dumps(self.document).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        if self.send_etag and self.body is None:
            handler.send_header("ETag", self.etag)
        if self.cache_control:
            handler.send_header("Cache-Control", self.cache_control)
        handler.end_headers()
        handler.wfile.write(body)

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def stub(example_rules):
    server = RulesStub()
    server.document = example_rules
    yield server
    server.close()


def wait_until(condition, timeout=5.0):
    """Poll until `condition()` is true. Fails the test if it never is."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError("timed out waiting for the condition")
