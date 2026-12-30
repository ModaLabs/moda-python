"""A local ingest server. Nothing here leaves the machine."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import moda
from moda import state


def accepted(body):
    return json.dumps({"accepted": len(json.loads(body)["writes"]), "rejected": []})


class Ingest:
    """Records each request. `respond(n)` gives the n-th answer: a status, or (status, body)."""

    def __init__(self):
        self.requests = []
        self.respond = lambda n: 202
        self._lock = threading.Lock()
        ingest = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                with ingest._lock:
                    ingest.requests.append((self.path, dict(self.headers), body))
                    n = len(ingest.requests)
                answer = ingest.respond(n)
                status, text = answer if isinstance(answer, tuple) else (answer, accepted(body))
                try:
                    self.send_response(status)
                    if 300 <= status < 400:
                        self.send_header("Location", f"{ingest.url}/elsewhere")
                    self.send_header("Content-Length", str(len(text.encode())))
                    self.end_headers()
                    self.wfile.write(text.encode())
                except OSError:
                    pass  # the client gave up first

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def bodies(self):
        return [json.loads(body) for _, _, body in self.requests]

    @property
    def writes(self):
        return [write for body in self.bodies for write in body["writes"]]

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def ingest():
    server = Ingest()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    for name in (
        "MODA_BASE_URL",
        "TRACELOOP_BASE_URL",
        "MODA_API_KEY",
        "TRACELOOP_API_KEY",
        "TRACELOOP_TRACING_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(state, "_init_settings", {})
    moda.conversation_id = moda.user_id = None
    yield
    state.disable_state_writes()


@pytest.fixture
def errors():
    return []


@pytest.fixture
def make_writer(ingest, errors):
    """A writer to the local server. Its errors are collected as text."""

    def make(**options):
        options.setdefault("endpoint", ingest.url)
        options.setdefault("on_error", lambda error: errors.append(str(error)))
        return state.StateWriter(**{"api_key": "test-key", "flush_delay": 0.01, **options})

    return make
