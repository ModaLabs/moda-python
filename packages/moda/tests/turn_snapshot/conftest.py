"""A local stand-in for Moda's ingest, and a clean slate for every test."""

import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from moda.turn_snapshot import _upload
from traceloop.sdk.context import set_conversation_id_value
from traceloop.sdk.tracing.tracing import TracerWrapper


def rejection(body):
    """Why ingest would refuse a snapshot, or None. The wire format's field rules."""

    def units(value):
        return len(value.encode("utf-16-le", "surrogatepass")) // 2

    def text(value, limit=512):
        return isinstance(value, str) and 0 < units(value) <= limit

    if len(body) > 64 * 1024:
        return "too_large"
    snapshot = json.loads(body)
    if snapshot.get("schema") != "moda_turn_snapshot.v1":
        return "unknown_schema"
    for field in ("harness", "conversationId", "turnId"):
        if not text(snapshot.get(field)):
            return f"invalid_{field}"
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", snapshot["occurredAt"]):
        return "invalid_occurredAt"
    if units(snapshot["commit"]) > 64 or not isinstance(snapshot["continuation"], bool):
        return "invalid_commit"
    for tool in snapshot["tools"]:
        if not text(tool["name"], 10**6) or not re.fullmatch("[0-9a-f]{64}", tool["schemaHash"]):
            return "invalid_tools"
    for listed in snapshot["toolLists"]:
        if not re.fullmatch("[0-9a-f]{64}", listed["sha256"]):
            return "invalid_toolLists"
    memory = snapshot.get("memory")
    if memory is not None and len(memory["ids"]) != len(memory.get("scores", [])):
        return "invalid_memory"
    waiting = [(snapshot.get("state"), 0)]
    while waiting:
        value, depth = waiting.pop()
        if isinstance(value, (dict, list)):
            if depth > 64:
                return "invalid_state_depth"
            waiting += [(child, depth + 1) for child in (value.values() if isinstance(value, dict) else value)]
    return None


class FakeIngest:
    """Checks uploads and snapshots as ingest does. `answer(method, path)` can return another status."""

    def __init__(self):
        self.requests = []
        self.answer = lambda method, path: None
        self.delay = 0.0
        self.trickle = False
        self.reason = "refused"
        self.active = self.most_active = 0
        self._lock = threading.Lock()
        ingest = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _serve(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                with ingest._lock:
                    ingest.active += 1
                    ingest.most_active = max(ingest.most_active, ingest.active)
                    ingest.requests.append((self.command, self.path, dict(self.headers), body))
                try:
                    time.sleep(ingest.delay)
                    self._reply(*ingest._judge(self.command, self.path, self.headers, body))
                except OSError:
                    pass
                finally:
                    with ingest._lock:
                        ingest.active -= 1

            def _reply(self, status, reason):
                answer = json.dumps({"reason": reason}).encode()
                self.send_response(status)
                if 300 <= status < 400:
                    self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", str(len(answer) + (1000 if ingest.trickle else 0)))
                self.end_headers()
                self.wfile.write(answer)
                while ingest.trickle:
                    self.wfile.write(b" ")
                    time.sleep(0.02)

            do_PUT = do_POST = do_GET = _serve

            def log_message(self, *args):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass

        self._server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def _judge(self, method, path, headers, body):
        status = self.answer(method, path)
        if status is not None:
            return status, self.reason
        if headers["Authorization"] != "Bearer test-key":
            return 401, "unauthorized"
        if method == "POST" and path == "/v1/turn-snapshots":
            reason = rejection(body)
            return (400, reason) if reason else (202, "")
        file = re.fullmatch("/v1/files/([0-9a-f]{64})", path)
        if method == "PUT" and file:
            matches = hashlib.sha256(body).hexdigest() == file[1] and headers["x-moda-content-size"] == str(len(body))
            return (200, "") if matches else (422, "mismatch")
        return 404, "not found"

    @property
    def snapshots(self):
        return [json.loads(body) for _, path, _, body in self.requests if path == "/v1/turn-snapshots"]

    @property
    def files(self):
        return [(path.rpartition("/")[2], body) for _, path, _, body in self.requests if path.startswith("/v1/files/")]

    def close(self):
        self.trickle = False
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def ingest():
    fake = FakeIngest()
    yield fake
    fake.close()


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("API_KEY", "BASE_URL", "HEADERS"):
        monkeypatch.delenv(f"MODA_{name}", raising=False)
        monkeypatch.delenv(f"TRACELOOP_{name}", raising=False)
    # What an earlier test's moda.init left behind.
    monkeypatch.setattr(TracerWrapper, "headers", {})
    monkeypatch.setattr(TracerWrapper, "endpoint", None)
    monkeypatch.setattr(TracerWrapper, "exports_to", None)
    monkeypatch.setattr(_upload, "RETRY_DELAY_SECONDS", 0.0)
    set_conversation_id_value(None)
    _upload._ingests.clear()
    yield
    set_conversation_id_value(None)
    _upload.background.flush(5)
    _upload._ingests.clear()


@pytest.fixture
def errors():
    return []


@pytest.fixture
def make(ingest, errors):
    """Creates a recorder that talks to the fake ingest and collects its errors."""
    import moda

    def create(harness="agent", **options):
        options = {
            "api_key": "test-key",
            "endpoint": ingest.url,
            "on_error": lambda error: errors.append(str(error)),
            "timeout": 2.0,
            **options,
        }
        return moda.TurnSnapshots(harness, **options)

    return create
