"""No credential of an OpenAI or Anthropic call may be on its span."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import anthropic
import openai
import pytest
from moda.experiments._options import _running
from opentelemetry import trace
from traceloop.sdk.decorators import task
from traceloop.sdk.openclaw import trace_openclaw_operation

SECRET = "FAKE-CREDENTIAL"
HELLO = [{"role": "user", "content": "Hi"}]
CHOICE = {"index": 0, "finish_reason": "stop", "text": "Hi", "message": HELLO[0], "delta": HELLO[0]}
USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "input_tokens": 1, "output_tokens": 1,
         "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
ANSWERS = {
    "/chat/completions": {"object": "chat.completion", "choices": [CHOICE]},
    "/completions": {"object": "text_completion", "choices": [CHOICE]},
    "/embeddings": {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]},
    "/responses": {"object": "response", "status": "completed", "output": []},
    "/messages": {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
}
CALLS = {
    "chat": lambda client, **kwargs: client.chat.completions.create(model="m", messages=HELLO, **kwargs),
    "completions": lambda client, **kwargs: client.completions.create(model="m", prompt="Hi", **kwargs),
    "embeddings": lambda client, **kwargs: client.embeddings.create(model="m", input="Hi", **kwargs),
    "responses": lambda client, **kwargs: client.responses.create(model="m", input="Hi", **kwargs),
    "anthropic": lambda client, **kwargs: client.messages.create(model="m", max_tokens=1, messages=HELLO, **kwargs),
}


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        path = self.path.split("?")[0]
        answer = next(value for end, value in ANSWERS.items() if path.endswith(end))
        answer = {"model": "m", "created": 1, "service_tier": None, "usage": USAGE, **answer, "id": uuid4().hex}
        if request.get("stream"):
            event = "message_start" if path.endswith("/messages") else "response.completed"
            data = {"type": event, "sequence_number": 0, "message": answer, "response": answer, **answer}
            data["type"] = event
            name = "" if "completions" in path else f"event: {event}\n"
            body, content_type = f"{name}data: {json.dumps(data)}\n\n", "text/event-stream"
        else:
            body, content_type = json.dumps(answer), "application/json"
        self.send_response(400 if self.headers.get("x-fail") else 200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture(scope="module")
def host():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("how", ["answered", "streamed", "refused", "bad header"])
@pytest.mark.parametrize("name", CALLS)
async def test_no_credential_is_exported(host, exporter, name, how, is_async):
    if name == "embeddings" and how == "streamed":
        pytest.skip("embeddings do not stream")
    if name == "anthropic":
        pytest.importorskip("anthropic.resources.beta.messages", reason="too old for moda-anthropic")
    library = anthropic if name == "anthropic" else openai
    client_class = getattr(library, ("Async" if is_async else "") + ("Anthropic" if name == "anthropic" else "OpenAI"))
    client = client_class(
        # HTTP does not allow a line break in a header.
        api_key=SECRET + ("\n" if how == "bad header" else ""),
        base_url=f"http://user:{SECRET}@{host}/v1" + (f"?key={SECRET}" if how == "bad header" else ""),
        default_headers={"X-Default": SECRET},
        default_query={"default": SECRET},
        max_retries=0,
        timeout=5,
    )
    headers = {"Authorization": f"Bearer {SECRET}", "api-key": SECRET, "X-Custom": SECRET}
    if how == "bad header":
        headers = {"X-Custom": SECRET + "\n"}
    if how == "refused":
        headers["x-fail"] = "1"
    kwargs = {"extra_headers": headers, "extra_query": {"key": SECRET}, "extra_body": {"key": SECRET}}
    if how == "streamed":
        kwargs["stream"] = True

    async def call():
        result = CALLS[name](client, **kwargs)
        result = await result if is_async else result
        if how == "streamed":
            _ = [event async for event in result] if is_async else list(result)

    if how in ("refused", "bad header"):
        with pytest.raises(library.APIError):
            await call()
    else:
        await call()

    (span,) = exporter.get_finished_spans()
    assert SECRET not in span.to_json()
    assert "llm.headers" not in span.attributes
    if name in ("chat", "completions", "embeddings"):
        assert span.attributes["gen_ai.openai.api_base"].rstrip("/") == f"http://{host}/v1"
    if how in ("refused", "bad header"):
        assert "Traceback" in span.events[0].attributes["exception.stacktrace"]


@pytest.mark.parametrize("related", ["cause", "member"])
@pytest.mark.parametrize("wrapper", [
    task(name="failing"),
    trace_openclaw_operation("failing"),
    lambda run: _running(trace.get_tracer("test").start_span("option"))(run),
], ids=["task", "openclaw", "option"])
def test_moda_span_records_only_its_own_error(exporter, wrapper, related):
    if related == "member" and sys.version_info < (3, 11):
        pytest.skip("no exception groups")

    def failing():
        if related == "member":
            raise ExceptionGroup("Failed", [ValueError(SECRET)])  # noqa: F821
        raise RuntimeError("Failed") from ValueError(SECRET)

    with pytest.raises(Exception, match="Failed"):
        wrapper(failing)()
    (span,) = exporter.get_finished_spans()
    assert SECRET not in span.to_json()
    assert "Failed" in span.events[0].attributes["exception.stacktrace"].splitlines()[-1]
