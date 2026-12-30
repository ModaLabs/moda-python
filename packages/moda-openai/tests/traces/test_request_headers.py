"""Request headers, and a login or query in the base URL, are not recorded."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest
from openai import AsyncOpenAI, BadRequestError, OpenAI

SECRET = "FAKE-CREDENTIAL"
HELLO = [{"role": "user", "content": "Hi"}]
CHOICE = {"index": 0, "finish_reason": "stop", "text": "Hi", "message": HELLO[0], "delta": HELLO[0]}
USAGE = {
    "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "input_tokens": 1, "output_tokens": 1,
    "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0},
}
# The model in the request is the name of the call.
ANSWERS = {
    "chat": {"object": "chat.completion", "choices": [CHOICE]},
    "completions": {"object": "text_completion", "choices": [CHOICE]},
    "embeddings": {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]},
    "responses": {"object": "response", "status": "completed", "output": []},
}
CALLS = {
    "chat": lambda client, **kwargs: client.chat.completions.create(messages=HELLO, **kwargs),
    "completions": lambda client, **kwargs: client.completions.create(prompt="Hi", **kwargs),
    "embeddings": lambda client, **kwargs: client.embeddings.create(input="Hi", **kwargs),
    "responses": lambda client, **kwargs: client.responses.create(input="Hi", **kwargs),
}


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        name = request["model"]
        answer = {"id": uuid4().hex, "model": name, "created": 1, "service_tier": None, "usage": USAGE, **ANSWERS[name]}
        body, content_type = json.dumps(answer), "application/json"
        if request.get("stream"):
            content_type = "text/event-stream"
            body = f"data: {body}\n\n"
            if name == "responses":
                event = {"type": "response.completed", "sequence_number": 0, "response": answer}
                body = f"event: response.completed\ndata: {json.dumps(event)}\n\n"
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
    server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("how", ["answered", "streamed", "refused"])
@pytest.mark.parametrize("name", CALLS)
async def test_no_header_or_login_is_recorded(instrument_legacy, span_exporter, reader, host, name, how, is_async):
    if name == "embeddings" and how == "streamed":
        pytest.skip("embeddings do not stream")
    reader.get_metrics_data()  # Drop what earlier tests left.
    client = (AsyncOpenAI if is_async else OpenAI)(
        api_key=SECRET,
        base_url=f"http://user:{SECRET}@{host}/v1?key={SECRET}",
        default_headers={"X-Default": SECRET},
        max_retries=0,
    )
    headers = {"Authorization": f"Bearer {SECRET}", "api-key": SECRET, "X-Custom": SECRET}
    if how == "refused":
        headers["x-fail"] = "1"
    kwargs = {"model": name, "extra_headers": headers}
    if how == "streamed":
        kwargs["stream"] = True

    async def call():
        result = CALLS[name](client, **kwargs)
        result = await result if is_async else result
        if how == "streamed":
            _ = [event async for event in result] if is_async else list(result)

    if how == "refused":
        with pytest.raises(BadRequestError):
            await call()
    else:
        await call()

    (span,) = span_exporter.get_finished_spans()
    assert "llm.headers" not in span.attributes
    assert SECRET not in span.to_json()
    if name != "responses":
        # Where the final slash goes depends on the openai version.
        assert span.attributes["gen_ai.openai.api_base"].rstrip("/") == f"http://{host}/v1"

    # The base URL is also the `server.address` of the metrics.
    metrics = reader.get_metrics_data()
    metrics = metrics.to_json() if metrics else ""
    assert SECRET not in metrics
    if name in ("chat", "embeddings") and how != "refused":
        assert f'"server.address": "http://{host}/v1' in metrics
