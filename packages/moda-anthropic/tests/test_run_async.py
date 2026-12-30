import asyncio
from contextvars import ContextVar

import pytest
from opentelemetry.context import attach, detach, set_value
from opentelemetry.instrumentation.anthropic.utils import run_async, should_send_prompts

request_id = ContextVar("request_id", default=None)


@pytest.mark.parametrize("allowed", [True, False])
def test_run_async_in_a_running_loop_has_the_callers_context(monkeypatch, allowed):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    seen = []

    async def record():
        seen.append((request_id.get(), bool(should_send_prompts())))
        request_id.set("changed inside")

    async def request():
        request_id.set("r1")
        token = attach(set_value("override_enable_content_tracing", allowed))
        run_async(record())
        detach(token)
        return request_id.get()

    assert asyncio.run(request()) == "r1"
    assert seen == [("r1", allowed)]
