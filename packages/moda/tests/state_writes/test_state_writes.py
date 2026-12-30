import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import pydantic.v1
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from pydantic import BaseModel

import moda
from moda import state
from traceloop.sdk.decorators import workflow

ROW = {"store": "memories", "op": "upsert", "key": "m1"}


# ------------------------------------------------------------------------- the request


def test_a_batch_is_one_request_with_defaults_applied(ingest, make_writer, errors):
    writer = make_writer(endpoint=f"{ingest.url}/v1/traces", flush_delay=0.2)
    before = datetime.now(timezone.utc) - timedelta(milliseconds=1)
    writer.record_state_write(**ROW, value={"text": "likes tea"}, user_id="u1")
    writer.record_state_write({"store": "posts", "op": "delete", "key": "p1", "value": {"ignored": True}})
    assert writer.flush(10)
    ((path, headers, body),) = ingest.requests
    assert path == "/v1/state-writes"
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["Content-Type"] == "application/json"
    assert headers["User-Agent"].startswith("moda-ai-python")
    assert json.loads(body)["schema"] == "moda_state_writes.v1"
    memory, post = ingest.writes
    assert set(memory) == {"writeId", "store", "op", "key", "value", "userId", "at", "sequence"}
    assert set(post) == {"writeId", "store", "op", "key", "at", "sequence"}
    assert memory["writeId"].startswith("sw_") and memory["writeId"] != post["writeId"]
    assert [memory["sequence"], post["sequence"]] == [0, 1]
    assert before <= datetime.fromisoformat(memory["at"].replace("Z", "+00:00")) <= datetime.now(timezone.utc)
    assert not errors


def test_partial_rejection_is_reported_and_not_sent_again(ingest, make_writer):
    ingest.respond = lambda n: (
        202,
        json.dumps({"accepted": 1, "rejected": [{"index": i, "reason": "invalid_at"} for i in (0, 2)]}),
    )
    caught = []
    writer = make_writer(on_error=caught.append)
    for _ in range(3):
        writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert len(ingest.requests) == 1
    assert [(str(error), error.dropped) for error in caught] == [("Moda rejected state writes: invalid_at", 2)]


@pytest.mark.parametrize("status", [400, 401, 404, 413, 302, 307])
def test_a_refusal_is_reported_and_not_sent_again(ingest, make_writer, errors, status):
    ingest.respond = lambda n: status
    writer = make_writer()
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert [path for path, _, _ in ingest.requests] == ["/v1/state-writes"]
    assert errors == [f"Moda state writes were refused (HTTP {status})"]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_passing_failure_is_retried_with_the_same_bytes(ingest, make_writer, errors, status):
    ingest.respond = lambda n: status if n < 3 else 202
    writer = make_writer()
    writer.record_state_write(**ROW, value=1)
    writer.record_state_write(**ROW, value=2)
    assert writer.flush(10)
    bodies = [body for _, _, body in ingest.requests]
    assert len(bodies) == 3 and len(set(bodies)) == 1
    assert not errors


def test_a_lasting_failure_is_reported_and_later_writes_still_go(ingest, make_writer, errors):
    ingest.respond = lambda n: 503 if n <= 3 else 202
    writer = make_writer(max_batch=1)
    writer.record_state_write(**ROW, value=1)
    writer.record_state_write(**ROW, value=2)
    assert writer.flush(10)
    assert [write["value"] for write in ingest.writes] == [1, 1, 1, 2]
    assert errors == ["Moda state writes failed (HTTP 503)"]


def test_a_timeout_is_retried(ingest, make_writer, errors):
    def slow_once(n):
        if n == 1:
            time.sleep(0.5)
        return 202

    ingest.respond = slow_once
    writer = make_writer(timeout=0.2)
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert len({write["writeId"] for write in ingest.writes}) == 1
    assert len(ingest.requests) == 2
    assert not errors


def test_unreachable(make_writer, errors):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
    writer = make_writer(endpoint=f"http://127.0.0.1:{port}")
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert errors == ["Moda state writes failed (ConnectionRefusedError)"]


@pytest.mark.parametrize(
    "answer",
    [
        "<html>sign in</html>",
        "",
        "{}",
        "[]",
        '{"accepted": 1.9}',
        '{"accepted": "1"}',
        '{"accepted": -1}',
        '{"accepted": 0, "rejected": [{"index": 4, "reason": "r"}]}',
        '{"accepted": 0, "rejected": [{"index": 0.0, "reason": "r"}]}',
        '{"accepted": 0, "rejected": [{"index": false, "reason": "r"}]}',
        '{"accepted": 0, "rejected": [{"index": 0, "reason": "r"}, {"index": 0, "reason": "r"}]}',
    ],
)
def test_an_answer_that_is_not_modas(ingest, make_writer, errors, answer):
    ingest.respond = lambda n: (200, answer)
    writer = make_writer()
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert len(ingest.requests) == 1
    assert errors == ["Moda state writes got an answer that is not Moda's"]


@pytest.mark.parametrize("answer", ['{"accepted":0,"rejected":[]}', '{"accepted":2,"rejected":[]}'])
def test_an_answer_that_does_not_account_for_every_write_is_reported(ingest, make_writer, errors, answer):
    ingest.respond = lambda n: (202, answer)
    writer = make_writer()
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert errors == ["Moda's answer does not account for every state write"]


def test_flush_keeps_its_deadline_when_no_thread_can_start(ingest, make_writer, monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    def slow(n):
        time.sleep(1)
        return 202

    ingest.respond = slow
    writer = make_writer()
    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", refuse)
        writer.record_state_write(**ROW, value=1)
    monkeypatch.setattr(writer, "_start_thread", lambda: False)
    started = time.monotonic()
    writer.flush(0.1)
    assert time.monotonic() - started < 0.6


def test_requests_stay_under_the_body_limit(ingest, make_writer, errors):
    writer = make_writer(flush_delay=60)
    with writer._changed:
        for i in range(20):
            writer.record_state_write(store="s", op="upsert", key=str(i), value="é" * 30_000)
    assert writer.flush(10)
    assert len(ingest.requests) == 3
    assert max(len(body) for _, _, body in ingest.requests) <= 480 * 1024
    assert [write["key"] for write in ingest.writes] == [str(i) for i in range(20)]
    assert not errors


def test_a_full_queue_drops_the_new_write(ingest, make_writer, errors, monkeypatch):
    monkeypatch.setattr(state, "_MAX_QUEUED_WRITES", 2)
    writer = make_writer(flush_delay=60)
    for i in range(3):
        writer.record_state_write(**ROW, value=i)
    monkeypatch.setattr(state, "_MAX_QUEUED_WRITES", 5000)
    monkeypatch.setattr(state, "_MAX_QUEUED_BYTES", 500)
    writer.record_state_write(**ROW, value="x" * 500)
    assert writer.flush(10)
    assert [write["value"] for write in ingest.writes] == [0, 1]
    assert errors == ["Moda state write queue is full; dropped"] * 2


# ------------------------------------------------------------------ what leaves the app


def test_the_write_is_copied_when_reported(ingest, make_writer):
    writer = make_writer(flush_delay=60)
    row = {"text": "before", "tags": ["a"]}
    writer.record_state_write(**ROW, value=row)
    row["text"] = "after"
    row["tags"].append("b")
    writer.flush()
    assert ingest.writes[0]["value"] == {"text": "before", "tags": ["a"]}


def test_python_values_become_json_and_are_filtered(ingest, make_writer, errors):
    class Color(Enum):
        RED = "red"

    class Model(BaseModel):
        name: str
        api_key: str
        when: date

    @dataclasses.dataclass
    class Row:
        password: str
        inner: Model

    class Login(NamedTuple):
        user: str
        password: str

    class OldModel(pydantic.v1.BaseModel):
        name: str
        secret: str

    class Array:
        def tolist(self):
            return [1.5, 2.5]

    some_id = uuid.uuid4()
    writer = make_writer()
    writer.record_state_write(
        **ROW,
        value={
            "row": Row("p", Model(name="n", api_key="k", when=date(2026, 11, 13))),
            "at": datetime(2026, 11, 13, 10, tzinfo=timezone.utc),
            "id": some_id,
            "price": Decimal("1.10"),
            "path": PurePosixPath("/a/b"),
            "color": Color.RED,
            "login": Login("u", "p"),
            "old": OldModel(name="n", secret="s"),
            "tuple": (1, float("nan"), float("inf")),
            "set": {7},
            "array": Array(),
            "snowflake": 1234567890123456789,
            1: "int key",
            None: "null key",
            Color.RED: "enum key",
        },
    )
    assert writer.flush(10)
    assert not errors
    assert ingest.writes[0]["value"] == {
        "row": {"inner": {"name": "n", "when": "2026-11-13"}},
        "at": "2026-11-13T10:00:00+00:00",
        "id": str(some_id),
        "price": "1.10",
        "path": "/a/b",
        "color": "red",
        "login": {"user": "u"},
        "old": {"name": "n"},
        "tuple": [1, None, None],
        "set": [7],
        "array": [1.5, 2.5],
        "snowflake": "1234567890123456789",
        "1": "int key",
        "null": "null key",
        "red": "enum key",
    }


@pytest.mark.parametrize(
    "at,expected",
    [
        (datetime(2026, 11, 13, 10, tzinfo=timezone(timedelta(hours=2))), "2026-11-13T08:00:00.000Z"),
        (1794564000, "2026-11-13T10:00:00.000Z"),  # time.time() seconds
        (1794564000.5, "2026-11-13T10:00:00.500Z"),
        (1794564000500, "2026-11-13T10:00:00.500Z"),
    ],
)
def test_at(at, expected):
    assert state._iso_time(at) == expected


def test_a_time_without_a_zone_is_local():
    local = datetime(2026, 11, 13, 10)
    expected = local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    assert state._iso_time(local) == state._iso_time("2026-11-13T10:00:00") == expected


@pytest.mark.parametrize("at", [True, float("nan"), float("inf"), 1e300, [], "2026-02-30"])
def test_invalid_at(at):
    with pytest.raises(state.StateWriteError):
        state._iso_time(at)


def test_sizes_count_numbers_as_moda_does(ingest, make_writer, errors):
    writer = make_writer()
    writer.record_state_write(**ROW, value=[1e20] * 4000)
    writer.record_state_write(**ROW, value=[1e20, 2.0, 1.5, 1e21, -0.0])
    assert writer.flush(10)
    assert errors == ["Moda state write to memories is over the 65536-byte limit; dropped"]
    assert b"[100000000000000000000,2,1.5,1e+21,0]" in ingest.requests[0][2]


def test_the_redact_hook_changes_and_drops_writes(ingest, make_writer, errors):
    row = {"text": "call 555", "nested": {"ssn": "1"}}

    def redact(write):
        if write["key"] == "skip":
            return None
        if write["key"] == "skip too":
            return False
        write["value"]["nested"].pop("ssn")
        write["value"]["added_token"] = "t"  # filtered after the hook
        return {**write, "user_id": "hashed"}

    writer = make_writer(redact=redact, stores=["memories"])
    writer.record_state_write(**ROW, value=row, user_id="u1")
    writer.record_state_write(store="memories", op="upsert", key="skip", value=row)
    writer.record_state_write(store="memories", op="upsert", key="skip too", value=row)
    writer.record_state_write(store="other", op="upsert", key="k", value=row)
    assert writer.flush(10)
    (sent,) = ingest.writes
    assert sent["value"] == {"text": "call 555", "nested": {}}
    assert sent["userId"] == "hashed"
    assert row == {"text": "call 555", "nested": {"ssn": "1"}}, "the app's own row must not change"
    assert not errors


async def _async_hook(write):
    return write


def _failing_hook(write):
    raise KeyError(write["value"])


@pytest.mark.filterwarnings("ignore:coroutine")
@pytest.mark.parametrize("hook", [_failing_hook, lambda w: True, lambda w: "text", lambda w: {}, _async_hook])
def test_a_broken_redact_hook_sends_nothing(ingest, make_writer, errors, hook):
    writer = make_writer(redact=hook)
    writer.record_state_write(**ROW, value="PRIVATE")
    assert writer.flush(10)
    assert not ingest.requests
    assert len(errors) == 1 and "PRIVATE" not in errors[0]


def test_a_value_the_hook_cannot_get_a_copy_of_is_not_sent(ingest, make_writer, errors):
    writer = make_writer(redact=lambda write: write)
    writer.record_state_write(**ROW, value={"lock": threading.Lock()})
    assert writer.flush(10)
    assert not ingest.requests and len(errors) == 1


def test_the_default_log_never_repeats_content(make_writer, caplog):
    class Leaky(BaseModel):
        def model_dump(self, **kwargs):
            raise ValueError("PRIVATE")

    writer = make_writer(on_error=None)
    with caplog.at_level(logging.DEBUG, logger="moda.state"):
        for _ in range(3):
            writer.record_state_write(**ROW, value=Leaky())
        writer.record_state_write(**ROW, value={"PRIVATE": object()})
        writer.record_state_write(**ROW, value="PRIVATE" * 20_000)
        make_writer(on_error=None, api_key="PRIVATE\nkey").record_state_write(**ROW, value=1)
        state.flush_state_writes()
    assert len(caplog.records) == 6 and "PRIVATE" not in caplog.text
    assert [record.levelname for record in caplog.records[:3]] == ["WARNING", "DEBUG", "DEBUG"]


# ----------------------------------------------------------------------- never raises


def test_reporting_never_raises(ingest, make_writer):
    cyclic = {}
    cyclic["self"] = [cyclic, cyclic]
    seen = []

    def on_error(error):
        seen.append(str(error))
        raise RuntimeError("handler")

    writer = make_writer(on_error=on_error)
    bad = [
        {},
        {"store": "s"},
        {**ROW, "value": cyclic},
        {**ROW, "value": object()},
        {**ROW, "value": {(1, 2): "x"}},
        {**ROW, "op": ["upsert"]},
        {**ROW, "value": 1, "userId": "u1"},  # a Node name: ignoring it would store shared state
        {**ROW, "value": 1, "user_id": 5},
        {**ROW, "value": 1, "at": "yesterday"},
        "text",
        5,
    ]
    started = time.monotonic()
    for write in bad:
        writer.record_state_write(write)
    assert time.monotonic() - started < 2
    writer.record_state_write(None)
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert len(seen) == len(bad) + 1
    assert [write["value"] for write in ingest.writes] == [1]


def test_reporting_does_not_wait_for_the_server(ingest, make_writer):
    release = threading.Event()
    ingest.respond = lambda n: release.wait(10) and 202
    writer = make_writer(max_batch=1)
    started = time.monotonic()
    for i in range(100):
        writer.record_state_write(**ROW, value=i)
    assert time.monotonic() - started < 0.5
    assert writer.flush(0.05) is False
    release.set()
    assert writer.flush(10)
    assert [write["value"] for write in ingest.writes] == list(range(100))


def test_flush_from_on_error_does_not_deadlock(ingest, make_writer):
    ingest.respond = lambda n: 400
    answers = []
    writer = make_writer(on_error=lambda error: answers.append(writer.flush(5)))
    writer.record_state_write(**ROW, value=1)
    started = time.monotonic()
    assert writer.flush(10)
    assert answers == [False] and time.monotonic() - started < 2


def test_the_sender_survives_an_on_error_that_exits(ingest, make_writer):
    ingest.respond = lambda n: 400 if n == 1 else 202
    writer = make_writer(on_error=lambda error: sys.exit(1), max_batch=1)
    writer.record_state_write(**ROW, value=1)
    writer.record_state_write(**ROW, value=2)
    assert writer.flush(10)
    writer.record_state_write(**ROW, value=3)
    assert writer.flush(10)
    assert [write["value"] for write in ingest.writes] == [1, 2, 3]


# ------------------------------------------------------------------- threads and asyncio


def test_threads(ingest, make_writer, errors):
    writer = make_writer(flush_delay=0)

    def work(name):
        for i in range(200):
            writer.record_state_write(store="s", op="upsert", key=name, value=i)

    threads = [threading.Thread(target=work, args=(f"t{n}",)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert writer.flush(10)
    assert not errors
    assert [write["sequence"] for write in ingest.writes] == list(range(1600))
    assert len({write["writeId"] for write in ingest.writes}) == 1600
    for n in range(8):
        assert [write["value"] for write in ingest.writes if write["key"] == f"t{n}"] == list(range(200))


def test_asyncio(ingest, make_writer):
    def slow(n):
        time.sleep(0.2)
        return 202

    ingest.respond = slow
    writer = make_writer()

    async def main():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker = asyncio.create_task(tick())

        async def work(i):
            writer.record_state_write(**ROW, value=i)

        await asyncio.gather(*(work(i) for i in range(20)))
        assert await writer.flush_async()
        assert await state.flush_state_writes_async()
        ticker.cancel()
        return ticks

    assert asyncio.run(main()) > 5, "the event loop must keep running during a flush"
    assert sorted(write["value"] for write in ingest.writes) == list(range(20))


def test_the_sending_thread_ends_when_idle_and_starts_again(ingest, make_writer, monkeypatch):
    monkeypatch.setattr(state, "_IDLE_SECONDS", 0.05)
    writer = make_writer()
    for value in (1, 2):
        writer.record_state_write(**ROW, value=value)
        thread = writer._thread
        assert writer.flush(10)
        thread.join(2)
        assert not thread.is_alive() and writer._thread is None
    assert [write["value"] for write in ingest.writes] == [1, 2]


def test_no_write_is_stranded_as_the_thread_ends(ingest, make_writer, monkeypatch):
    monkeypatch.setattr(state, "_IDLE_SECONDS", 0.0005)
    writer = make_writer(flush_delay=0)
    for i in range(300):
        writer.record_state_write(**ROW, value=i)
        time.sleep(0.0015)
    deadline = time.monotonic() + 5
    while len(ingest.writes) < 300 and time.monotonic() < deadline:
        time.sleep(0.02)  # no flush: it would start the thread again
    assert [write["value"] for write in ingest.writes] == list(range(300))


# ------------------------------------------------------------- moda.init, flush and exit


def test_the_process_writer_and_moda_flush(ingest):
    moda.record_state_write(**ROW, value="before configuring")
    writer = moda.configure_state_writes(api_key="k", endpoint=ingest.url, flush_delay=60)
    other = state.StateWriter(api_key="k", endpoint=ingest.url, flush_delay=60)
    moda.record_state_write(**ROW, value="module")
    moda.record_state_write({**ROW, "value": "dict"})
    other.record_state_write(**ROW, value="other writer")
    moda.configure_state_writes(api_key="k", endpoint=ingest.url)
    moda.flush()
    assert sorted(write["value"] for write in ingest.writes) == ["dict", "module", "other writer"]
    assert writer.flush(0)
    state.disable_state_writes()
    moda.record_state_write(**ROW, value="after disabling")
    moda.flush()
    assert len(ingest.writes) == 3


SPAN = {"moda.user_id": "span user", "moda.conversation_id": "span conversation"}


@pytest.fixture
def in_span():
    """Runs code in a span, whose exporter keeps it in memory."""

    @contextlib.contextmanager
    def start(attributes=None, sampler=None):
        provider = TracerProvider(sampler=sampler)
        provider.add_span_processor(SimpleSpanProcessor(start.exporter))
        with provider.get_tracer("app").start_as_current_span("turn", attributes=attributes) as span:
            yield span

    start.exporter = InMemorySpanExporter()
    return start


@pytest.mark.parametrize(
    "write_ids", [{}, {"user_id": None, "conversation_id": None}, {"user_id": ""}, {"shared": False}]
)
@pytest.mark.parametrize(
    "attributes,ambient,user,conversation",
    [
        (SPAN, ("ambient user", "ambient conversation"), "span user", "span conversation"),
        ({"moda.user_id": "span user"}, ("ambient user", "ambient conversation"), "span user", "ambient conversation"),
        ({}, ("ambient user", "ambient conversation"), "ambient user", "ambient conversation"),
        (None, ("ambient user", "ambient conversation"), "ambient user", "ambient conversation"),
        (SPAN, (None, None), "span user", "span conversation"),
        ({}, (None, None), None, None),
    ],
)
def test_a_write_takes_the_ids_of_its_span_then_modas(
    ingest, make_writer, in_span, write_ids, attributes, ambient, user, conversation
):
    moda.user_id, moda.conversation_id = ambient
    writer = make_writer()
    with in_span(attributes) if attributes is not None else contextlib.nullcontext():
        writer.record_state_write(**ROW, value=1, **write_ids)
    assert writer.flush(10)
    (write,) = ingest.writes
    # Ingest takes an empty ID for none.
    assert (write.get("userId") or None, write.get("conversationId")) == (user, conversation)
    assert "shared" not in write


def test_ids_on_the_write_come_first(ingest, make_writer, in_span):
    moda.user_id, moda.conversation_id = "ambient user", "ambient conversation"
    writer = make_writer()
    with in_span(SPAN):
        writer.record_state_write(**ROW, value=1, user_id="own", conversation_id="own", trace_id="own")
    assert writer.flush(10)
    assert [ingest.writes[0][name] for name in ("userId", "conversationId", "traceId")] == ["own"] * 3


def test_a_write_of_another_turn_does_not_take_the_current_user(ingest, make_writer, errors, in_span):
    writer = make_writer()
    other = {**ROW, "value": 1, "trace_id": "ab" * 16}
    with in_span(SPAN):
        writer.record_state_write(other)
        writer.record_state_write(other, user_id="u1")
        writer.record_state_write(other, shared=True)
    with in_span():
        writer.record_state_write(other)
    writer.record_state_write(other)
    moda.user_id, moda.conversation_id = "ambient user", "ambient conversation"
    writer.record_state_write(other)
    writer.record_state_write(other, user_id="u1")
    assert writer.flush(10)
    assert errors == ["Moda state write names another trace, but no user: pass user_id or shared=True; dropped"] * 4
    assert [write.get("userId") for write in ingest.writes] == ["u1", None, "u1"]
    assert not any("conversationId" in write for write in ingest.writes)


@pytest.mark.parametrize("spell", [int, str, str.upper])
def test_a_write_may_name_the_current_trace(ingest, make_writer, in_span, spell):
    writer = make_writer()
    with in_span(SPAN) as span:
        trace_id = span.get_span_context().trace_id
        named = trace_id if spell is int else spell(trace.format_trace_id(trace_id))
        writer.record_state_write(**ROW, value=1, trace_id=named)
    assert writer.flush(10)
    assert ingest.writes[0]["userId"] == "span user"


def test_the_redact_hook_sees_the_ids_that_moda_fills_in(ingest, make_writer, errors, in_span):
    def redact(write):
        assert write["user_id"] == "span user" and write["conversation_id"] == "span conversation"
        user = {"hash": "hashed", "remove": None, "share": None}[write["key"]]
        return {**write, "user_id": user, "conversation_id": None, "shared": write["key"] == "share"}

    writer = make_writer(redact=redact)
    with in_span(SPAN):
        for key in ("hash", "remove", "share"):
            writer.record_state_write(store="memories", op="upsert", key=key, value=1)
    assert writer.flush(10)
    assert [(write["key"], write.get("userId")) for write in ingest.writes] == [("hash", "hashed"), ("share", None)]
    assert not any("conversationId" in write for write in ingest.writes)
    assert errors == ["Moda state write lost its user in the redact hook: set shared=True; dropped"]


def test_a_store_that_the_hook_sets_must_be_allowed_too(ingest, make_writer):
    writer = make_writer(stores=["memories"], redact=lambda write: {**write, "store": "excluded"})
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert not ingest.requests


def test_a_shared_write_takes_no_user_and_keeps_the_rest(ingest, make_writer, in_span):
    moda.user_id = "ambient user"
    writer = make_writer()
    with in_span(SPAN) as span:
        writer.record_state_write(**ROW, value=1, shared=True)
        writer.record_state_write(**ROW, value=1, shared=True, user_id=None)
    assert writer.flush(10)
    trace_id = trace.format_trace_id(span.get_span_context().trace_id)
    for write in ingest.writes:
        assert "userId" not in write and "shared" not in write
        assert (write["conversationId"], write["traceId"]) == ("span conversation", trace_id)
    assert len(ingest.writes) == 2


@pytest.mark.parametrize(
    "ids,error",
    [
        ({"shared": True, "user_id": "u1"}, "Moda state write is `shared` but names a user; dropped"),
        ({"shared": "no"}, "Moda state write has a `shared` that is not True or False; dropped"),
        ({"user_id": 42}, "Moda state write has a userId that is not text; dropped"),
        ({"user_id": 0}, "Moda state write has a userId that is not text; dropped"),
        ({"user_id": False}, "Moda state write has a userId that is not text; dropped"),
    ],
)
def test_a_write_with_an_unclear_owner_is_dropped(ingest, make_writer, errors, ids, error):
    writer = make_writer()
    writer.record_state_write(**ROW, value=1, **ids)
    assert writer.flush(10)
    assert errors == [error] and not ingest.requests


@pytest.mark.parametrize("user", [42, 0])
@pytest.mark.parametrize("on_span", [True, False])
def test_a_user_that_cannot_be_sent_never_makes_a_write_shared(ingest, make_writer, errors, in_span, on_span, user):
    writer = make_writer()
    moda.user_id = "ambient user" if on_span else user
    with in_span({"moda.user_id": user} if on_span else {}):
        writer.record_state_write(**ROW, value=1)
        writer.record_state_write(**ROW, value=1, shared=True)
    assert writer.flush(10)
    assert errors == ["Moda state write has a userId that is not text; dropped"]
    assert len(ingest.writes) == 1


@pytest.mark.parametrize("conversation,kept", [(42, False), ("😀" * 256, True), ("😀" * 257, False)])
def test_a_conversation_that_cannot_be_sent_does_not_cost_the_write(ingest, make_writer, conversation, kept):
    moda.conversation_id = conversation
    writer = make_writer()
    writer.record_state_write(**ROW, value=1)
    assert writer.flush(10)
    assert ingest.writes[0].get("conversationId") == (conversation if kept else None)


def test_a_write_has_the_trace_of_its_span_and_leaves_the_span_alone(ingest, make_writer, in_span):
    writer = make_writer()
    with in_span(SPAN) as span:
        writer.record_state_write(**{**ROW, "key": "recorded"}, value="PRIVATE")
        writer.record_state_write(**{**ROW, "key": "integer"}, value=1, trace_id=span.get_span_context().trace_id)
        span.end()
        writer.record_state_write(**{**ROW, "key": "ended"}, value=1)
    with in_span(SPAN, sampler=ALWAYS_OFF) as unsampled:
        writer.record_state_write(**{**ROW, "key": "unsampled"}, value=1)
    writer.record_state_write(**{**ROW, "key": "outside"}, value=1)
    assert writer.flush(10)
    first, second = (trace.format_trace_id(s.get_span_context().trace_id) for s in (span, unsampled))
    assert [(w["key"], w.get("traceId"), w.get("userId")) for w in ingest.writes] == [
        ("recorded", first, "span user"),
        ("integer", first, "span user"),
        ("ended", first, "span user"),
        ("unsampled", second, None),
        ("outside", None, None),
    ]
    (exported,) = in_span.exporter.get_finished_spans()
    assert not exported.events and dict(exported.attributes) == SPAN


def test_a_user_set_inside_a_workflow_owns_its_writes(ingest, make_writer):
    """The span of the workflow began before the user was set, so it does not have it."""
    writer = make_writer()

    @workflow(name="turn")
    def turn():
        moda.user_id = "u1"
        writer.record_state_write(**ROW, value=1)
        with TracerProvider().get_tracer("app").start_as_current_span("a step of the app"):
            writer.record_state_write(**ROW, value=1)

    turn()
    assert writer.flush(10)
    assert [write["userId"] for write in ingest.writes] == ["u1", "u1"]


def test_settings_come_from_init_then_the_environment(monkeypatch, errors):
    def resolved(**options):
        writer = state.StateWriter(on_error=lambda error: errors.append(str(error)), **options)
        return writer._authorization.removeprefix("Bearer "), writer._url

    default = "https://moda-ingest.modas.workers.dev/v1/state-writes"
    assert resolved() == ("", None)
    assert errors == ["Moda state writes need an API key: give one to moda.init first, or pass api_key"]
    monkeypatch.setenv("MODA_API_KEY", "env-key")
    assert resolved() == ("env-key", default)
    state._use_init_settings("init-key", "https://proxy.example/moda/v1/traces", True)
    assert resolved() == ("init-key", "https://proxy.example/moda/v1/state-writes")
    assert resolved(api_key=" own ", endpoint="https://own.example") == ("own", "https://own.example/v1/state-writes")
    monkeypatch.setenv("MODA_BASE_URL", "https://env.example/")
    monkeypatch.setenv("MODA_API_KEY", "later-key")
    # Traces still go where they went at init, so the key does too.
    assert resolved() == ("init-key", "https://proxy.example/moda/v1/state-writes")
    state._use_init_settings(None, "https://proxy.example", True)
    assert resolved() == ("later-key", "https://env.example/v1/state-writes")
    state._use_init_settings("init-key", None, True)
    assert resolved() == ("init-key", "https://env.example/v1/state-writes")
    monkeypatch.setenv("MODA_BASE_URL", "grpcs://trace.example")
    state._use_init_settings("init-key", None, True)
    assert resolved(endpoint="https://own.example") == ("init-key", "https://own.example/v1/state-writes")
    monkeypatch.delenv("MODA_BASE_URL")
    state._use_init_settings("init-key", None, False)
    assert resolved() == ("", None)
    assert resolved(api_key="own")[0] == "own"
    assert len(errors) == 1


def test_a_key_set_after_init_does_not_go_to_its_endpoint(monkeypatch, errors):
    state._use_init_settings(None, "https://first.example", True)
    monkeypatch.setenv("MODA_API_KEY", "later-key")
    monkeypatch.setenv("MODA_BASE_URL", "https://later.example")
    writer = state.StateWriter(on_error=lambda error: errors.append(str(error)))
    assert writer._url is None
    assert errors == ["Moda state writes need an API key: give one to moda.init first, or pass api_key"]


def test_a_second_init_does_not_move_state_away_from_the_traces():
    """moda.init keeps its first exporter for the life of the process. In a new process, for a first init."""
    script = """
import moda
from moda import state
from traceloop.sdk.tracing.tracing import TracerWrapper

def init(name, **options):
    moda.init(name, endpoint=f"http://127.0.0.1:9/{name}", experiments=False, disable_batch=True, **options)
    writer = state.StateWriter()
    return writer._url and (writer._authorization, writer._url)

assert init("off", enabled=False) is None
a = ("Bearer a", "http://127.0.0.1:9/a/v1/state-writes")
assert init("a") == a
assert init("b") == a
assert TracerWrapper.instance._TracerWrapper__spans_processor.span_exporter._endpoint.endswith("/a/v1/traces")
assert init("off", enabled=False) is None
assert init("b") == a
print("ok")
"""
    environment = {**os.environ, "TRACELOOP_METRICS_ENABLED": "false"}
    result = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True, timeout=60)
    assert result.stdout.endswith("ok\n"), result.stderr


def test_headers_given_to_init_replace_its_key(ingest):
    # Of names that differ in case, the exporter's HTTP client sends the last.
    headers = {"Authorization": "Bearer first", "authorization": "Bearer header-key"}
    state._use_init_settings("init-key", ingest.url, True, headers)
    state.StateWriter().record_state_write(**ROW, value=1)
    state.StateWriter(api_key="own").record_state_write(**ROW, value=1)
    assert state.flush_state_writes(10)
    assert {sent["Authorization"] for _, sent, _ in ingest.requests} == {"Bearer header-key", "Bearer own"}


def test_turning_moda_off_stops_the_retries(ingest, monkeypatch):
    def refuse_and_turn_off(n):
        monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
        return 503

    ingest.respond = refuse_and_turn_off
    state._use_init_settings("init-key", ingest.url, True)
    state.StateWriter().record_state_write(**ROW, value=1)
    assert state.flush_state_writes(10)
    assert len(ingest.requests) == 1


@pytest.mark.parametrize("switch", ["init", "environment"])
def test_turning_moda_off_stops_writers_made_before(ingest, monkeypatch, switch):
    state._use_init_settings("init-key", ingest.url, True)
    follows, own = state.StateWriter(flush_delay=60), state.StateWriter(api_key="own")
    follows.record_state_write(**ROW, value="waiting when turned off")
    if switch == "init":
        state._use_init_settings("init-key", ingest.url, False)
    else:
        monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    follows.record_state_write(**ROW, value="off")
    own.record_state_write(**ROW, value="own key")
    assert state.flush_state_writes(10)
    assert [write["value"] for write in ingest.writes] == ["own key"]


def run_script(script, ingest, **env):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env={**os.environ, "MODA_API_KEY": "k", "MODA_BASE_URL": ingest.url, **env},
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_writes_are_sent_at_exit(ingest):
    result = run_script(
        """
        import atexit
        import moda
        moda.configure_state_writes(flush_delay=60)
        # Newer Pythons start no thread from here on.
        atexit.register(lambda: moda.record_state_write(store="s", op="upsert", key="k", value="exit handler"))
        """,
        ingest,
    )
    assert result.returncode == 0, result.stderr
    assert [write["value"] for write in ingest.writes] == ["exit handler"]


def test_exit_does_not_hang_on_a_silent_server(ingest):
    release = threading.Event()
    ingest.respond = lambda n: release.wait(30) and 202
    started = time.monotonic()
    result = run_script(
        """
        import moda, moda.state
        moda.state._EXIT_TIMEOUT = 0.5
        moda.configure_state_writes()
        moda.record_state_write(store="s", op="upsert", key="k", value=1)
        """,
        ingest,
    )
    release.set()
    assert result.returncode == 0 and time.monotonic() - started < 20
    assert "still waiting to be sent" in result.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_fork(ingest):
    result = run_script(
        """
        import os
        import moda
        moda.configure_state_writes(flush_delay=60)
        moda.record_state_write(store="s", op="upsert", key="k", value="parent")
        child = os.fork()
        if child == 0:
            moda.record_state_write(store="s", op="upsert", key="k", value="child")
            moda.flush()
            os._exit(0)
        os.waitpid(child, 0)
        """,
        ingest,
    )
    assert result.returncode == 0, result.stderr
    assert sorted(write["value"] for write in ingest.writes) == ["child", "parent"]


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_a_signal_handler_may_report_a_write(ingest, make_writer):
    writer = make_writer()
    previous = signal.signal(signal.SIGALRM, lambda *args: writer.record_state_write(**ROW, value="signal"))
    try:
        with writer._changed:
            signal.raise_signal(signal.SIGALRM)
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert writer.flush(10)
    assert [write["value"] for write in ingest.writes] == ["signal"]
