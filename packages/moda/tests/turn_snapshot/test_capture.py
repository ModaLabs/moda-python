"""What a snapshot holds, and that capturing one never disturbs the app."""

import asyncio
import copy
import dataclasses
import datetime
import enum
import json
import threading
import time
import uuid
from decimal import Decimal

import pydantic
import pytest

import moda
from moda.turn_snapshot import _snapshots, _upload, canonical_json, sha256_hex, tool_schema_hash
from traceloop.sdk.tracing.tracing import TracerWrapper

SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def test_code_review_agent(ingest, monkeypatch):
    """The README example, after moda.init."""
    monkeypatch.setattr(TracerWrapper, "exports_to", (ingest.url, {"Authorization": "Bearer test-key"}))
    tools = [{"name": "read_file", "description": "Read a file", "input_schema": SCHEMA}]
    snapshots = moda.TurnSnapshots("code-review", commit="3e972a5")
    moda.conversation_id = "acme/web#42"
    snapshots.capture(
        "run-1",
        tools=tools,
        state={"review": {"repo": "acme/web", "pr": 42, "baseSha": "a" * 40, "headSha": "b" * 40}},
    )
    moda.flush()
    (body,) = ingest.snapshots
    occurred = datetime.datetime.fromisoformat(body.pop("occurredAt").replace("Z", "+00:00"))
    assert abs(datetime.datetime.now(datetime.timezone.utc) - occurred) < datetime.timedelta(seconds=30)
    assert body == {
        "schema": "moda_turn_snapshot.v1",
        "harness": "code-review",
        "conversationId": "acme/web#42",
        "turnId": "run-1",
        "continuation": False,
        "commit": "3e972a5",
        "tools": [
            {
                "name": "read_file",
                "schemaHash": tool_schema_hash("Read a file", SCHEMA),
                "source": "native",
                "offeredDirectly": True,
            }
        ],
        "toolLists": [],
        "state": {"review": {"repo": "acme/web", "pr": 42, "baseSha": "a" * 40, "headSha": "b" * 40}},
    }


def test_tool_definition_styles_hash_the_same(make, ingest, errors):
    class McpTool(pydantic.BaseModel):
        name: str
        description: str
        inputSchema: dict

    tools = [
        {"type": "function", "function": {"name": "chat", "description": "d", "parameters": SCHEMA, "strict": True}},
        {"type": "function", "name": "responses", "description": "d", "parameters": SCHEMA},
        {"name": "anthropic", "description": "d", "input_schema": SCHEMA, "cache_control": {"type": "ephemeral"}},
        McpTool(name="mcp", description="d", inputSchema=SCHEMA),
        {"type": "web_search_20250305", "name": "hosted"},
        {"type": "web_search"},
        {"type": "custom", "custom": {"name": "custom", "description": "d"}},
    ]
    before = copy.deepcopy(tools)
    snapshots = make(tool_source=lambda name: "mcp:files" if name == "mcp" else 1 / 0)
    snapshots.capture("t", conversation_id="c", tools=tools)
    assert snapshots.flush()
    assert errors == [] and tools == before
    sent = {tool["name"]: tool for tool in ingest.snapshots[0]["tools"]}
    assert list(sent) == ["chat", "responses", "anthropic", "mcp", "hosted", "web_search", "custom"]
    same = {sent[name]["schemaHash"] for name in ("chat", "responses", "anthropic", "mcp")}
    assert same == {tool_schema_hash("d", SCHEMA)}
    assert sent["hosted"]["schemaHash"] == tool_schema_hash("", {})
    assert sent["mcp"]["source"] == "mcp:files" and sent["chat"]["source"] == "native"


def test_unreadable_tools_are_reported_and_the_rest_sent(make, ingest, errors):
    def once():
        yield {"name": "x"}

    iterator = once()
    snapshots = make()
    snapshots.capture("a", conversation_id="c", tools=[{"description": "?"}, 7, {"name": "ok", "parameters": object()}])
    snapshots.capture("b", conversation_id="c", tools=iterator)
    assert snapshots.flush()
    assert next(iterator) == {"name": "x"}  # not used up
    sent = {body["turnId"]: [tool["name"] for tool in body["tools"]] for body in ingest.snapshots}
    assert sent == {"a": ["ok"], "b": []}
    assert len(errors) == 4


def test_state_accepts_ordinary_python_values(make, ingest, errors):
    class Plan(enum.Enum):
        TRIAL = "trial"

    @dataclasses.dataclass
    class Point:
        x: int
        at: datetime.date

    class Model(pydantic.BaseModel):
        name: str
        when: datetime.datetime

    when = datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc)
    state = {
        "plan": Plan.TRIAL,
        "point": Point(1, datetime.date(2026, 1, 2)),
        "model": Model(name="n", when=when),
        "when": when,
        "id": uuid.UUID(int=0),
        "cost": Decimal("1.10"),
        "seen": {"b", "a"},
        "pair": (1, 2.0),
        "nan": float("nan"),
        7: "number key",
    }
    snapshots = make()
    snapshots.capture("t", conversation_id="c", state=state)
    assert snapshots.flush()
    assert errors == []
    assert ingest.snapshots[0]["state"] == {
        "plan": "trial",
        "point": {"x": 1, "at": "2026-01-02"},
        "model": {"name": "n", "when": "2026-01-02T00:00:00Z"},
        "when": "2026-01-02T00:00:00+00:00",
        "id": "00000000-0000-0000-0000-000000000000",
        "cost": "1.10",
        "seen": ["a", "b"],
        "pair": [1, 2],
        "nan": None,
        "7": "number key",
    }


def test_bad_state_fields_are_marked_without_repeating_their_content(make, ingest, errors):
    class Leaky(pydantic.BaseModel):
        def model_dump(self, **kwargs):
            raise ValueError("secret-content")

    cycle = {}
    cycle["self"] = cycle
    deep = "leaf"
    for _ in range(300):
        deep = [deep]
    nested = "leaf"
    for _ in range(100):
        nested = [nested]
    snapshots = make()
    state = {"cycle": cycle, "deep": deep, "object": object(), "leaky": Leaky(), "nested": nested}
    state.update(big=2**60, ok=1)
    snapshots.capture("t", conversation_id="c", state=state)
    assert snapshots.flush()
    sent = ingest.snapshots[0]["state"]
    marker = {"$error": "unserializable"}
    assert {key: sent[key] for key in ("cycle", "deep", "object", "leaky", "ok")} == {
        "cycle": marker, "deep": marker, "object": marker, "leaky": marker, "ok": 1,
    }
    # Nested too deep for ingest's inline limit, but fine as a file.
    assert sent["nested"] == {"$artifact": {"sha256": sha256_hex(canonical_json(nested))}}
    assert len(errors) == 5
    assert any('"big"' in error and "2^53" in error for error in errors)
    assert "secret-content" not in "".join(errors)


def test_inputs_are_copied_before_capture_returns(make, ingest, errors):
    ingest.delay = 0.1
    tool = {"name": "t", "description": "before", "input_schema": copy.deepcopy(SCHEMA)}
    listed = [{"name": "listed", "inputSchema": {"type": "object"}}]
    state = {"review": {"files": ["a"]}}
    snapshots = make()
    snapshots.record_tool_list("mcp", "server", listed)
    snapshots.capture("t", conversation_id="c", tools=[tool], state=state)
    tool["description"] = "after"
    tool["input_schema"]["properties"].clear()
    listed[0]["name"] = "changed"
    state["review"]["files"].append("b")
    assert snapshots.flush()
    body = ingest.snapshots[0]
    assert body["tools"][0]["schemaHash"] == tool_schema_hash("before", SCHEMA)
    assert body["tools"][1]["name"] == "listed"
    assert body["state"] == {"review": {"files": ["a"]}}


def test_conversation_id_comes_from_the_current_context(make, ingest, errors):
    snapshots = make()

    async def turn(number):
        with moda.set_conversation_id(f"conversation-{number}"):
            snapshots.record_recall(f"query-{number}", ["m"], [0.5])
            await asyncio.sleep(0)
            snapshots.capture(f"turn-{number}")

    async def main():
        await asyncio.gather(*(asyncio.create_task(turn(number)) for number in range(20)))
        await asyncio.to_thread(moda.flush)

    asyncio.run(main())
    assert errors == []
    assert len(ingest.snapshots) == 20
    for body in ingest.snapshots:
        number = body["turnId"].rpartition("-")[2]
        assert body["conversationId"] == f"conversation-{number}"
        assert body["memory"] == {"query": f"query-{number}", "ids": ["m"], "scores": [0.5]}


def test_recall_goes_with_one_capture(make, ingest, errors):
    snapshots = make()
    snapshots.record_recall("q", ["a", "b"], [0.5], conversation_id="c")
    snapshots.record_recall("q", ["a"], [float("nan")], conversation_id="c")
    assert len(errors) == 2
    snapshots.record_recall("q", ["a"], [0.5], conversation_id="c")
    snapshots.capture("1", conversation_id="c")
    snapshots.capture("2", conversation_id="c")
    assert snapshots.flush()
    assert {body["turnId"]: "memory" in body for body in ingest.snapshots} == {"1": True, "2": False}


def test_unusable_calls_are_reported_and_never_raise(make, ingest, errors):
    snapshots = make()
    snapshots.capture("t")  # no conversation anywhere
    snapshots.capture("", conversation_id="c")
    snapshots.capture(None, conversation_id="c")
    snapshots.capture("t", conversation_id="c" * 513)
    snapshots.record_tool_list("", "x", [])
    snapshots.record_tool_list("mcp", "x", "tools")
    snapshots.record_recall("q", None, None, conversation_id="c")
    assert len(errors) == 7
    make("")
    make("agent", commit="c" * 65)
    assert len(errors) == 9
    assert snapshots.flush() and ingest.requests == []

    def broken(error):
        raise RuntimeError("callback")

    make(on_error=broken).capture("t")


def test_ids_can_be_numbers_and_uuids(make, ingest, errors):
    snapshots = make()
    snapshots.capture(7, conversation_id=uuid.UUID(int=1))
    assert snapshots.flush()
    assert ingest.snapshots[0]["turnId"] == "7"
    assert ingest.snapshots[0]["conversationId"] == "00000000-0000-0000-0000-000000000001"


def test_capture_does_not_wait_for_the_network(make, ingest, errors):
    ingest.delay = 1.0
    snapshots = make()
    started = time.perf_counter()
    for number in range(10):
        snapshots.capture(str(number), conversation_id="c", tools=[{"name": "t"}], state={"page": "x" * 20_000})
    assert time.perf_counter() - started < 0.5
    assert snapshots.flush(0.01) is False
    assert snapshots.flush(20) is True
    assert len(ingest.snapshots) == 10 and len(ingest.files) == 1


def test_captures_from_many_threads(make, ingest, errors):
    snapshots = make()
    snapshots.record_tool_list("mcp", "server", [{"name": "listed"}])

    def work(thread):
        for turn in range(20):
            snapshots.capture(f"{thread}-{turn}", conversation_id=str(thread), state={"page": "x" * 9000})

    threads = [threading.Thread(target=work, args=(number,)) for number in range(8)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    moda.flush()
    assert errors == []
    assert len({body["turnId"] for body in ingest.snapshots}) == len(ingest.snapshots) == 160
    assert len(ingest.files) == 2
    assert ingest.most_active <= _upload.WORKERS


def test_too_much_waiting_is_reported_not_stored(make, ingest, errors, monkeypatch):
    monkeypatch.setattr(_upload, "MAX_WAITING_BYTES", 1000)
    snapshots = make()
    snapshots.capture("t", conversation_id="c", state={"page": "x" * 2000})
    assert snapshots.flush() and ingest.requests == []
    assert "too much is waiting" in errors[0]


@pytest.mark.parametrize("off", ["env", "init"])
def test_nothing_is_sent_when_moda_is_disabled(make, ingest, errors, monkeypatch, off):
    if off == "env":
        monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    else:
        from traceloop.sdk.tracing.tracing import TracerWrapper

        monkeypatch.setattr(TracerWrapper, "_TracerWrapper__disabled", True)
    snapshots = make()
    snapshots.capture("t", conversation_id="c")
    assert snapshots.upload_media(b"x", "image/png") is None
    moda.flush()
    assert ingest.requests == [] and errors == []


def test_small_fields_stay_inline_when_references_would_not_fit(make, ingest, errors):
    flags = {f"flag_{number}": True for number in range(1000)}
    tools = [{"name": f"tool_{number}"} for number in range(500)]
    snapshots = make()
    snapshots.capture("t", conversation_id="c", tools=tools, state={**flags, "page": "x" * 5000})
    assert snapshots.flush() and errors == []
    (body,) = ingest.snapshots
    truncated = body["state"].pop("$truncated")
    assert body["state"].pop("page") == {"$artifact": {"sha256": sha256_hex(canonical_json("x" * 5000))}}
    assert body["state"] == flags
    assert truncated == {"tools": {"total": 500, "kept": len(body["tools"])}} and len(body["tools"]) > 200
    assert len(ingest.files) == 1  # nothing is uploaded for the attempt that did not fit


def test_tool_lists_left_out_are_not_uploaded(make, ingest, errors):
    snapshots = make()
    for number in range(_snapshots.MAX_TOOL_LISTS + 1):
        snapshots.record_tool_list("mcp", f"server-{number}", [{"name": f"tool-{number}"}])
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == []
    kept = {listed["sha256"] for listed in ingest.snapshots[0]["toolLists"]}
    assert len(kept) == 500 and {sha256 for sha256, _ in ingest.files} == kept


def test_tool_lists_dropped_for_size_are_not_uploaded(make, ingest, errors):
    snapshots = make()
    for number in range(400):
        snapshots.record_tool_list("mcp", f"{number}-" + "x" * 200, [{"name": f"tool-{number}"}])
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush() and errors == []
    kept = {listed["sha256"] for listed in ingest.snapshots[0]["toolLists"]}
    assert 0 < len(kept) < 400 and {sha256 for sha256, _ in ingest.files} == kept


def test_everything_a_waiting_snapshot_holds_counts(make, ingest, errors, monkeypatch):
    monkeypatch.setattr(_upload, "MAX_WAITING_BYTES", 4000)
    long = "x" * 5000
    snapshots = make(tool_source=lambda name: long if name == "sourced" else None)
    snapshots.capture("1", conversation_id="c", tools=[{"name": "t", "description": long}])
    snapshots.capture("2", conversation_id="c", tools=[{"name": long}])
    snapshots.capture("3", conversation_id="c", tools=[{"name": "sourced"}])
    snapshots.capture("4", conversation_id="c", state={long: 1})
    snapshots.record_recall(long, ["m"], [1], conversation_id="c")
    snapshots.capture("5", conversation_id="c")
    snapshots.record_recall("q", [long], [1], conversation_id="c")
    snapshots.capture("6", conversation_id="c")
    assert snapshots.flush() and ingest.requests == []
    assert len(errors) == 6 and all("too much is waiting" in error for error in errors)


def test_a_tool_list_counts_once_and_its_old_versions_too(make, ingest, errors, monkeypatch):
    monkeypatch.setattr(_upload, "MAX_WAITING_BYTES", 20_000)
    monkeypatch.setattr(_upload.Ingest, "upload", lambda *args: True)  # files have a limit of their own
    ingest.delay = 0.3
    snapshots = make()

    def listed(version):
        return [{"name": f"v{version}", "description": "x" * 6000}]

    snapshots.record_tool_list("mcp", "large", [{"name": "large", "description": "x" * 30_000}])
    for turn in range(5):
        snapshots.capture(f"large-{turn}", conversation_id="c")
    assert errors == []  # over the limit on its own, and shared by all five
    snapshots.record_tool_list("mcp", "large", listed(1))
    snapshots.capture("replaced", conversation_id="c")
    assert len(errors) == 1 and "too much is waiting" in errors[0]
    _upload.background.flush(10)
    assert _upload.background._shared == {} and _upload.background._bytes == 0
    snapshots.capture("later", conversation_id="c")
    assert len(errors) == 1
    snapshots.flush()


def test_the_names_of_replaced_tool_lists_count(make, ingest, errors, monkeypatch):
    monkeypatch.setattr(_upload, "MAX_WAITING_BYTES", 12_000)
    monkeypatch.setattr(_upload.Ingest, "upload", lambda *args: True)
    ingest.delay = 0.3
    for number in range(4):  # a recorder each, so no list is shared
        snapshots = make()
        snapshots.record_tool_list("mcp", f"{number}" + "x" * 5000, [])
        snapshots.capture(str(number), conversation_id="c")
    assert len(errors) == 2 and all("too much is waiting" in error for error in errors)
    snapshots.flush()


def test_a_tool_list_nested_too_deep_keeps_the_previous_one(make, ingest, errors):
    deep = {}
    for _ in range(250):
        deep = {"properties": deep}
    snapshots = make()
    snapshots.record_tool_list("mcp", "s", [{"name": "good"}])
    snapshots.record_tool_list("mcp", "s", [{"name": "bad", "inputSchema": deep}])
    snapshots.record_tool_list("mcp", "other", [{"name": "bad", "inputSchema": deep}])
    assert len(errors) == 2 and all("nested deeper than 200" in error for error in errors)
    snapshots.capture("1", conversation_id="c")
    snapshots.capture("2", conversation_id="c")
    assert snapshots.flush() and len(errors) == 2
    assert [[tool["name"] for tool in body["tools"]] for body in ingest.snapshots] == [["good"], ["good"]]


def test_limits_on_text_count_as_ingest_does(make, ingest, errors):
    fits, too_long = "\U0001f600" * 256, "\U0001f600" * 257
    make(fits, commit=fits[:32]).capture(fits, conversation_id=fits, trace_id=fits)
    assert _upload.flush() and errors == [] and len(ingest.snapshots) == 1
    make().capture("t", conversation_id=too_long)
    make(too_long)
    make(commit=fits[:33])
    assert len(errors) == 3


def test_names_in_errors_cannot_forge_a_log_line(make, ingest, errors):
    name = "user\r\n2026-01-01 ERROR\u2028approved"
    snapshots = make()
    deep = "leaf"
    for _ in range(300):
        deep = [deep]
    tools = [{"name": name, "parameters": object()}]
    for value in (object(), deep, 2**60):
        snapshots.capture("t", conversation_id="c", tools=tools, state={name: value})
    snapshots.flush()
    assert len(errors) == 6 and not any(set(error) & set("\r\n\u2028") for error in errors)
    assert name in ingest.snapshots[0]["state"]


def test_mcp_tool_lists_leave_out_unset_fields(make, ingest, errors):
    class McpTool(pydantic.BaseModel):
        name: str
        title: str | None = None
        inputSchema: dict

    snapshots = make()
    snapshots.record_tool_list("mcp", "s", [McpTool(name="a", inputSchema={"default": None, "type": "object"})])
    snapshots.capture("t", conversation_id="c")
    assert snapshots.flush()
    assert json.loads(ingest.files[0][1]) == [{"name": "a", "inputSchema": {"default": None, "type": "object"}}]


def test_state_that_is_not_a_dict_is_left_out(make, ingest, errors):
    snapshots = make()
    snapshots.capture("t", conversation_id="c", state=["x"])
    assert snapshots.flush()
    assert "state" not in ingest.snapshots[0] and len(errors) == 1


def test_limits_match_the_wire_format():
    assert _snapshots.MAX_SNAPSHOT_BYTES == 65536
    assert _snapshots.MAX_INLINE_STATE_FIELD_BYTES == 8192
