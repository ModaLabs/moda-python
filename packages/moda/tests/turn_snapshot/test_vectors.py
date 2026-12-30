"""The Node SDK's answers, given by Python. See vectors/README.md."""

import json
from pathlib import Path

import pytest

from moda.turn_snapshot import canonical_json, sha256_hex, tool_schema_hash


def load(name):
    return json.loads((Path(__file__).parent / "vectors" / name).read_text(encoding="utf-8"))


def expand(value):
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$repeat" in value:
        text, count = value["$repeat"]
        return text * count
    if "$many" in value:
        count, template = value["$many"]
        text = json.dumps(expand(template))
        items = [json.loads(text.replace("#", str(index))) for index in range(count)]
        if all(isinstance(item, dict) and "$key" in item for item in items):
            return {item["$key"]: item["$value"] for item in items}
        return items
    return {key: expand(item) for key, item in value.items()}


@pytest.mark.parametrize("vector", load("canonical.json"), ids=lambda vector: vector["name"])
def test_canonical_json(vector):
    text = canonical_json(json.loads(vector["json"]))
    assert text == vector["canonical"]
    assert sha256_hex(text) == vector["sha256"]


@pytest.mark.parametrize("vector", load("tool-hashes.json"), ids=lambda vector: str(vector.get("description")))
def test_tool_schema_hash(vector):
    assert tool_schema_hash(vector.get("description"), vector.get("schema")) == vector["hash"]


@pytest.mark.parametrize("vector", load("snapshots.json"), ids=lambda vector: vector["name"])
def test_snapshot(vector, make, ingest, errors):
    given = expand(vector["input"])
    options = {"state_artifact_keys": given.get("stateArtifactKeys", ())}
    snapshots = make(given.get("harness", "agent"), commit=given.get("commit"), **options)
    conversation = given.get("conversationId", "conversation")
    for provider, name, tools in given.get("toolLists", ()):
        snapshots.record_tool_list(provider, name, tools)
    if "recall" in given:
        snapshots.record_recall(**given["recall"], conversation_id=conversation)
    snapshots.capture(
        given.get("turnId", "turn"),
        conversation_id=conversation,
        tools=given.get("tools"),
        state=given.get("state"),
        continuation=given.get("continuation", False),
        trace_id=given.get("traceId"),
        span_id=given.get("spanId"),
    )
    assert snapshots.flush(20)
    assert errors == []
    (body,) = ingest.snapshots
    body["occurredAt"] = "2026-01-01T00:00:00.000Z"
    state = body.get("state")
    assert {
        "tools": len(body["tools"]),
        "toolLists": len(body["toolLists"]),
        "state": None if state is None else sorted(state),
        "truncated": (state or {}).get("$truncated"),
    } == vector["summary"]
    if "body" in vector:
        assert body == vector["body"]
    assert sha256_hex(canonical_json(body)) == vector["sha256"]
    (sent,) = [raw for _, path, _, raw in ingest.requests if path == "/v1/turn-snapshots"]
    assert len(sent) == vector["bytes"]
    files = {sha256: len(data) for sha256, data in ingest.files}
    assert (len(files), sha256_hex(canonical_json(files))) == (vector["fileCount"], vector["filesSha256"])
