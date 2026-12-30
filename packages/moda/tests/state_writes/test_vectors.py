"""This SDK and the Node SDK must drop and keep the same data: see generate_vectors.ts."""

import json
import re
from pathlib import Path

import pytest

from moda import state

VECTORS = json.loads((Path(__file__).parent / "vectors.json").read_text())
CAMEL = {
    "userId": "user_id",
    "conversationId": "conversation_id",
    "traceId": "trace_id",
    "writeId": "write_id",
}


def expand(value):
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$repeat" in value:
        text, times = value["$repeat"]
        return text * times
    if "$nest" in value:
        depth, inner = value["$nest"]
        out = expand(inner)
        for _ in range(depth):
            out = {"child": out}
        return out
    return {key: expand(child) for key, child in value.items()}


@pytest.mark.parametrize("name,kept", VECTORS["fieldNames"], ids=lambda value: repr(value))
def test_field_names(name, kept):
    assert (name in state.redact_secrets({name: 1})) is kept


@pytest.mark.parametrize("case", VECTORS["writes"], ids=lambda case: case["name"])
def test_writes(case, ingest, make_writer, errors):
    options = {}
    given = case.get("options", {})
    if "stores" in given:
        options["stores"] = given["stores"]
    if "maxValueBytes" in given:
        options["max_value_bytes"] = given["maxValueBytes"]
    if "dropKeys" in given:
        options["drop_keys"] = given["dropKeys"] and re.compile(given["dropKeys"])
    write = expand(case["write"])
    writer = make_writer(**options)
    writer.record_state_write(**{CAMEL.get(name, name): value for name, value in write.items()})
    assert writer.flush(10)

    sent = [{**write, "sequence": 0}] if case["sent"] == "input" else [case["sent"]] if case["sent"] else []
    assert ingest.writes == sent
    assert bool(errors) is case["reported"]


@pytest.mark.parametrize("at,expected", VECTORS["times"])
def test_times(at, expected):
    if expected is None:
        with pytest.raises(state.StateWriteError, match="invalid `at`"):
            state._iso_time(at)
    else:
        assert state._iso_time(at) == expected


@pytest.mark.parametrize("endpoint,expected", VECTORS["endpoints"])
def test_endpoints(endpoint, expected, errors):
    writer = state.StateWriter(api_key="k", endpoint=endpoint, on_error=lambda error: errors.append(str(error)))
    assert writer._url == expected
    assert len(errors) == (0 if expected else 1)


@pytest.mark.parametrize("case", VECTORS["batches"], ids=lambda case: f"{case['count']}/{case.get('maxBatch')}")
def test_batches(case, ingest, make_writer, errors):
    options = {"max_batch": float(case["maxBatch"])} if "maxBatch" in case else {}
    writer = make_writer(flush_delay=60, **options)
    # All queued before the first request, as in the Node run.
    with writer._changed:
        for i in range(case["count"]):
            writer.record_state_write(store="s", op="upsert", key="k", value=i)
    assert writer.flush(20)
    assert [len(body["writes"]) for body in ingest.bodies] == case["sizes"]
    assert [write["sequence"] for write in ingest.writes] == list(range(case["count"]))
    assert not errors
