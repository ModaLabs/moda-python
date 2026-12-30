"""Which copy of a field is used, and which turn a latency belongs to."""

import copy
import json
from pathlib import Path

import pytest

from moda.vapi.parser import extract_turns, normalize_payload

PAYLOAD = json.loads((Path(__file__).parent / "end_of_call_report.json").read_text())["payload"]


@pytest.mark.parametrize("junk", ["junk", 7, True, {"junk": 1}, ["junk"], 10**400])
def test_a_wrong_type_in_the_call_does_not_hide_the_field_beside_it(junk):
    payload = copy.deepcopy(PAYLOAD)
    report = payload["message"]
    report.update(costs=[{"type": "voice", "cost": 1}], cost=2)
    report["call"].update(artifact={"messages": junk, "transfers": junk}, costs=junk, cost="junk")
    before = copy.deepcopy(payload)

    call = normalize_payload(payload)["call"]
    assert call["artifact"]["messages"] == report["artifact"]["messages"]
    assert call["artifact"]["transfers"] == report["artifact"]["transfers"]
    assert (call["costs"], call["cost"]) == (report["costs"], 2)
    assert payload == before


def test_a_wrong_type_beside_the_call_replaces_nothing():
    own = {"messages": [{"role": "user", "content": "Hi"}]}
    report = {"type": "end-of-call-report", "call": {"artifact": own, "cost": 0}, "artifact": {"messages": "junk"}}
    call = normalize_payload({"message": {**report, "cost": 5}})["call"]
    assert (call["artifact"], call["cost"]) == (own, 0)


def _timings(latencies):
    turns = [{"role": role, "content": "Hello"} for role in ("assistant", "user", "assistant")]
    artifact = {"messages": turns, "performanceMetrics": {"turnLatencies": latencies}}
    return [turn.get("timing") for turn in extract_turns(artifact)]


def test_older_latencies_belong_to_turns_and_documented_ones_to_replies():
    older = [{"totalLatency": 10}, {"totalLatency": 20}]
    assert _timings(older) == older
    assert _timings([{"turnLatency": 10}]) == [None, {"turnLatency": 10}]


def test_the_first_entry_that_names_a_turn_is_used():
    first, second = {"turnIndex": 1, "modelLatency": 5}, {"turnIndex": 1, "modelLatency": 6}
    assert _timings([{}, first, second]) == [None, first]
