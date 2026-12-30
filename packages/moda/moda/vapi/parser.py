"""Parsing functions for extracting data from Vapi end-of-call reports.

The report comes from the network, so nothing here trusts its shape: a field
that is null, missing or of the wrong type is treated as absent.
"""

import json
import math
from typing import Any, Callable, Optional

from moda.vapi.types import (
    VapiAnalysis,
    VapiCallArtifact,
    VapiCost,
    VapiTransfer,
    VapiTurnLatency,
    ExtractedTurn,
    ExtractedToolCall,
    TimelineEntry,
)

# Vapi says "bot"; the OpenAI-style shape says "assistant".
_ASSISTANT_ROLES = ("assistant", "bot")
_TOOL_RESULT_ROLES = ("tool", "function", "tool_call_result")
_LATENCIES = (
    "modelLatency",
    "voiceLatency",
    "transcriberLatency",
    "endpointingLatency",
    "turnLatency",
    "totalLatency",
)
_TRANSFER_FIELDS = ("destination", "fromAssistant", "toAssistant", "mode", "status", "transcript")

# Fields Vapi puts beside `call` that belong to the call.
_CALL_FIELDS = ("startedAt", "endedAt", "endedReason", "cost", "costs")


def as_dict(value: Any) -> dict[str, Any]:
    """The value if it is a dict, else an empty one."""
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    """The value if it is a list, else an empty one."""
    return value if isinstance(value, list) else []


def as_number(value: Any) -> Optional[float]:
    """The value if it is a finite number that OpenTelemetry can send, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if -(2**63) <= value < 2**63 else None
    return value if isinstance(value, float) and math.isfinite(value) else None


def as_identifier(value: Any) -> Optional[str]:
    """A non-empty string, or a whole number written as one, else None."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value if isinstance(value, str) and value else None


def as_text(value: Any) -> str:
    """The text of a message: a string, or a list of OpenAI-style text parts."""
    if isinstance(value, str):
        return value
    parts = [part if isinstance(part, str) else as_dict(part).get("text") for part in as_list(value)]
    return "".join(part for part in parts if isinstance(part, str))


def as_json(value: Any) -> str:
    """A string as it is, anything else as JSON, and nothing for None."""
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, default=str)


# A list is only as good as its records: one that Moda can read nothing from must
# not hide a copy that it can.
def _messages(value: Any) -> list[Any]:
    # A tool message without a result says nothing on its own.
    found = [item for item in _normalize_messages({"messages": value}) if item["role"] != "tool" or item["content"]]
    artifact: Any = {"messages": found}
    return [entry for entry in extract_timeline(artifact) if entry["content"] or entry["kind"] == "tool_call"]


def _latencies(value: Any) -> list[Any]:
    return [item for item in as_list(value) if any(as_number(as_dict(item).get(key)) is not None for key in _LATENCIES)]


def _transfers(value: Any) -> list[Any]:
    return [item for item in as_list(value) if any(as_dict(item).get(key) for key in _TRANSFER_FIELDS)]


def _costs(value: Any) -> list[Any]:
    return [item for item in as_list(value) if extract_costs([item])]


# How the fields that can be in two places are read. Any other field is used as it is.
_READERS: dict[str, Callable[[Any], Any]] = {
    "messages": _messages,
    "messagesOpenAIFormatted": _messages,
    "turnLatencies": _latencies,
    "transfers": _transfers,
    "costs": _costs,
    "performanceMetrics": as_dict,
    "cost": as_number,
    "startedAt": as_identifier,
    "endedAt": as_identifier,
    "endedReason": as_identifier,
    "number": as_identifier,
    "summary": as_text,
    "transcript": as_text,
}


def _is_usable(key: str, value: Any) -> bool:
    return _READERS.get(key, lambda item: item)(value) not in (None, "", [], {})


def _with_defaults(first: Any, second: Any) -> dict[str, Any]:
    """`first`, with the fields it lacks (or has empty, or of a wrong type) taken from `second`."""
    merged = dict(as_dict(first))
    for key, value in as_dict(second).items():
        if key not in merged or (not _is_usable(key, merged[key]) and _is_usable(key, value)):
            merged[key] = value
    return merged


def normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Vapi webhook payload to one shape: `type`, and a `call` holding everything.

    Accepts Vapi's documented report (a `message` object with `artifact`,
    `analysis`, `customer` and costs beside `call`) and the older shape with all
    of them inside `call`. A field inside `call` wins over the one beside it.
    The payload itself is not changed.

    Args:
        payload: The raw webhook payload (either format).

    Returns:
        A normalized payload with top-level `type` and `call` keys.
    """
    payload = as_dict(payload)
    message = as_dict(payload.get("message"))
    # Wrapped in a `message` object, or already in the expected format (or unknown).
    report = message if message.get("type") else payload

    call = _with_defaults(report.get("call"), {key: report.get(key) for key in _CALL_FIELDS})
    customer = _with_defaults(call.get("customer"), report.get("customer"))
    artifact = _with_defaults(call.get("artifact"), report.get("artifact"))
    metrics = [as_dict(owner.get("artifact")).get("performanceMetrics") for owner in (call, report)]
    if any(as_dict(item) for item in metrics):
        artifact["performanceMetrics"] = _with_defaults(*metrics)
    analysis = _with_defaults(call.get("analysis"), report.get("analysis"))
    analysis = _with_defaults(analysis, {key: report.get(key) for key in ("summary", "structuredData")})

    # If the artifact has no messages, use its copy of them without times, or else
    # a transcript of {role, message} entries.
    if not _messages(artifact.get("messages")) and _messages(artifact.get("messagesOpenAIFormatted")):
        artifact["messages"] = artifact["messagesOpenAIFormatted"]
    if not _messages(artifact.get("messages")):
        transcript = [entry for entry in as_list(report.get("transcript")) if as_dict(entry).get("role")]
        if transcript:
            artifact["messages"] = [
                {**entry, "content": entry["message"] if "message" in entry else entry.get("content")}
                for entry in transcript
            ]

    # The report names where the call went even when it has no transfer records.
    destination = as_dict(report.get("destination")) or as_dict(call.get("destination"))
    if destination and not _transfers(artifact.get("transfers")):
        artifact["transfers"] = [{"destination": destination}]

    for key, value in (("customer", customer), ("artifact", artifact), ("analysis", analysis)):
        value = {name: item for name, item in value.items() if item is not None}
        if value:
            call[key] = value
        else:
            call.pop(key, None)

    return {
        "type": report.get("type", payload.get("type")),
        "call": {key: value for key, value in call.items() if value is not None},
    }


def extract_plain_transcript(artifact: Any) -> Optional[str]:
    """The transcript as one text, if the artifact has no messages that can be read."""
    if _messages(as_dict(artifact).get("messages")):
        return None
    return as_text(as_dict(artifact).get("transcript")) or None


def extract_analysis(call: dict[str, Any]) -> Optional[VapiAnalysis]:
    """Extract analysis data from a call object.

    Args:
        call: The Vapi call data.

    Returns:
        Analysis data if present, None otherwise.
    """
    analysis: Any = as_dict(as_dict(call).get("analysis"))
    return analysis or None


def _normalize_message(raw: dict[str, Any]) -> dict[str, Any]:
    """One message with the field names of the OpenAI-style shape, whichever shape it came in."""
    message = dict(raw)
    role = (as_identifier(raw.get("role")) or "").lower()
    tool_calls = as_list(raw.get("tool_calls")) or as_list(raw.get("toolCalls"))
    tool_call_id = as_identifier(raw.get("tool_call_id")) or as_identifier(raw.get("toolCallId"))
    text = as_text(raw.get("content")) or as_text(raw.get("message"))
    is_empty_result = False

    if role in _ASSISTANT_ROLES:
        role = "assistant"
    elif role in ("user", "system"):
        pass
    elif tool_calls:
        role = "tool_calls"
    elif role in _TOOL_RESULT_ROLES or tool_call_id:
        role = "tool"
        text = as_json(raw.get("result")) or text or as_json(raw.get("content"))
        is_empty_result = not text and "" in (raw.get("result"), raw.get("content"))

    message.update(
        role=role, content=text, tool_calls=tool_calls, tool_call_id=tool_call_id, is_empty_result=is_empty_result
    )
    return message


def _normalize_messages(artifact: Any) -> list[dict[str, Any]]:
    messages = as_list(as_dict(artifact).get("messages"))
    return [_normalize_message(message) for message in messages if isinstance(message, dict)]


class _Latencies:
    """Finds the latency of each assistant turn.

    An entry can name its turn. Vapi's documented entries do not: there is one
    for each reply to the caller, so an opening greeting has none. They have a
    `turnLatency`. Without it they are the older shape, one for each assistant turn.

    What the assistant says after a tool result can have an entry too. Nothing
    the caller said led to it, so its endpointing is 0 or not measured.
    """

    def __init__(self, artifact: Any) -> None:
        entries = as_dict(as_dict(artifact).get("performanceMetrics")).get("turnLatencies")
        self._entries: list[Any] = [as_dict(entry) for entry in as_list(entries)]
        self._by_turn: dict[float, VapiTurnLatency] = {}
        for entry in self._entries:
            named_turn = as_number(entry.get("turnIndex"))
            if named_turn is not None:
                self._by_turn.setdefault(named_turn, entry)
        documented = any(as_number(entry.get("turnLatency")) is not None for entry in self._entries)
        self._one_per_turn = bool(self._by_turn) or not documented

    def is_after_tool(self, reply_index: int) -> bool:
        """Whether the entry at this position is for a reply to a tool result."""
        if reply_index >= len(self._entries):
            return False
        entry = self._entries[reply_index]
        # An entry without the field says nothing: GPT-Live measures only the turn.
        return as_number(entry.get("endpointingLatency")) == 0 or "endpointing" in as_list(entry.get("unmeasured"))

    def find(self, turn_index: int, reply_index: Optional[int]) -> Optional[VapiTurnLatency]:
        if turn_index in self._by_turn:
            return self._by_turn[turn_index]
        position = turn_index if self._one_per_turn else reply_index
        if position is None or not 0 <= position < len(self._entries):
            return None
        return self._entries[position] or None


def _extract_calls(message: dict[str, Any], results: dict[str, str], first_index: int) -> list[ExtractedToolCall]:
    calls: list[ExtractedToolCall] = []
    for tool_call in message["tool_calls"]:
        if not isinstance(tool_call, dict):
            continue
        function = as_dict(tool_call.get("function"))
        extracted: ExtractedToolCall = {
            "name": as_identifier(function.get("name")) or "unknown",
            "index": first_index + len(calls),
        }
        tool_call_id = as_identifier(tool_call.get("id"))
        if tool_call_id:
            extracted["id"] = tool_call_id
            if tool_call_id in results:
                extracted["result"] = results[tool_call_id]
        arguments = as_json(function.get("arguments"))
        if arguments:
            extracted["parameters"] = arguments
        calls.append(extracted)
    return calls


def extract_timeline(artifact: Optional[VapiCallArtifact]) -> list[TimelineEntry]:
    """Everything that was said or done in the call, in order.

    Args:
        artifact: The call artifact containing messages and metrics.

    Returns:
        One entry for each caller message, assistant turn, tool call and tool
        result. System messages are left out.
    """
    messages = _normalize_messages(artifact)
    latencies = _Latencies(artifact)
    results: dict[str, str] = {
        message["tool_call_id"]: message["content"]
        for message in messages
        if message["role"] == "tool" and message["tool_call_id"]
    }

    tool_names: dict[str, str] = {}
    timeline: list[TimelineEntry] = []
    turn_index = tool_index = reply_index = 0
    user_message: Any = None
    has_new_result = False

    for message in messages:
        role = message["role"]
        times: TimelineEntry = {"time": message.get("time"), "end_time": message.get("endTime")}
        if role == "user":
            user_message = message
            timeline.append({**times, "kind": "user", "content": message["content"]})

        elif role == "assistant":
            assistant_message: Any = message
            turn: ExtractedTurn = {"index": turn_index, "assistantMessage": assistant_message}
            if user_message is not None:
                turn["userMessage"] = user_message
            # A message of only tool calls is not the reply yet: that is the next one with text.
            is_reply = bool(message["content"]) and (
                user_message is not None or (has_new_result and latencies.is_after_tool(reply_index))
            )
            timing = latencies.find(turn_index, reply_index if is_reply else None)
            if timing is not None:
                turn["timing"] = timing
            timeline.append({**times, "kind": "turn", "content": message["content"], "turn": turn})
            turn_index += 1
            if is_reply:
                reply_index += 1
                user_message = None
            if message["content"]:
                has_new_result = False

        elif role == "tool":
            has_new_result = True
            name = as_identifier(message.get("name"))
            if name and not message["tool_call_id"]:
                # A result that names no call: the call it belongs to is only known from here.
                call: ExtractedToolCall = {"name": name, "index": tool_index}
                if message["content"]:
                    call["result"] = message["content"]
                timeline.append({"time": times["time"], "kind": "tool_call", "content": "", "tool_call": call})
                tool_index += 1
            result: TimelineEntry = {**times, "kind": "tool_result", "content": message["content"]}
            name = name or tool_names.get(message["tool_call_id"])
            if name:
                result["name"] = name
            if message["tool_call_id"]:
                result["tool_call_id"] = message["tool_call_id"]
                if message["is_empty_result"]:
                    # Moda stores no message without content, and the call would look unanswered.
                    result["content"] = '""'
            timeline.append(result)

        if role in ("assistant", "tool_calls"):
            # An assistant message's own text is its turn, above, and its calls come after it.
            text = message["content"] if role == "tool_calls" else ""
            start = times["end_time"] if role == "assistant" and times["end_time"] else times["time"]
            for call in _extract_calls(message, results, tool_index):
                if "id" in call:
                    tool_names[call["id"]] = call["name"]
                timeline.append({"time": start, "kind": "tool_call", "content": text, "tool_call": call})
                tool_index += 1
                text = ""

    return timeline


def extract_turns(artifact: Optional[VapiCallArtifact]) -> list[ExtractedTurn]:
    """Extract assistant turns from the message history.

    A turn consists of a user message followed by an assistant response.

    Args:
        artifact: The call artifact containing messages and metrics.

    Returns:
        List of extracted turns with user/assistant messages and timing data.
    """
    return [entry["turn"] for entry in extract_timeline(artifact) if entry["kind"] == "turn"]


def extract_tool_calls(artifact: Optional[VapiCallArtifact]) -> list[ExtractedToolCall]:
    """Extract tool calls from the message history, each with its result if there is one.

    Args:
        artifact: The call artifact containing messages.

    Returns:
        List of extracted tool calls with parameters and results.
    """
    return [entry["tool_call"] for entry in extract_timeline(artifact) if entry["kind"] == "tool_call"]


def extract_transfers(artifact: Optional[VapiCallArtifact]) -> list[VapiTransfer]:
    """Extract transfer records from the artifact.

    Args:
        artifact: The call artifact containing transfer records.

    Returns:
        List of transfer records.
    """
    transfers: list[Any] = [as_dict(transfer) for transfer in as_list(as_dict(artifact).get("transfers"))]
    return [transfer for transfer in transfers if transfer]


def extract_costs(costs: Optional[list[VapiCost]]) -> dict[str, float]:
    """Extract and normalize cost breakdown from the call.

    Args:
        costs: List of cost entries from the call.

    Returns:
        Dictionary mapping cost type to amount.
    """
    cost_map: dict[str, float] = {}

    for cost in as_list(costs):
        cost_type = as_identifier(as_dict(cost).get("type"))
        amount = as_number(as_dict(cost).get("cost"))
        if cost_type is None or amount is None:
            continue
        # Accumulate costs of the same type
        normalized_type = _normalize_cost_type(cost_type)
        cost_map[normalized_type] = cost_map.get(normalized_type, 0) + amount

    return cost_map


def _normalize_cost_type(cost_type: str) -> str:
    """Normalize cost type names to consistent keys.

    Args:
        cost_type: The original cost type string.

    Returns:
        Normalized cost type key.
    """
    lower = cost_type.lower()

    # Not the voice: Vapi's charge for detecting an answering machine
    if "voicemail" in lower:
        return lower

    # Map various names to standard types
    if any(term in lower for term in ("model", "llm", "chat")):
        return "model"
    if any(term in lower for term in ("transcri", "stt", "speech-to-text")):
        return "transcriber"
    if any(term in lower for term in ("voice", "tts", "text-to-speech")):
        return "voice"

    return lower


def get_turn_timing(
    artifact: Optional[VapiCallArtifact], turn_index: int
) -> Optional[VapiTurnLatency]:
    """Get timing information for a specific turn.

    Args:
        artifact: The call artifact containing performance metrics.
        turn_index: The index of the turn to get timing for.

    Returns:
        Timing data for the turn, or None if not available.
    """
    turns = extract_turns(artifact)
    if 0 <= turn_index < len(turns):
        return turns[turn_index].get("timing")
    return _Latencies(artifact).find(turn_index, turn_index)
