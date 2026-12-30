"""Span creation logic for Vapi call data.

Creates OpenTelemetry spans with proper parent-child relationships.

Every message of the call is a span of its own, because Moda stores a message
under its span's ID and order:

- `moda.conversation_id` and `moda.user_id` put it in the call's conversation;
- `moda.message_order` puts it after the message before it, and after any earlier call;
- `moda.external_message_id` tells it apart from a message with the same text.
  A caller says "yes" more than once.
"""

import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional
from uuid import uuid4

from opentelemetry import context as context_api
from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, StatusCode

from traceloop.sdk.config import is_content_tracing_enabled
from traceloop.sdk.conversation import _conversation_id_var, _user_id_var

from moda.vapi.types import (
    VapiTransfer,
    ProcessVapiOptions,
    ExtractedTurn,
    TimelineEntry,
)
from moda.vapi.parser import (
    as_dict,
    as_identifier,
    as_json,
    as_list,
    as_number,
    as_text,
    extract_analysis,
    extract_costs,
    extract_plain_transcript,
    extract_timeline,
    extract_transfers,
    normalize_payload,
)

logger = logging.getLogger("moda.vapi")

TRACER_NAME = "moda-sdk"
TRACER_VERSION = "0.1.0"

# The epoch milliseconds a report can state: 2000-01-01, and a little ahead of this machine's clock.
_EARLIEST_MS = 946_684_800_000
# How far a clock can be off. A message further outside its call than this has a wrong time.
_CLOCK_SKEW_MS = 300_000

# Moda stores a message at this instant plus its `moda.message_order` in seconds.
_ORDER_EPOCH_MS = 1_577_836_800_000  # 2020-01-01
_MAX_NAME = 128


def is_end_of_call_report(payload: dict[str, Any]) -> bool:
    """Type guard to check if a webhook payload is an end-of-call report.

    Handles both the legacy format (top-level type/call) and the real VAPI
    format (wrapped in a message object).

    Args:
        payload: The webhook payload to check.

    Returns:
        True if the payload is an end-of-call report with call or artifact data.
    """
    payload = as_dict(payload)
    return any(
        report.get("type") == "end-of-call-report"
        # Vapi's schema requires the artifact and not the call.
        and (isinstance(report.get("call"), dict) or bool(as_dict(report.get("artifact"))))
        for report in (payload, as_dict(payload.get("message")))
    )


def _should_send_content() -> bool:
    return is_content_tracing_enabled() or bool(context_api.get_value("override_enable_content_tracing"))


class _Clock:
    """Gives each span of a call a start and an end, in the order the spans are asked for.

    Moda also orders messages by time, to the millisecond. So a span starts
    after the one before it, even if the report has no times or wrong ones.
    """

    def __init__(self, call: dict[str, Any], timeline: list[TimelineEntry]) -> None:
        self._earliest: float = _EARLIEST_MS
        self._latest = time.time() * 1000 + _CLOCK_SKEW_MS
        started = self._valid(call.get("startedAt"))
        self._stated_end = self._valid(call.get("endedAt"))
        if started is not None:
            self._earliest = started - _CLOCK_SKEW_MS
        if self._stated_end is not None and self._stated_end >= (started or 0):
            self._latest = min(self._latest, self._stated_end + _CLOCK_SKEW_MS)
        stated = [started, *(self._valid(entry.get("time")) for entry in timeline)]
        self.start = min((ms for ms in stated if ms is not None), default=int(time.time() * 1000))
        self._last = self.start

    def _valid(self, value: Any) -> Optional[int]:
        """Epoch milliseconds, from the same or from an ISO timestamp."""
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                value = (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp() * 1000
            except (ValueError, OverflowError, OSError):
                return None
        milliseconds = as_number(value)
        if milliseconds is None or not self._earliest <= milliseconds <= self._latest:
            return None
        return int(milliseconds)

    def next(self, start: Any = None, end: Any = None, before: Any = None) -> tuple[int, int]:
        """The next span's start and end in nanoseconds. It ends before the message that follows starts."""
        first = max(self._valid(start) or 0, self._last + 1)
        last = max(self._valid(end) or 0, first)
        following = self._valid(before)
        if following is not None:
            last = max(min(last, following - 1), first)
        self._last = last
        return first * 1_000_000, last * 1_000_000

    def end(self) -> int:
        """The end of the call, in nanoseconds."""
        return max(self._stated_end or 0, self._last) * 1_000_000


class _CallRecorder:
    """Creates the spans of one call."""

    def __init__(self, call: dict[str, Any], conversation_id: Optional[str], user_id: Optional[str]) -> None:
        self._tracer = trace.get_tracer(TRACER_NAME, TRACER_VERSION)
        self._call = call
        self._identity = {"moda.conversation_id": conversation_id, "moda.user_id": user_id}
        self._send_content = _should_send_content()
        self._timeline = extract_timeline(call.get("artifact"))
        self._clock = _Clock(call, self._timeline)
        # New for every report, so a report that is sent twice is recorded twice.
        self._report_id = uuid4().hex
        self._messages = 0
        self._last_order = 0
        self._users = 0
        self._pending_latency: dict[str, Any] = {}

    def record(self) -> None:
        # Without a conversation ID, Moda uses the trace as the conversation. The
        # trace of whoever is processing the webhook can hold other calls.
        context = None if self._identity["moda.conversation_id"] else trace.set_span_in_context(trace.INVALID_SPAN)
        parent = self._tracer.start_span(
            "vapi.call",
            context=context,
            kind=SpanKind.INTERNAL,
            attributes={"llm.vendor": "vapi"},
            start_time=self._clock.start * 1_000_000,
        )
        # Sent even if something below fails: the call has ended, and there will be no other report of it.
        try:
            self._parent_context = trace.set_span_in_context(parent)
            _set_attributes(parent, self._identity)
            _set_call_attributes(parent, self._call, self._send_content)
            for position, entry in enumerate(self._timeline):
                following = self._timeline[position + 1].get("time") if position + 1 < len(self._timeline) else None
                self._record_entry(entry, following)
            # A transfer record has no time, so transfers come after what was said.
            for index, transfer in enumerate(extract_transfers(self._call.get("artifact"))):
                self._child("vapi.transfer", _transfer_attributes(transfer, index, self._send_content))
            parent.set_status(StatusCode.OK)
        except Exception as error:
            parent.set_status(StatusCode.ERROR, type(error).__name__)
            raise
        finally:
            parent.end(end_time=self._clock.end())

    def _child(
        self,
        name: str,
        attributes: dict[str, Any],
        start: Any = None,
        end: Any = None,
        following: Any = None,
        is_message: bool = False,
    ) -> None:
        start_ns, end_ns = self._clock.next(start, end, following)
        if is_message:
            # The order counts seconds, so that calls that share a conversation stay apart and in order.
            self._last_order = max((start_ns // 1_000_000 - _ORDER_EPOCH_MS) // 1000, self._last_order + 1)
            attributes["moda.message_order"] = self._last_order
            attributes["moda.external_message_id"] = f"vapi:{self._report_id}:{self._messages}"
            self._messages += 1
        span = self._tracer.start_span(
            _one_line(name), context=self._parent_context, kind=SpanKind.INTERNAL, start_time=start_ns
        )
        _set_attributes(span, {**self._identity, **attributes})
        span.set_status(StatusCode.OK)
        span.end(end_time=end_ns)

    def _record_entry(self, entry: TimelineEntry, following: Any) -> None:
        kind = entry["kind"]
        content = entry["content"] if self._send_content else ""
        attributes: dict[str, Any] = {}

        if kind == "turn":
            if not entry["content"]:
                # An assistant message that is only tool calls: they have spans of their own.
                if any(isinstance(call, dict) for call in entry["turn"]["assistantMessage"].get("tool_calls") or []):
                    self._pending_latency = _latency_attributes(entry["turn"])
                return
            turn = entry["turn"]
            name = f"vapi.turn.{turn['index']}"
            attributes = {"llm.request.type": "chat", "llm.completions.0.role": "assistant"}
            attributes["llm.completions.0.content"] = content or None
            attributes.update(_latency_attributes(turn))
        elif kind == "tool_call":
            call = entry["tool_call"]
            name = f"vapi.tool.{call['name']}"
            tool = "llm.completions.0.tool_calls.0"
            attributes = {
                "tool.name": call["name"],
                "tool.call_id": call.get("id"),
                "llm.completions.0.role": "assistant",
                "llm.completions.0.content": content or None,
                f"{tool}.id": call.get("id"),
                f"{tool}.name": call["name"],
            }
            attributes.update(self._pending_latency)
            self._pending_latency = {}
            if self._send_content:
                attributes["tool.parameters"] = attributes[f"{tool}.arguments"] = call.get("parameters")
                attributes["tool.result"] = call.get("result") or None
        elif not content:
            # Nothing was said or returned, or content is off.
            return
        else:
            role = "tool" if kind == "tool_result" else "user"
            attributes = {"llm.prompts.0.role": role, "llm.prompts.0.content": content}
            if kind == "tool_result":
                name = f"vapi.tool_result.{entry.get('name') or 'unknown'}"
                attributes["llm.prompts.0.tool_call_id"] = entry.get("tool_call_id")
            else:
                name = f"vapi.user.{self._users}"
                self._users += 1

        self._child(name, attributes, entry.get("time"), entry.get("end_time"), following, is_message=True)


def _encodable(text: str) -> str:
    """The text without half emojis, which fail or empty the export they are in."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _one_line(name: str) -> str:
    """A name of a span or an attribute, as one short line. The report's part of it can be any text."""
    return "".join(char if char.isprintable() else "?" for char in name[:_MAX_NAME])


def _set_attributes(span: Span, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, _encodable(value) if isinstance(value, str) else value)


def _set_call_attributes(span: Span, call: dict[str, Any], send_content: bool) -> None:
    attributes: dict[str, Any] = {
        "vapi.call.duration": as_number(call.get("duration")),
        "vapi.call.ended_reason": as_identifier(call.get("endedReason")),
        "vapi.call.cost": as_number(call.get("cost")),
        "vapi.call.assistant_id": as_identifier(call.get("assistantId")),
        "vapi.call.status": as_identifier(call.get("status")),
        "vapi.call.started_at": as_identifier(call.get("startedAt")),
        "vapi.call.ended_at": as_identifier(call.get("endedAt")),
    }
    for cost_type, amount in extract_costs(call.get("costs")).items():
        attributes[_one_line(f"vapi.cost.{cost_type}")] = amount

    analysis = as_dict(extract_analysis(call))
    if send_content:
        # One text does not say reliably who spoke, so it is not split into messages.
        attributes["vapi.call.transcript"] = extract_plain_transcript(call.get("artifact"))
        attributes["vapi.analysis.summary"] = as_text(analysis.get("summary")) or None
        if analysis.get("structuredData"):
            attributes["vapi.analysis.structured_data"] = json.dumps(analysis["structuredData"], default=str)
        attributes["vapi.analysis.success_evaluation"] = as_json(analysis.get("successEvaluation")) or None
    _set_attributes(span, attributes)


def _latency_attributes(turn: ExtractedTurn) -> dict[str, Any]:
    timing: dict[str, Any] = as_dict(turn.get("timing"))
    unmeasured = as_list(timing.get("unmeasured"))
    attributes: dict[str, Any] = {}
    for component in ("model", "voice", "transcriber", "endpointing"):
        if component not in unmeasured:
            attributes[f"vapi.turn.{component}_latency_ms"] = as_number(timing.get(f"{component}Latency"))
    total = as_number(timing.get("totalLatency"))
    # Vapi's total leaves the transcriber out when it was not measured.
    if total is None and "transcriber" not in unmeasured:
        total = as_number(timing.get("turnLatency"))
    attributes["vapi.turn.total_latency_ms"] = total
    return attributes


def _transfer_attributes(transfer: VapiTransfer, index: int, send_content: bool) -> dict[str, Any]:
    record: dict[str, Any] = as_dict(transfer)
    destination = as_dict(record.get("destination"))
    assistant = as_identifier(destination.get("assistantName"))
    attributes: dict[str, Any] = {
        "vapi.transfer.from_assistant": as_identifier(record.get("fromAssistant")),
        "vapi.transfer.to_assistant": as_identifier(record.get("toAssistant")) or assistant,
        "vapi.transfer.destination": assistant,
        "vapi.transfer.mode": as_identifier(record.get("mode")),
        "vapi.transfer.status": as_identifier(record.get("status")),
        "vapi.transfer.index": index,
    }
    if send_content:
        number = as_identifier(destination.get("number")) or as_identifier(destination.get("sipUri"))
        attributes["vapi.transfer.destination"] = number or assistant
        attributes["vapi.transfer.destination_name"] = as_identifier(destination.get("name"))
        attributes["vapi.transfer.transcript"] = as_text(record.get("transcript")) or None
    return attributes


@contextmanager
def _call_identity(conversation_id: Optional[str], user_id: Optional[str]) -> Iterator[None]:
    # The call is its own conversation, with its own user. While its spans are
    # created they are the current ones, so nothing that belongs to whoever is
    # processing the webhook (an experiment decision, say) is written on them.
    tokens = []
    try:
        tokens.append((_conversation_id_var, _conversation_id_var.set(conversation_id)))
        tokens.append((_user_id_var, _user_id_var.set(user_id)))
        yield
    finally:
        for variable, token in reversed(tokens):
            try:
                variable.reset(token)
            except Exception:
                pass


def process_vapi_end_of_call_report(
    payload: dict[str, Any],
    options: Optional[ProcessVapiOptions] = None,
) -> None:
    """Process a Vapi end-of-call report webhook and create OpenTelemetry spans.

    This function parses the webhook payload and creates:
    - A parent span for the entire call (`vapi.call`)
    - A child span for each caller message (`vapi.user.{index}`)
    - A child span for each assistant turn (`vapi.turn.{index}`)
    - A child span for each tool call (`vapi.tool.{name}`) and result (`vapi.tool_result.{name}`)
    - A child span for each transfer (`vapi.transfer`)

    Handles Vapi's documented report (a `message` object with the artifact and
    analysis beside the call) and the legacy format (top-level `type` and
    `call`, with everything inside `call`).

    The function returns early without creating spans if:
    - The webhook type is not "end-of-call-report"
    - The report has neither call nor artifact data

    It never raises: it runs inside your webhook, and a report it cannot read
    must not fail that. It records a report every time it is given one, so if
    Vapi can send you the same report twice, skip the call IDs you have handled.

    The conversation and the user come from the report, so check that the request
    is from Vapi (its server secret, for example) before you pass it on.

    Args:
        payload: The Vapi webhook payload (either real or legacy format).
        options: Optional configuration with conversation_id and user_id overrides.

    Returns:
        None

    Example:
        ```python
        import moda
        from moda import process_vapi_end_of_call_report

        # Initialize Moda first
        moda.init("moda_xxx")

        # In your FastAPI/Flask webhook handler
        @app.post("/webhooks/vapi")
        def vapi_webhook(payload: dict):
            process_vapi_end_of_call_report(payload)
            return {"status": "ok"}

        # With custom conversation/user ID
        process_vapi_end_of_call_report(payload, {
            "conversation_id": "custom_session_123",
            "user_id": "user_456",
        })
        ```
    """
    try:
        if not is_end_of_call_report(payload):
            return
        call = normalize_payload(payload)["call"]
        overrides = as_dict(options)
        conversation_id = as_identifier(overrides.get("conversation_id")) or as_identifier(call.get("id"))
        user_id = as_identifier(overrides.get("user_id")) or as_identifier(as_dict(call.get("customer")).get("number"))
        with _call_identity(conversation_id, user_id):
            _CallRecorder(call, conversation_id, user_id).record()
    except Exception as error:
        # The type only: the message can repeat what was said in the call.
        logger.warning("Moda could not record a Vapi end-of-call report: %s", type(error).__name__)
