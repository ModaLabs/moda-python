"""Turns the messages of one Claude Agent SDK session into spans.

The SDK runs Claude Code as a subprocess, so nothing but its messages shows what
the model did. A `Recorder` is given every prompt the app sends and every message
the app reads, and writes:

- `claude_agent.chat`, one per model message: the prompts it answers, its text,
  thinking and tool calls, its model and its tokens;
- `claude_agent.tool_result`, one per message of tool results.

The package README describes the attributes and the reasons for this shape.
"""

import contextvars
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from itertools import groupby, takewhile
from typing import Any, Optional

from opentelemetry import context as context_api
from opentelemetry.instrumentation.claude_agent_sdk.utils import should_send_content
from opentelemetry.trace import SpanKind, Status, StatusCode

logger = logging.getLogger(__name__)

CHAT_SPAN = "claude_agent.chat"
TOOL_RESULT_SPAN = "claude_agent.tool_result"

_MS = 1_000_000

# What the SDK calls each token count, and the attribute it is sent as.
_INPUT, _CACHE_READ, _CACHE_WRITE, _OUTPUT = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "output_tokens",
)
_COUNTS = (_INPUT, _CACHE_READ, _CACHE_WRITE, _OUTPUT)

# `moda.message_order` is in whole seconds since this moment, and Moda stores the
# message at that time. Two messages of a conversation must not share a second:
# tool calls without text would then look like one message sent twice.
_ORDER_EPOCH = 1_577_836_800  # 2020-01-01T00:00:00Z
_MAX_CONVERSATIONS = 10_000
_last_order: "OrderedDict[str, int]" = OrderedDict()
_order_lock = threading.Lock()


def _next_order(conversation: str) -> int:
    """The current second, or the next free one of this conversation."""
    with _order_lock:
        order = max(int(time.time()) - _ORDER_EPOCH, _last_order.pop(conversation, 0) + 1)
        _last_order[conversation] = order
        if len(_last_order) > _MAX_CONVERSATIONS:
            _last_order.popitem(last=False)
        return order


def _current_ids() -> tuple[Optional[str], Optional[str]]:
    """The conversation and user the app has set with Moda."""
    try:
        from traceloop.sdk.conversation import get_conversation_id, get_user_id
    except ImportError:
        return None, None
    return get_conversation_id(), get_user_id()


@dataclass(eq=False)
class _Prompt:
    content: Any
    uuid: Optional[str]
    context: contextvars.Context
    conversation: Optional[str]
    user: Optional[str]
    may_send: bool
    # Nothing else was under way, so the next reply is an answer to it.
    alone: bool
    # The SDK takes a streamed prompt before it sends it, and that can fail.
    sent: bool = True

    @property
    def sender(self) -> tuple[Optional[str], Optional[str]]:
        return self.conversation, self.user


@dataclass
class _Owner:
    """Whose messages these are, and whether their text may be sent."""

    context: contextvars.Context
    conversation: Optional[str]
    user: Optional[str]
    may_send: bool


@dataclass(eq=False)
class _Reply:
    """One model message, put together from the SDK messages that carry its parts."""

    id: Optional[str] = None
    model: Optional[str] = None
    # Announced by a `message_start` event, so the next one shows where it ends.
    streamed: bool = False
    blocks: list = field(default_factory=list)
    text: str = ""  # streamed text that no complete block has replaced yet
    usage: dict = field(default_factory=dict)
    usage_is_final: bool = False
    stop_reason: Optional[str] = None
    error: Optional[str] = None
    has_results: bool = False

    # Set when its first content arrives.
    lane: Optional[str] = None
    prompts: list = field(default_factory=list)
    attributes: dict = field(default_factory=dict)
    owner: Optional[_Owner] = None
    start: int = 0
    end: int = 0

    def add_usage(self, usage: Any) -> None:
        for name, count in _counts(usage).items():
            self.usage[name] = max(count, self.usage.get(name, 0))


class Recorder:
    """Records one session: a connected `ClaudeSDKClient`, or one `query()` call."""

    def __init__(self, tracer, options=None):
        self._tracer = tracer
        self._options = options

        self._session: Optional[str] = None
        self._conversation: Optional[str] = None  # the last one the app set, and for whom
        self._conversation_user: Optional[str] = None
        self._owner: Optional[_Owner] = None
        self._pending: list[_Prompt] = []  # not on a span yet
        self._unanswered: list[_Prompt] = []  # the CLI may still be working on these
        self._recent: deque = deque(maxlen=8)

        # Per lane: None is the main agent, any other is a subagent, by the ID of
        # the tool call that started it.
        self._open: dict[Optional[str], _Reply] = {}
        self._announced: dict[Optional[str], _Reply] = {}
        self._agents: dict[str, str] = {}
        self._last_event: dict[Optional[str], int] = {}
        self._clock = 0
        self._reset_turn()

    def _reset_turn(self) -> None:
        self._answered = False
        self._listed: set[str] = set()  # the prompts that the CLI says this turn answers
        self._tool_calls = 0
        self._counted: dict[Any, dict] = {}
        self._sent = dict.fromkeys(_COUNTS, 0)
        self._owed = dict.fromkeys(_COUNTS, 0)  # tokens seen and not yet on a span

    # Called by the wrappers. None of these raises into the app.

    def prompt(self, content: Any, uuid: Any = None, sent: bool = True) -> Optional[_Prompt]:
        """The app sends a prompt."""
        try:
            conversation, user = _current_ids()
            if conversation:
                self._conversation, self._conversation_user = conversation, user
            elif not (user and self._conversation_user and user != self._conversation_user):
                conversation = self._conversation
            prompt = _Prompt(
                content,
                uuid if isinstance(uuid, str) and uuid else None,
                contextvars.copy_context(),
                conversation,
                user,
                self._may_send(),
                alone=not self._unanswered and not self._answered,
                sent=sent,
            )
            self._last_event[None] = self._tick()
            self._pending.append(prompt)
            self._unanswered.append(prompt)
            return prompt
        except Exception as e:
            logger.debug(f"Failed to record a prompt: {e}")
            return None

    def not_sent(self, prompt: Optional[_Prompt]) -> None:
        self._pending = [p for p in self._pending if p is not prompt]
        self._unanswered = [p for p in self._unanswered if p is not prompt]

    def message(self, message: Any) -> None:
        """The app reads a message."""
        # One method of the SDK can read through another that is wrapped too.
        if any(message is seen for seen in self._recent):
            return
        self._recent.append(message)
        try:
            self._session = _session_id(message) or self._session
            if _is(message, "AssistantMessage"):
                self._on_assistant(message)
            elif _is(message, "UserMessage"):
                self._on_user(message)
            elif _is(message, "StreamEvent"):
                self._on_stream_event(message)
            elif _is(message, "ResultMessage"):
                self._on_result(message)
        except Exception as e:
            logger.debug(f"Failed to record a Claude Agent SDK message: {e}")

    def close(self, error: Optional[BaseException] = None) -> None:
        """Nothing more will come: record what is left, unanswered prompts included."""
        try:
            failure = (type(error).__name__, str(error)) if error else None
            had_reply = self._finish(failure)
            pending, self._pending = [prompt for prompt in self._pending if prompt.sent], []
            self._record_prompts(pending, None if had_reply else failure, with_usage=True)
        except Exception as e:
            logger.debug(f"Failed to record the end of a session: {e}")

    # Messages

    def _on_assistant(self, message: Any) -> None:
        lane = getattr(message, "parent_tool_use_id", None)
        self._listed |= _prompt_uuids(message)
        reply = self._reply_for(lane, getattr(message, "message_id", None), getattr(message, "usage", None))
        self._touch(reply)
        reply.model = _model(message) or reply.model
        reply.add_usage(getattr(message, "usage", None))
        reply.stop_reason = getattr(message, "stop_reason", None) or reply.stop_reason
        reply.usage_is_final = reply.usage_is_final or bool(reply.stop_reason)
        reply.error = getattr(message, "error", None) or reply.error
        reply.text = ""
        for block in _blocks(message):
            reply.blocks.append(block)
            if block["type"] != "tool_use":
                continue
            self._tool_calls += lane is None
            agent = block["input"].get("subagent_type") if isinstance(block["input"], dict) else None
            if agent and block["name"] in ("Agent", "Task"):
                self._agents[block["id"]] = str(agent)

    def _reply_for(self, lane: Optional[str], message_id: Optional[str], usage: Any) -> _Reply:
        """The reply this content belongs to: the open one, or a new one."""
        reply = self._announced.get(lane)
        if reply is not None and (message_id is None or reply.id in (None, message_id)):
            del self._announced[lane]
            self._begin(lane, reply)
            return reply
        reply = self._open.get(lane)
        if reply is not None:
            if message_id or reply.id:
                same = message_id is None or message_id == reply.id
            else:
                # Older SDKs give no message ID. The parts of a message come one
                # after another, with the same token counts.
                same = reply.streamed or not (
                    reply.has_results or (reply.usage and _counts(usage) and _counts(usage) != reply.usage)
                )
            if same:
                return reply
        reply = _Reply(id=message_id)
        self._begin(lane, reply)
        return reply

    def _on_user(self, message: Any) -> None:
        # Only tool results. Text here is the CLI's own, a copy of a prompt that is
        # already recorded, or a subagent's prompt, which is in the call that started it.
        results = [block for block in _blocks(message) if block["type"] == "tool_result"]
        if not results:
            return
        lane = getattr(message, "parent_tool_use_id", None)
        for result in results:
            self._close(result["tool_use_id"])  # a subagent's own messages end with its result
        if lane in self._open:
            self._open[lane].has_results = True
        now = self._last_event[lane] = self._tick()
        owner = self._current_owner()
        attributes = self._attributes(lane, owner)
        if not owner.may_send:
            return

        def write():
            span = self._tracer.start_span(TOOL_RESULT_SPAN, start_time=now, attributes=attributes)
            _stamp_decisions(span)
            if lane is not None:
                _set(span, "gen_ai.agent.name", self._agents.get(lane, "subagent"))
            _set(span, "llm.prompts.0.role", "tool")
            _set(span, "llm.prompts.0.content", _json(results))
            span.end(end_time=now)

        owner.context.copy().run(write)

    def _on_stream_event(self, message: Any) -> None:
        """Partial messages, which the app gets with `include_partial_messages=True`."""
        lane = getattr(message, "parent_tool_use_id", None)
        self._listed |= _prompt_uuids(message)
        event = message.event
        kind = event.get("type")
        if kind == "message_start":
            started = event.get("message") or {}
            # It opens with its first content. If none comes, its tokens go on the
            # reply before it.
            reply = _Reply(id=started.get("id"), model=started.get("model"), streamed=True)
            reply.add_usage(started.get("usage"))
            self._announced[lane] = reply
        elif kind == "content_block_delta":
            text = (event.get("delta") or {}).get("text")
            if text:
                reply = self._reply_for(lane, None, None)
                reply.text += text
                self._touch(reply)
        elif kind == "message_delta":
            reply = self._announced.get(lane) or self._open.get(lane)
            if reply is not None:
                reply.add_usage(event.get("usage"))
                reply.usage_is_final = True
                reply.stop_reason = (event.get("delta") or {}).get("stop_reason") or reply.stop_reason

    def _on_result(self, message: Any) -> None:
        """The end of a turn."""
        self._count_announced()
        if None in self._open:
            self._count(self._open[None])
        total = _counts(getattr(message, "usage", None))
        if any(total.values()):
            # The counts on the messages are what the model had reported when each
            # was printed. The turn's own total is the right one.
            for name in _COUNTS:
                self._owed[name] = max(total.get(name, 0) - self._sent[name], 0)

        failure = None
        result = getattr(message, "result", None)
        subtype = getattr(message, "subtype", None)
        if getattr(message, "is_error", False):
            reply = self._open.get(None)
            kind = getattr(message, "api_error_status", None) or (subtype if subtype != "success" else None)
            errors = getattr(message, "errors", None) or ([result] if result else [])
            failure = (str(kind or (reply and reply.error) or "error"), "; ".join(map(str, errors)))

        extra = {
            "claude_agent.num_turns": getattr(message, "num_turns", None),
            "claude_agent.tool_call_count": self._tool_calls,
        }
        if None not in self._open and not self._answered and (self._pending or result):
            # No model message at all, as for a slash command that the CLI answers itself.
            reply = _Reply(blocks=[{"type": "text", "text": result}] if result and not failure else [])
            self._begin(None, reply)
            reply.end = self._tick()
        if None in self._open and not self._open[None].stop_reason:
            self._open[None].stop_reason = getattr(message, "stop_reason", None)
        self._finish(failure, extra)

        listed = self._listed | _prompt_uuids(message)
        taken = [prompt for prompt in self._unanswered if prompt.uuid in listed]
        if not taken:
            # At least the oldest is answered. Whether the others were taken into
            # this turn or start the next one depends on the CLI's version.
            taken = [prompt for prompt in self._unanswered if prompt not in self._pending][:1]
        self._unanswered = [prompt for prompt in self._unanswered if prompt not in taken]
        self._record_prompts([prompt for prompt in self._pending if prompt in taken])
        self._pending = [prompt for prompt in self._pending if prompt not in taken]
        self._reset_turn()

    # Replies

    def _begin(self, lane: Optional[str], reply: _Reply) -> None:
        self._close(lane)
        reply.lane = lane
        if lane is None:
            reply.prompts = self._take_prompts()
            self._answered = True
        reply.owner = self._current_owner()
        reply.attributes = self._attributes(lane, reply.owner)
        # The model was called after the last thing that happened in this lane, or,
        # for a subagent that has done nothing yet, in the main one.
        since = self._last_event.get(lane) or self._last_event.get(None)
        reply.end = self._tick()
        reply.start = min(since + _MS, reply.end) if since else reply.end
        self._open[lane] = reply

    def _touch(self, reply: _Reply) -> None:
        """More of this reply has arrived."""
        # A tool can finish while later parts of the message that called it are
        # still coming. The call has to end before its result.
        if not reply.has_results:
            reply.end = self._clock = max(time.time_ns(), self._clock)
            self._last_event[reply.lane] = reply.end

    def _take_prompts(self) -> list[_Prompt]:
        """The prompts that a new reply answers and that are not on a span yet.

        Also settles whose reply it is. Requests of several users can share a client,
        and a reply must not end up with the wrong one.
        """
        listed = [prompt for prompt in self._unanswered if prompt.uuid in self._listed]
        if listed and not self._answered:
            asked = listed + [prompt for prompt in self._unanswered if not prompt.uuid]
        elif not self._answered and self._unanswered and self._unanswered[0].alone:
            first = self._unanswered[0]
            asked = list(takewhile(lambda prompt: prompt.sender == first.sender, self._unanswered))
        else:
            # Later in a turn the CLI takes in prompts that were sent meanwhile, and
            # says so only at the end, if at all.
            asked = self._unanswered
        if not asked:
            return []

        prompts = [prompt for prompt in self._pending if prompt in asked]
        self._pending = [prompt for prompt in self._pending if prompt not in asked]
        may_send = all(prompt.may_send for prompt in asked)
        if len({prompt.sender for prompt in asked}) > 1:
            # It can answer any of them, so it gets only the IDs that they share, and
            # the context of no request. Without a conversation it goes in that of
            # the agent session.
            conversations, users = map(set, zip(*(prompt.sender for prompt in asked)))
            conversation = conversations.pop() if len(conversations) == 1 else None
            user = users.pop() if len(users) == 1 else None
            self._owner = _Owner(contextvars.Context(), conversation, user, may_send)
            self._record_prompts(prompts)
            return []
        last = asked[-1]
        self._owner = _Owner(last.context, last.conversation, last.user, may_send)
        return prompts

    def _record_prompts(self, prompts: list[_Prompt], failure=None, with_usage: bool = False) -> None:
        """Prompts that are on no reply, each sender's on a span of their own."""
        for _, group in groupby(prompts, key=lambda prompt: prompt.sender):
            own = list(group)
            reply = _Reply(prompts=own, end=self._tick())
            reply.start = reply.end - _MS
            may_send = all(prompt.may_send for prompt in own)
            reply.owner = _Owner(own[-1].context, own[-1].conversation, own[-1].user, may_send)
            reply.attributes = self._attributes(None, reply.owner)
            self._write(reply, failure, {}, last=True, with_usage=with_usage)

    def _finish(self, failure: Optional[tuple[str, str]] = None, extra: Optional[dict] = None) -> bool:
        """End every open reply, the main one last. Says whether there was a main one."""
        self._count_announced()
        for lane in [lane for lane in self._open if lane is not None]:
            self._close(lane)
        had_reply = None in self._open
        self._close(None, failure, extra, last=True)
        return had_reply

    def _close(self, lane: Optional[str], failure=None, extra=None, last: bool = False) -> None:
        reply = self._open.pop(lane, None)
        if reply is None:
            return
        if lane is None:
            self._count(reply)
        if reply.text:
            reply.blocks.append({"type": "text", "text": reply.text})
        # Moda would show a span without any message as a tool call.
        if reply.blocks or reply.prompts or failure:
            self._write(reply, failure or (reply.error and (str(reply.error), "")), extra or {}, last)

    def _write(self, reply: _Reply, failure, extra: dict, last: bool, with_usage: bool = True) -> None:
        model = reply.model or _option_model(self._options)
        attributes = {
            "gen_ai.system": "Anthropic",
            "llm.request.type": "chat",
            # A subagent, a fallback or `set_model()` can use another model than the options.
            "gen_ai.request.model": model,
            "gen_ai.response.model": reply.model,
            **reply.attributes,
        }

        def write():
            span = self._tracer.start_span(
                CHAT_SPAN,
                kind=SpanKind.CLIENT,
                start_time=reply.start,
                attributes={name: value for name, value in attributes.items() if value},
            )
            try:
                send_content = reply.owner.may_send
                _stamp_decisions(span, prompt_version=True)
                _set(span, "gen_ai.response.id", reply.id)
                if reply.stop_reason:
                    span.set_attribute("gen_ai.response.finish_reasons", [str(reply.stop_reason)])
                if reply.lane is not None:
                    # The name comes from the call that started the subagent.
                    agent = self._agents.get(reply.lane) if send_content else None
                    _set(span, "gen_ai.agent.name", agent or "subagent")
                elif with_usage:
                    self._write_usage(span, last or reply.usage_is_final)
                for name, value in extra.items():
                    _set(span, name, value)
                for i, prompt in enumerate(prompt for prompt in reply.prompts if prompt.may_send):
                    _set(span, f"llm.prompts.{i}.role", "user")
                    _set(span, f"llm.prompts.{i}.content", _content(prompt.content))
                if send_content and reply.blocks:
                    _set(span, "llm.completions.0.role", "assistant")
                    _set(span, "llm.completions.0.content", _content(reply.blocks))
                if failure:
                    # An error message can repeat the prompt or the CLI's output.
                    span.set_status(Status(StatusCode.ERROR, _clean(failure[1]) if send_content else None))
                    _set(span, "error.type", failure[0])
                else:
                    span.set_status(Status(StatusCode.OK))
            finally:
                span.end(end_time=max(reply.end, reply.start))

        reply.owner.context.copy().run(write)

    # Tokens

    def _count(self, reply: _Reply) -> None:
        """Add what this message used and has not been counted for."""
        counted = self._counted.setdefault(reply.id or id(reply), {})
        for name, count in reply.usage.items():
            self._owed[name] += max(count - counted.get(name, 0), 0)
            counted[name] = max(count, counted.get(name, 0))

    def _count_announced(self) -> None:
        """Count a message that ended before its first content."""
        reply = self._announced.pop(None, None)
        self._announced.clear()
        if reply is not None:
            self._count(reply)

    def _write_usage(self, span, output_is_known: bool) -> None:
        # Until a message is complete its output count is a placeholder.
        now = {name: self._owed[name] for name in _COUNTS if name != _OUTPUT or output_is_known}
        for name, count in now.items():
            self._owed[name] -= count
            self._sent[name] += count
        if not any(now.values()):
            return
        # Moda's input count includes the cached tokens, which are also sent apart.
        total_input = now[_INPUT] + now[_CACHE_READ] + now[_CACHE_WRITE]
        span.set_attribute("gen_ai.usage.input_tokens", total_input)
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", now[_CACHE_READ])
        span.set_attribute("gen_ai.usage.cache_creation.input_tokens", now[_CACHE_WRITE])
        if _OUTPUT in now:
            span.set_attribute("gen_ai.usage.output_tokens", now[_OUTPUT])
        span.set_attribute("llm.usage.total_tokens", total_input + now.get(_OUTPUT, 0))

    # Who and when

    def _current_owner(self) -> _Owner:
        """The sender of the prompts that are being answered.

        Their context has the app's span and experiment decisions, also when another
        task reads the reply. The reader's own is used only if no prompt was seen,
        because the client was connected before Moda started.
        """
        return self._owner or _Owner(contextvars.copy_context(), *_current_ids(), self._may_send())

    def _attributes(self, lane: Optional[str], owner: _Owner) -> dict:
        """What says where a span belongs."""
        conversation = owner.conversation or self._session
        attributes = {
            "moda.conversation_id": conversation,
            "moda.user_id": owner.user,
            "moda.message_order": _next_order(conversation or f"recorder-{id(self)}"),
            "claude_agent.session_id": self._session,
            "claude_agent.parent_tool_use_id": lane,
        }
        return {name: value for name, value in attributes.items() if value}

    def _may_send(self) -> bool:
        """Whether text may be sent for the current request."""

        def check():
            if not should_send_content() and context_api.get_value("association_properties"):
                # Moda applies its content allowlist when a span starts. This one is
                # never ended, so it is never sent.
                self._tracer.start_span(CHAT_SPAN)
            return should_send_content()

        return contextvars.copy_context().run(check)

    def _tick(self) -> int:
        """Now, in nanoseconds, and always later than the last time."""
        self._clock = max(time.time_ns(), self._clock + 2 * _MS)
        return self._clock


def _is(message: Any, name: str) -> bool:
    """By class name, because the classes have moved between SDK versions."""
    return any(cls.__name__ == name for cls in type(message).__mro__)


def _session_id(message: Any) -> Optional[str]:
    session = getattr(message, "session_id", None)
    if not session and isinstance(getattr(message, "data", None), dict):
        session = message.data.get("session_id")
    return session if isinstance(session, str) else None


def _prompt_uuids(message: Any) -> set[str]:
    """The prompts a turn answers. Newer CLIs list those that were sent with a `uuid`."""
    uuids = getattr(message, "user_message_uuids", None) or [getattr(message, "user_message_uuid", None)]
    return {uuid for uuid in uuids if isinstance(uuid, str)}


def _model(message: Any) -> Optional[str]:
    model = getattr(message, "model", None)
    # The CLI writes its own messages, such as an API error, as "<synthetic>".
    return str(model) if model and model != "<synthetic>" else None


def _option_model(options: Any) -> Optional[str]:
    model = getattr(options, "model", None)
    return str(model) if model else None


def _counts(usage: Any) -> dict:
    if not isinstance(usage, dict):
        return {}
    return {name: usage[name] for name in _COUNTS if isinstance(usage.get(name), int)}


_BLOCK_TYPES = {
    "TextBlock": "text",
    "ThinkingBlock": "thinking",
    "ToolUseBlock": "tool_use",
    "ServerToolUseBlock": "tool_use",
    "ToolResultBlock": "tool_result",
    "ServerToolResultBlock": "tool_result",
}


def _blocks(message: Any) -> list[dict]:
    """The content of a message as the blocks that Moda stores.

    The SDK's blocks have no `type`, so their class says what they are.
    """
    content = getattr(message, "content", None)
    blocks = []
    for block in content if isinstance(content, list) else []:
        kind = _BLOCK_TYPES.get(type(block).__name__) or getattr(block, "type", None)
        if kind == "text" and block.text:
            blocks.append({"type": "text", "text": block.text})
        elif kind == "thinking" and block.thinking:
            blocks.append({"type": "thinking", "thinking": block.thinking})
        elif kind == "tool_use":
            blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
        elif kind == "tool_result":
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.tool_use_id,
                    "content": block.content,
                    "is_error": bool(getattr(block, "is_error", False)),
                }
            )
    return blocks


def _content(content: Any) -> str:
    """Plain text as it is, anything else as a JSON list of blocks."""
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        if content[0].get("type") == "text" and isinstance(content[0].get("text"), str):
            content = content[0]["text"]
    if isinstance(content, str) and content.lstrip().startswith("["):
        content = [{"type": "text", "text": content}]  # or it could be read as a list of blocks
    return content if isinstance(content, str) else _json(content)


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _clean(text: str) -> str:
    """Half a surrogate pair would make the exporter drop the whole batch."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _set(span, name: str, value: Any) -> None:
    if value is not None and value != "":
        span.set_attribute(name, _clean(value) if isinstance(value, str) else value)


def _stamp_decisions(span, prompt_version: bool = False) -> None:
    """Moda experiment decisions, and the prompt version that `moda.prompt` chose."""
    try:
        from traceloop.sdk.exposures import stamp_exposures

        stamp_exposures(span)
        if prompt_version:
            from traceloop.sdk.exposures import stamp_prompt_version

            stamp_prompt_version(span)
    except ImportError:
        pass
