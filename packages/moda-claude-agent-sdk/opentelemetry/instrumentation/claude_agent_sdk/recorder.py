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
from dataclasses import dataclass, field, replace
from itertools import groupby, islice
from typing import Any, Callable, Optional

import claude_agent_sdk
from opentelemetry import context as context_api
from opentelemetry.instrumentation.claude_agent_sdk.utils import content_is_on, should_send_content
from opentelemetry.trace import SpanKind, Status, StatusCode

logger = logging.getLogger(__name__)

CHAT_SPAN = "claude_agent.chat"
TOOL_RESULT_SPAN = "claude_agent.tool_result"

_MS = 1_000_000

# In bytes. Moda refuses a request of more than 5 MB, with every span in it.
_MAX_CONTENT = 500_000
_MAX_ERROR = 10_000
_MAX_ENDED = 1000
# OpenTelemetry keeps 128 attributes of a span, and drops the first ones.
_MAX_PROMPTS = 32

_TASK_HAS_ENDED = ("completed", "failed", "stopped", "killed")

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
class _Owner:
    """Whose messages these are, and whether their text may be sent."""

    context: contextvars.Context
    conversation: Optional[str]
    user: Optional[str]
    may_send: bool
    mixed: bool = False  # what several senders have in common

    @property
    def key(self) -> tuple:
        return self.conversation, self.user, self.may_send, self.mixed

    def without_context(self) -> "_Owner":
        """The context holds on to whatever the app's request had in it."""
        return replace(self, context=contextvars.Context())


def _shared(owners: list) -> Optional[_Owner]:
    """Who something belongs to that can be any of these senders': only the IDs that
    they share, and the context of no request."""
    owners = [owner for owner in owners if owner is not None]
    if len({owner.key for owner in owners}) <= 1:
        return owners[-1] if owners else None
    conversations = {owner.conversation for owner in owners}
    users = {owner.user for owner in owners}
    return _Owner(
        contextvars.Context(),
        conversations.pop() if len(conversations) == 1 else None,
        users.pop() if len(users) == 1 else None,
        all(owner.may_send for owner in owners),
        mixed=True,
    )


@dataclass(eq=False)
class _Prompt:
    content: Any
    uuid: Optional[str]
    owner: _Owner
    # The conversation and user to continue with once it is sent.
    current: tuple[Optional[str], Optional[str]]
    sent: bool
    maybe_answered: bool = False


@dataclass(eq=False)
class _Place:
    """Where a span belongs. That can be unknown until the turn ends."""

    lane: Optional[str]
    owner: Optional[_Owner] = None
    attributes: dict = field(default_factory=dict)


@dataclass(eq=False)
class _Call:
    """A tool call. One that runs in the background goes on after its result."""

    agent: Optional[str]
    place: _Place  # of the reply that made it
    running: bool = False  # as a task of the CLI
    returned: bool = False
    in_background: bool = False  # was still running after its result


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
    before_notice: bool = False  # a background task has ended since
    counted_as: Any = field(default_factory=object)  # without an ID

    # Set when its first content arrives.
    place: Optional[_Place] = None
    prompts: list = field(default_factory=list)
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
        self._current: tuple[Optional[str], Optional[str]] = (None, None)  # conversation and user
        self._owner: Optional[_Owner] = None  # of this turn, or the last one
        self._pending: list[_Prompt] = []  # not on a span yet
        self._unanswered: list[_Prompt] = []  # the CLI may still be working on these
        self._anyone: Optional[_Owner] = None  # what the senders of all turns so far share
        self._recent: deque = deque(maxlen=8)

        # While it is unknown whose turn this is, its spans wait.
        self._undecided = False
        self._known_before = False  # it was known for the replies before
        self._first_undecided: Optional[_Reply] = None
        self._unplaced: list[_Place] = []
        self._waiting: list[Callable] = []

        # Per lane: None is the main agent, any other is a subagent, by the ID of
        # the tool call that started it.
        self._open: dict[Optional[str], _Reply] = {}
        self._announced: dict[Optional[str], _Reply] = {}

        self._calls: dict[str, _Call] = {}  # by tool call ID, until they have ended
        self._ended: OrderedDict[str, _Call] = OrderedDict()  # without the app's context
        self._tasks: dict[str, Optional[str]] = {}  # running ones, with their tool call ID
        self._ended_tasks: OrderedDict[str, Optional[str]] = OrderedDict()
        # Background tasks that ended, and that the CLI may not have told the model yet.
        self._notices: dict[str, _Place] = {}
        # Those that only a `task_updated` told of. A turn can be about them also later.
        self._unannounced: OrderedDict[str, Optional[_Place]] = OrderedDict()
        self._heard: set[str] = set()  # those that a reply of this turn can be about

        self._last_event: dict[Optional[str], int] = {}
        self._clock = 0
        self._reset_turn()

    def _reset_turn(self) -> None:
        self._answered = False
        self._began_after_task = False
        self._heard = set()
        self._listed: set[str] = set()  # the prompts that the CLI says this turn answers
        self._tool_calls = 0
        self._counted: dict[Any, dict] = {}
        self._sent = dict.fromkeys(_COUNTS, 0)
        self._owed = dict.fromkeys(_COUNTS, 0)  # tokens seen and not yet on a span

    # Called by the wrappers. None of these raises into the app.

    def prompt(self, content: Any, uuid: Any = None) -> Optional[_Prompt]:
        """The app is about to send a prompt. `sent()` or `not_sent()` follows."""
        try:
            conversation, user = _current_ids()
            current = conversation, user
            if not conversation:
                previous, previous_user = current = self._current
                if previous_user in (None, user):
                    conversation = previous
            owner = _Owner(contextvars.copy_context(), conversation, user, self._may_send())
            prompt = _Prompt(content, uuid if isinstance(uuid, str) and uuid else None, owner, current, sent=False)
            self._last_event[None] = self._tick()
            self._pending.append(prompt)
            self._unanswered.append(prompt)
            return prompt
        except Exception as e:
            logger.debug(f"Failed to record a prompt: {e}")
            return None

    def sent(self, prompt: Optional[_Prompt]) -> None:
        if prompt is not None:
            prompt.sent = True
            self._current = prompt.current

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
            elif _is(message, "SystemMessage"):
                self._on_system(message)
        except Exception as e:
            logger.debug(f"Failed to record a Claude Agent SDK message: {e}")

    def close(self, error: Optional[BaseException] = None) -> None:
        """Nothing more will come: record what is left, unanswered prompts included."""
        try:
            failure = (type(error).__name__, str(error)) if error else None
            self._decide()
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
            agent = None
            if block["name"] in ("Agent", "Task"):
                agent = block["input"].get("subagent_type") if isinstance(block["input"], dict) else None
                agent = str(agent or "subagent")
            self._calls[block["id"]] = _Call(agent, reply.place)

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
                    reply.has_results
                    or reply.before_notice
                    or (reply.usage and _counts(usage) and _counts(usage) != reply.usage)
                )
            if same:
                return reply
            if reply.before_notice and _counts(usage) == reply.usage:
                # It can be one message still, and then its tokens count once.
                reply = _Reply(id=message_id, counted_as=reply.counted_as)
                self._begin(lane, reply)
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
        place = self._place(lane)
        for result in results:
            call = self._calls.get(result["tool_use_id"])
            if call is not None:
                call.returned = True
                if not call.running:
                    self._end_call(result["tool_use_id"])

        def write():
            if not place.owner.may_send:
                return
            span = self._tracer.start_span(TOOL_RESULT_SPAN, start_time=now, attributes=place.attributes)
            _stamp_decisions(span)
            if lane is not None:
                _set(span, "gen_ai.agent.name", self._agent_name(lane))
            _set(span, "llm.prompts.0.role", "tool")
            _set(span, "llm.prompts.0.content", _content(results))
            span.end(end_time=now)

        self._run(place, write)

    def _on_system(self, message: Any) -> None:
        """The CLI's tasks: subagents, and commands that run in the background."""
        data = getattr(message, "data", None)
        subtype = getattr(message, "subtype", None)
        if not isinstance(data, dict) or not data.get("task_id"):
            return
        task = data["task_id"]
        if subtype == "task_started":
            self._tasks[task] = data.get("tool_use_id")
            if data.get("tool_use_id") in self._calls:
                self._calls[data["tool_use_id"]].running = True
            return
        patch = data.get("patch")
        ended = subtype == "task_updated" and isinstance(patch, dict) and patch.get("status") in _TASK_HAS_ENDED
        if not ended and subtype != "task_notification":
            return
        # Most are reported by both messages, and another turn can come between them.
        is_repeated = bool(self._ended_tasks.get(task))
        tool_use_id = self._ended_tasks.get(task) or data.get("tool_use_id") or self._tasks.get(task)
        self._tasks.pop(task, None)
        self._ended_tasks[task] = tool_use_id
        if len(self._ended_tasks) > _MAX_ENDED:
            self._ended_tasks.popitem(last=False)
        call = self._calls.get(tool_use_id)
        if call is not None and not call.returned:
            call.running = False  # not in the background: its result comes next
            return
        call = call or self._ended.get(tool_use_id)
        if call is not None:
            if is_repeated and not call.in_background:
                return
            call.in_background = True
        # The CLI tells the model, in the turn that is going on or in one of its own. In the
        # first case some versions tell the app only with a `task_updated`.
        if None in self._open:
            self._open[None].before_notice = True
        self._notices[task] = call.place if call else _Place(None, self._anyone)
        if subtype == "task_notification":
            self._unannounced.pop(task, None)
        elif not is_repeated:
            self._unannounced[task] = None  # its owner is set when the notice is dropped
            if len(self._unannounced) > _MAX_ENDED:
                self._unannounced.popitem(last=False)
        if tool_use_id in self._calls:
            self._end_call(tool_use_id)

    def _end_call(self, tool_use_id: str) -> None:
        """Forget the call and with it the app's context. Only who made it is kept, for
        a subagent or a task that is mentioned later."""
        call = self._calls.pop(tool_use_id)
        self._last_event.pop(tool_use_id, None)
        self._ended[tool_use_id] = call
        if len(self._ended) > _MAX_ENDED:
            self._ended.popitem(last=False)

        def forget():
            full, call.place = call.place, _Place(None, call.place.owner.without_context())
            for task, place in self._notices.items():
                if place is full:
                    self._notices[task] = call.place

        self._run(call.place, forget)
        self._end_calls_of(tool_use_id)

    def _end_calls_of(self, lane: Optional[str]) -> None:
        """This agent has stopped, so calls without a result, as after an interrupt, get none."""
        for tool_use_id in [name for name, call in self._calls.items() if call.place.lane == lane]:
            if tool_use_id in self._calls and not self._calls[tool_use_id].running:
                self._end_call(tool_use_id)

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
        self._listed |= _prompt_uuids(message)
        self._decide(message)
        self._finish(failure, extra)

        taken = self._listed_prompts()
        kind = _origin(message)
        if not taken and kind in (None, "human"):
            # At least the oldest is answered. Whether the others were taken into
            # this turn or start the next one depends on the CLI's version.
            sent = [prompt for prompt in self._unanswered if prompt not in self._pending]
            taken = [prompt for prompt in sent if prompt.maybe_answered]
            oldest = [prompt for prompt in sent if not prompt.maybe_answered][:1]
            if kind is None and self._began_after_task:
                # The CLI may have started this turn by itself. Then the next one answers it.
                for prompt in oldest:
                    prompt.maybe_answered = True
            else:
                taken += oldest
        self._unanswered = [prompt for prompt in self._unanswered if prompt not in taken]
        self._end_calls_of(None)
        if kind in (None, "human", "task-notification"):  # others are not told about them
            for notice in self._heard:
                place = self._notices.pop(notice, None)
                if place is not None and notice in self._unannounced:
                    self._unannounced[notice] = place
        self._record_prompts([prompt for prompt in self._pending if prompt in taken])
        self._pending = [prompt for prompt in self._pending if prompt not in taken]
        self._reset_turn()

    # Replies

    def _begin(self, lane: Optional[str], reply: _Reply) -> None:
        self._close(lane)
        if lane is None:
            self._ask(reply)
            self._answered = True
        reply.place = self._place(lane)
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
            self._last_event[reply.place.lane] = reply.end

    def _listed_prompts(self) -> list[_Prompt]:
        return [prompt for prompt in self._unanswered if prompt.uuid in self._listed]

    def _ask(self, reply: _Reply) -> None:
        """Which prompts a new reply answers, and so whose it is.

        Requests of several users can share a client, and the CLI does not always say
        what it answers, or only at the end of the turn. Prompts that were sent while
        it was busy are answered together or one by one, depending on its version.
        """
        self._heard |= set(self._notices)
        if not self._answered:
            self._began_after_task = bool(self._heard)
        if self._undecided:
            return
        listed = self._listed_prompts() if not self._answered else []
        asked = listed + [prompt for prompt in self._unanswered if not listed or not prompt.uuid]
        owners = [self._owner] if self._answered else []
        owners += self._notified()
        # A turn can be the CLI's own, also when a prompt is waiting. Newer SDKs say so in
        # its result. With older ones it can be after a background task.
        after_task = bool(self._heard or self._tasks)
        if not self._answered and not listed and (not asked or _RESULT_HAS_ORIGIN or after_task):
            owners.append(self._anyone)
        owners += [prompt.owner for prompt in asked]
        # Then the prompt is not on its reply, also if it has the same sender.
        is_unsure = not listed and any(
            after_task or (_RESULT_HAS_ORIGIN and prompt.uuid and prompt.uuid not in self._listed)
            for prompt in asked
            if prompt in self._pending
        )
        if is_unsure or len({owner.key for owner in owners if owner is not None}) > 1:
            self._undecided = True
            self._first_undecided = reply
            self._known_before = self._answered
            return
        self._set_owner(owners)
        reply.prompts = self._fit(self._take(asked))

    def _notified(self) -> list[_Owner]:
        """Whose background tasks a reply of this turn can be about."""
        owners = [self._notices[notice].owner for notice in self._heard if notice in self._notices]
        # Without an owner yet it is this turn's own.
        owners = [owner for owner in owners if owner is not None]
        # The sender of the last turn still has the app's context.
        return [self._owner if self._owner and owner.key == self._owner.key else owner for owner in owners]

    def _set_owner(self, owners: list) -> None:
        self._owner = _shared(owners) or self._owner
        self._anyone = _shared([self._anyone, self._owner])

    def _decide(self, result: Any = None) -> None:
        """Settle whose turn it was, now that it has ended or nothing more will come."""
        if not self._undecided:
            return
        kind = _origin(result)
        injected = kind not in (None, "human")
        listed = self._listed_prompts()
        if listed or injected:
            asked = listed + [prompt for prompt in self._unanswered if not prompt.uuid]
        else:
            asked = self._unanswered
        owners = [self._owner] if self._known_before else []
        if kind in (None, "human", "task-notification"):
            owners += self._notified()
            if owners and not listed and kind != "human":
                owners += [place.owner for place in self._unannounced.values() if place]
        # Who the CLI goes on for by itself is known only after a background task.
        if injected:
            can_be_anyones = not owners
        elif kind is None and not listed and not self._known_before:
            can_be_anyones = result is None or (bool(self._tasks) and not owners)
        else:
            can_be_anyones = False
        if can_be_anyones or not (owners or asked):
            owners.append(self._anyone)
        owners += [prompt.owner for prompt in asked]
        self._set_owner(owners or [prompt.owner for prompt in self._unanswered])

        prompts = []
        if injected:
            asked = listed  # the others can still be answered in a turn of their own
        if not self._owner.mixed:
            prompts = self._fit(self._take(asked))
        elif not injected:
            self._record_prompts(self._take(asked))

        self._first_undecided.prompts = prompts
        self._first_undecided = None
        self._undecided = False
        for place in self._unplaced:
            self._settle(place, self._owner)
        waiting, self._unplaced, self._waiting = self._waiting, [], []
        for write in waiting:
            write()

    def _take(self, asked: list[_Prompt]) -> list[_Prompt]:
        """Those of them that are not on a span yet."""
        taken = [prompt for prompt in self._pending if prompt in asked]
        self._pending = [prompt for prompt in self._pending if prompt not in asked]
        return taken

    def _fit(self, prompts: list[_Prompt]) -> list[_Prompt]:
        """Those that fit on the span of their reply. The ones before get their own."""
        rest = max(len(prompts) - _MAX_PROMPTS, 0)
        self._record_prompts(prompts[:rest])
        return prompts[rest:]

    def _record_prompts(self, prompts: list[_Prompt], failure=None, with_usage: bool = False) -> None:
        """Prompts that are on no reply, each owner's on a span of their own."""
        for _, group in groupby(prompts, key=lambda prompt: prompt.owner.key):
            while own := list(islice(group, _MAX_PROMPTS)):
                reply = _Reply(prompts=own, end=self._tick(), place=_Place(None))
                reply.start = reply.end - _MS
                self._settle(reply.place, own[-1].owner)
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
        self._write(reply, failure or (reply.error and (str(reply.error), "")), extra or {}, last)

    def _write(self, reply: _Reply, failure, extra: dict, last: bool, with_usage: bool = True) -> None:
        # Counted now, in the order of the replies, even if the span has to wait.
        usage = {}
        # Moda would show a span without any message as a tool call.
        if reply.place.lane is None and with_usage and (reply.blocks or reply.prompts or failure):
            usage = self._take_usage(last or reply.usage_is_final)

        def write():
            place = reply.place
            if not (reply.blocks or reply.prompts or failure):
                return
            send_content = place.owner.may_send
            attributes = {
                "gen_ai.system": "Anthropic",
                # A subagent, a fallback or `set_model()` can use another model than the options.
                "gen_ai.request.model": reply.model or _option_model(self._options),
                "gen_ai.response.model": reply.model,
                **place.attributes,
            }
            if send_content:
                # Moda adds the variables of `set_prompt()` to a span that starts with this.
                attributes["llm.request.type"] = "chat"
            span = self._tracer.start_span(
                CHAT_SPAN,
                kind=SpanKind.CLIENT,
                start_time=reply.start,
                attributes={name: _clean(value) for name, value in attributes.items() if value},
            )
            try:
                span.set_attribute("llm.request.type", "chat")
                _stamp_decisions(span, prompt_version=True)
                _set(span, "gen_ai.response.id", reply.id)
                if reply.stop_reason:
                    span.set_attribute("gen_ai.response.finish_reasons", [_clean(str(reply.stop_reason))])
                if place.lane is not None:
                    _set(span, "gen_ai.agent.name", self._agent_name(place.lane) if send_content else "subagent")
                _write_usage(span, usage)
                for name, value in extra.items():
                    _set(span, name, value)
                prompts = [prompt.content for prompt in reply.prompts if prompt.owner.may_send]
                for i, content in enumerate(_contents(prompts)):
                    _set(span, f"llm.prompts.{i}.role", "user")
                    _set(span, f"llm.prompts.{i}.content", content)
                if send_content and reply.blocks:
                    _set(span, "llm.completions.0.role", "assistant")
                    _set(span, "llm.completions.0.content", _content(reply.blocks))
                if failure:
                    # An error message can repeat the prompt or the CLI's output.
                    span.set_status(
                        Status(StatusCode.ERROR, _clean(_cut(failure[1], _MAX_ERROR)) if send_content else None)
                    )
                    _set(span, "error.type", failure[0])
                else:
                    span.set_status(Status(StatusCode.OK))
            finally:
                span.end(end_time=max(reply.end, reply.start))

        self._run(reply.place, write)

    # Tokens

    def _count(self, reply: _Reply) -> None:
        """Add what this message used and has not been counted for."""
        counted = self._counted.setdefault(reply.id or reply.counted_as, {})
        for name, count in reply.usage.items():
            self._owed[name] += max(count - counted.get(name, 0), 0)
            counted[name] = max(count, counted.get(name, 0))

    def _count_announced(self) -> None:
        """Count a message that ended before its first content."""
        reply = self._announced.pop(None, None)
        self._announced.clear()
        if reply is not None:
            self._count(reply)

    def _take_usage(self, output_is_known: bool) -> dict:
        """What was used and is on no span yet."""
        # Until a message is complete its output count is a placeholder.
        now = {name: self._owed[name] for name in _COUNTS if name != _OUTPUT or output_is_known}
        for name, count in now.items():
            self._owed[name] -= count
            self._sent[name] += count
        return now

    # Who and when

    def _place(self, lane: Optional[str]) -> _Place:
        """Where a span that starts now belongs."""
        place = _Place(lane)
        # A subagent can go on after its turn, and still belongs to who started it.
        call = self._calls.get(lane) or self._ended.get(lane)
        owner = call.place.owner if call else None
        if owner is None and self._undecided:
            self._unplaced.append(place)
        else:
            # The reader's own context is used only if no prompt was seen, because the
            # client was connected before Moda started.
            reader = _Owner(contextvars.copy_context(), *_current_ids(), self._may_send())
            self._settle(place, owner or self._owner or reader)
        return place

    def _settle(self, place: _Place, owner: _Owner) -> None:
        conversation = owner.conversation or self._session
        attributes = {
            "moda.conversation_id": conversation,
            "moda.user_id": owner.user,
            "moda.message_order": _next_order(conversation or f"recorder-{id(self)}"),
            "claude_agent.session_id": self._session,
            "claude_agent.parent_tool_use_id": place.lane,
        }
        place.owner = owner
        place.attributes = {name: _clean(value) for name, value in attributes.items() if value}

    def _run(self, place: _Place, write: Callable) -> None:
        """Write a span in the context of its owner, which has the app's span and
        experiment decisions, once that is known."""

        def run():
            place.owner.context.copy().run(write)

        if place.owner is None:
            self._waiting.append(run)
        else:
            run()

    def _agent_name(self, lane: str) -> str:
        call = self._calls.get(lane) or self._ended.get(lane)
        return call and call.agent or "subagent"

    def _may_send(self) -> bool:
        """Whether text may be sent for the current request."""

        if content_is_on():
            return True

        def check():
            if context_api.get_value("association_properties") is not None:
                # Moda applies its content allowlist when a span starts, also over what
                # an earlier one left. This one is never ended, so it is never sent.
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


# Whether a result says that the CLI started the turn by itself.
_RESULT_HAS_ORIGIN = "origin" in getattr(getattr(claude_agent_sdk, "ResultMessage", None), "__dataclass_fields__", ())


def _origin(result: Any) -> Optional[str]:
    """What started this turn: "human", or what the CLI goes on by itself for, such as
    "task-notification" or "channel". None if it does not say."""
    origin = getattr(result, "origin", None)
    if not isinstance(origin, dict):
        return None
    # Scheduled prompts are "task-notification" too, and only their subkind tells.
    return origin.get("subkind") or origin.get("kind")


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


def _write_usage(span, usage: dict) -> None:
    if not any(usage.values()):
        return
    # Moda's input count includes the cached tokens, which are also sent apart.
    total_input = usage[_INPUT] + usage[_CACHE_READ] + usage[_CACHE_WRITE]
    span.set_attribute("gen_ai.usage.input_tokens", total_input)
    span.set_attribute("gen_ai.usage.cache_read.input_tokens", usage[_CACHE_READ])
    span.set_attribute("gen_ai.usage.cache_creation.input_tokens", usage[_CACHE_WRITE])
    if _OUTPUT in usage:
        span.set_attribute("gen_ai.usage.output_tokens", usage[_OUTPUT])
    span.set_attribute("llm.usage.total_tokens", total_input + usage.get(_OUTPUT, 0))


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


def _contents(contents: list) -> list[str]:
    """Several on one span, which together have the limit of one."""
    encoded = [_content(content) for content in contents]
    left = _MAX_CONTENT
    # The shortest first: what they leave of their share is for the longer ones.
    order = sorted(range(len(encoded)), key=lambda i: _size(encoded[i]))
    for n, i in enumerate(order):
        share = left // (len(order) - n)
        if _size(encoded[i]) > share:
            encoded[i] = _content(contents[i], share)
        left = max(left - _size(encoded[i]), 0)
    return encoded


def _content(content: Any, limit: int = _MAX_CONTENT) -> str:
    """Plain text as it is, anything else as a JSON list of blocks."""
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        if content[0].get("type") == "text" and isinstance(content[0].get("text"), str):
            content = content[0]["text"]
    if isinstance(content, str):
        content = _cut(content, limit)
        if not content.lstrip().startswith("["):
            return content
        content = [{"type": "text", "text": content}]  # or it could be read as a list of blocks
    encoded = _json(content)
    # Cut the texts inside, so that what is left is still valid.
    for part in (4, 40, 400):
        if _size(encoded) <= limit:
            return encoded
        encoded = _json(_shorten(content, limit // part))
    if _size(encoded) > limit:
        encoded = _json([{"type": "text", "text": _cut(encoded, limit // 4)}])
    return encoded


def _shorten(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _cut(value, limit)
    if isinstance(value, list):
        return [_shorten(item, limit) for item in value]
    if isinstance(value, dict):
        source = value.get("source")
        data = source.get("data") if isinstance(source, dict) else None
        if isinstance(data, str) and _size(data) > limit:  # part of a file is of no use
            kind = source.get("media_type") or value.get("type")
            return {"type": "text", "text": f"[{kind} left out: {_size(data):,} bytes]"}
        return {name: _shorten(item, limit) for name, item in value.items()}
    return value


def _cut(text: str, limit: int) -> str:
    size = _size(text)
    if size <= limit:
        return text
    kept = text.encode("utf-8", "replace")[:limit].decode("utf-8", "ignore")
    return f"{kept}… [{size - limit:,} more bytes left out]"


def _size(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8", "replace"))


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _clean(value: Any) -> Any:
    """Half a surrogate pair would make the exporter drop the whole batch."""
    return value.encode("utf-8", "replace").decode("utf-8") if isinstance(value, str) else value


def _set(span, name: str, value: Any) -> None:
    if value is not None and value != "":
        span.set_attribute(name, _clean(value))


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
