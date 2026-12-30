"""A stand-in for the Claude Code process, one level below the SDK.

The tests give it the JSON lines that the real CLI prints, so the messages they
check are parsed by, and are instances of, the installed SDK's own classes.
"""

import asyncio
import inspect
import json

from claude_agent_sdk._internal.client import InternalClient

# Older SDKs give the prompt of `query()` on the command line, not as a message.
TEXT_PROMPT_IS_ARGUMENT = "is_streaming = not isinstance(prompt, str)" in inspect.getsource(InternalClient)

SESSION = "sess-1"
MODEL = "claude-sonnet-4-5-20250929"


class FakeCLI:
    """Plays `turns[i]` when the i-th prompt arrives. An exception in a turn is raised."""

    turns: list = []

    def __init__(self, prompt=None, options=None, **_):
        self._prompt_is_argument = isinstance(prompt, str) and TEXT_PROMPT_IS_ARGUMENT
        self._lines = asyncio.Queue()
        self._left = list(self.turns)
        self._closed = False

    async def connect(self):
        if self._prompt_is_argument:
            self._play()
            self._lines.put_nowait(None)

    def _play(self):
        if self._left:
            for line in self._left.pop(0):
                self._lines.put_nowait(line)

    async def write(self, data):
        for line in data.splitlines():
            message = json.loads(line)
            if message["type"] == "control_request":
                response = {"subtype": "success", "request_id": message["request_id"], "response": {}}
                self._lines.put_nowait({"type": "control_response", "response": response})
            elif message["type"] == "user":
                self._play()

    async def read_messages(self):
        while (line := await asyncio.wait_for(self._lines.get(), timeout=5)) is not None:
            if isinstance(line, Exception):
                raise line
            yield line

    async def end_input(self):
        self._lines.put_nowait(None)

    async def close(self):
        self._closed = True
        self._lines.put_nowait(None)

    def is_ready(self):
        return not self._closed


def usage(input, cache_read, cache_write, output):
    return {
        "input_tokens": input,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
        "output_tokens": output,
    }


def text(value):
    return {"type": "text", "text": value}


def thinking(value):
    return {"type": "thinking", "thinking": value, "signature": "sig"}


def tool_use(id, name="Bash", **input):
    return {"type": "tool_use", "id": id, "name": name, "input": input}


def init():
    return {"type": "system", "subtype": "init", "session_id": SESSION, "model": MODEL}


def assistant(id, *blocks, tokens=None, stop=None, parent=None, model=MODEL, **extra):
    return {
        "type": "assistant",
        "session_id": SESSION,
        "uuid": f"{id}-uuid",
        "parent_tool_use_id": parent,
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "stop_reason": stop,
            "content": list(blocks),
            "usage": tokens,
        },
        **extra,
    }


def user(content, parent=None):
    return {
        "type": "user",
        "session_id": SESSION,
        "uuid": "user-uuid",
        "parent_tool_use_id": parent,
        "message": {"role": "user", "content": content},
    }


def tool_result(id, content, is_error=None, parent=None):
    return user([{"type": "tool_result", "tool_use_id": id, "content": content, "is_error": is_error}], parent)


def result(tokens=None, **extra):
    return {
        "type": "result",
        "subtype": "success",
        "duration_ms": 9,
        "duration_api_ms": 8,
        "is_error": False,
        "num_turns": 2,
        "session_id": SESSION,
        "total_cost_usd": 0.01,
        "usage": tokens,
        "stop_reason": "end_turn",
        "uuid": "result-uuid",
        **extra,
    }


def event(kind, parent=None, **fields):
    return {
        "type": "stream_event",
        "uuid": "event-uuid",
        "session_id": SESSION,
        "parent_tool_use_id": parent,
        "event": {"type": kind, **fields},
    }


def message_start(id, tokens):
    return event("message_start", message={"id": id, "model": MODEL, "usage": tokens})


def text_delta(value):
    return event("content_block_delta", index=0, delta={"type": "text_delta", "text": value})


def message_delta(output, stop="end_turn"):
    return event("message_delta", delta={"stop_reason": stop}, usage={"output_tokens": output})
