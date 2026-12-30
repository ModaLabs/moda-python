"""Turn snapshots (`moda_turn_snapshot.v1`): what an agent's turn started from."""

from __future__ import annotations

import datetime
import functools
import json
import logging
import math
import os
import re
import sys
import threading
import uuid
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from moda.turn_snapshot import _upload
from moda.turn_snapshot._canonical import (
    MAX_DEPTH,
    MAX_SAFE_INTEGER,
    canonical_json,
    sha256_hex,
    tool_schema_hash,
    utf16_length,
)
from moda.turn_snapshot._inputs import DirectTool, direct_tools, input_schema, json_text, one_line, why

logger = logging.getLogger("moda.turn_snapshot")

SCHEMA = "moda_turn_snapshot.v1"
MAX_SNAPSHOT_BYTES = 64 * 1024
MAX_INLINE_STATE_FIELD_BYTES = 8 * 1024
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOOLS = 2000
MAX_TOOL_LISTS = 500
#: Limits on text count UTF-16 code units, as ingest does.
MAX_ID_CHARS = 512
MAX_COMMIT_CHARS = 64
#: Ingest refuses state nested deeper than this, counting `state` itself as level 0.
MAX_STATE_DEPTH = 64
#: Recalls waiting for their conversation's next capture, at most.
MAX_WAITING_RECALLS = 1000
_JSON = "application/json"
#: The types ingest accepts in an `artifact_ref`, which have no parameters.
_MIME_TYPE = re.compile(r"[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,127}")

# Shared by every recorder and tool list, so that a forked child can replace them:
# a thread that does not exist there may have held one.
_lock = threading.Lock()
_hashing = threading.Lock()


def _after_fork_in_child() -> None:
    global _lock, _hashing
    _lock = threading.Lock()
    _hashing = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class _ToolList(_upload.Shared):
    """A recorded tool list. Hashing it waits for the first snapshot that needs it, on a worker thread."""

    def __init__(self, provider: str, name: str, text: str, count: int) -> None:
        self.provider = provider
        self.name = name
        self.text = text
        # The text, the file made from it, and about 256 bytes for the name and hash kept per tool.
        self.size = sys.getsizeof(provider) + sys.getsizeof(name) + 2 * sys.getsizeof(text) + 256 * count
        self._read: Optional[Tuple[str, bytes, List[Tuple[str, str]]]] = None

    def read(self) -> Tuple[str, bytes, List[Tuple[str, str]]]:
        """The file's sha256 and bytes, and each tool's name and schema hash."""
        with _hashing:
            if self._read is None:
                items = json.loads(self.text)
                content = canonical_json(items).encode("utf-8")
                tools: List[Tuple[str, str]] = []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("slug") or item.get("name")
                    if isinstance(name, str) and name:
                        tools.append((name, _schema_hash(item.get("description"), input_schema(item))))
                self._read = (sha256_hex(content), content, tools)
            return self._read


class _Turn(NamedTuple):
    """Everything a snapshot needs, copied while `capture` ran."""

    head: Dict[str, Any]
    tools: List[Tuple[DirectTool, str]]  # with its source
    tool_lists: List[_ToolList]
    memory: Optional[Dict[str, Any]]
    state: Optional[List[Tuple[str, str]]]  # key, JSON text

    def size(self) -> int:
        """The memory it holds while it waits, without the tool lists, which snapshots share."""
        texts: List[Any] = [*self.head.values()]
        for tool, source in self.tools:
            texts += (*tool, source)
        for field in self.state or ():
            texts += field
        if self.memory is not None:
            texts += (self.memory["query"], *self.memory["ids"], *self.memory["scores"])
        return sum(map(sys.getsizeof, texts))


class TurnSnapshots:
    """Records what each turn of an agent started from, so Moda can replay it.

        snapshots = moda.TurnSnapshots("code-review", commit=os.environ["GIT_SHA"])
        snapshots.capture(turn_id, tools=tools, state={"plan": "trial"})

    Create one per agent and keep it. Every method returns at once, without
    waiting for the network, and is safe to call from any thread or asyncio
    task. No method raises for a failure or changes what it is given: failures
    go to `on_error`. Call `moda.flush()` before a short-lived process exits.
    """

    def __init__(
        self,
        harness: str,
        *,
        commit: Optional[str] = None,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        state_artifact_keys: Iterable[str] = (),
        tool_source: Optional[Callable[[str], Optional[str]]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        timeout: float = 10.0,
    ) -> None:
        """
        Args:
            harness: The agent's name, recorded on every snapshot.
            commit: The agent's own version, normally its deployed git commit. At most 64 characters.
            api_key: Defaults to the headers or key of the first `moda.init`, as the traces do, and before
                it runs to MODA_API_KEY. Required for another endpoint, or with a custom exporter.
            endpoint: Any http(s) value `moda.init` takes. Defaults to the one it uses. As there,
                MODA_BASE_URL wins.
            state_artifact_keys: `state` keys always sent as a separate file, whatever their size.
            tool_source: Names where an offered tool comes from. Defaults to "native".
            on_error: Receives every failure, usually on a background thread. Defaults to a log warning.
            timeout: Seconds a request may go without progress. A failed request is tried once more.
        """
        self._on_error = on_error if callable(on_error) else None
        self._harness = harness if isinstance(harness, str) else ""
        self._api_key = api_key
        self._endpoint = endpoint
        self._tool_source = tool_source
        self._timeout = float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else 10.0
        self._tool_lists: Dict[Tuple[str, str], _ToolList] = {}
        self._recalls: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._reported: set[str] = set()
        self._always_files: frozenset[str] = frozenset()
        self._commit = ""
        try:
            keys = [state_artifact_keys] if isinstance(state_artifact_keys, str) else state_artifact_keys
            self._always_files = frozenset(keys)
        except TypeError:
            self._report("Moda turn snapshot state_artifact_keys must be a list of names; ignoring it")
        if isinstance(commit, str) and utf16_length(commit) <= MAX_COMMIT_CHARS:
            self._commit = commit
        elif commit is not None:
            self._report("Moda turn snapshot commit must be text of at most 64 characters; sending an empty commit")
        self._usable = bool(self._harness.strip()) and utf16_length(self._harness) <= MAX_ID_CHARS
        if not self._usable:
            self._report("Moda turn snapshots need a harness name of at most 512 characters; nothing will be sent")

    # ------------------------------------------------------------------ public

    def capture(
        self,
        turn_id: str,
        *,
        conversation_id: Optional[str] = None,
        tools: Any = None,
        state: Optional[Mapping[str, Any]] = None,
        continuation: bool = False,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
    ) -> None:
        """Record the start of a turn. Call it before the turn's first model call.

        The inputs are copied before this returns, so changing them afterwards is fine.

        Args:
            turn_id: Your own ID for this turn.
            conversation_id: Defaults to `moda.conversation_id`. It must be the one on the turn's traces.
            tools: What the model is offered: the list you pass to OpenAI or Anthropic, or MCP tools.
            state: What the agent's behavior depends on, by name. Moda stores it as it is.
            continuation: True for a later step of a turn that already has a snapshot.
            trace_id: The turn's trace in Moda, as hex. Leave it out if the trace has not started:
                a snapshot naming another trace is never matched to the turn.
            span_id: The span the turn runs in, as hex.
        """
        try:
            target = self._target()
            if target is None:
                return
            head: Dict[str, Any] = {"schema": SCHEMA, "harness": self._harness}
            head["conversationId"] = self._conversation(conversation_id)
            head["turnId"] = _identifier(turn_id, "turn_id")
            for field, name, value in (("traceId", "trace_id", trace_id), ("spanId", "span_id", span_id)):
                if value:
                    head[field] = _identifier(value, name)
            head["continuation"] = continuation is True
            now = datetime.datetime.now(datetime.timezone.utc)
            head["occurredAt"] = now.isoformat(timespec="milliseconds").replace("+00:00", "Z")
            head["commit"] = self._commit
            offered = [(tool, self._source(tool.name)) for tool in direct_tools(tools, self._report)]
            fields = self._copy_state(state)
            with _lock:
                memory = self._recalls.pop(head["conversationId"], None)
                lists = list(self._tool_lists.values())
            turn = _Turn(head, offered, lists, memory, fields)
            if not _upload.background.submit(
                lambda: self._send(turn, target), turn.size(), urgent=True, shared=lists
            ):
                raise _Skipped("too much is waiting to be sent, or no thread can be started")
        except _Skipped as error:
            self._report(f"Moda turn snapshot skipped: {error}")
        except Exception as error:
            self._report(f"Moda turn snapshot skipped: {why(error)}", error)

    def record_tool_list(self, provider: str, name: str, tools: Sequence[Any]) -> None:
        """Remember everything a tool server or toolkit offers, for every later capture.

        For tools the model can reach without being offered them directly, such
        as an MCP server's full `tools/list`. The list is sent once, not per turn.
        Recording the same provider and name again replaces it, unless the new
        list cannot be read.
        """
        try:
            if not (isinstance(provider, str) and provider and isinstance(name, str) and name):
                raise _Skipped("it needs a provider and a name")
            if not isinstance(tools, (list, tuple)):
                raise _Skipped("the tools must be a list")
            text = json_text(tools, tool_list=True)
            with _lock:
                known = self._tool_lists.get((provider, name))
            if known is not None and known.text == text:
                return
            if _inspect(json.loads(text))[0] > MAX_DEPTH:  # it could not be hashed later
                raise _Skipped(f"nested deeper than {MAX_DEPTH} levels")
            with _lock:
                self._tool_lists[(provider, name)] = _ToolList(provider, name, text, len(tools))
        except Exception as error:
            cause = str(error) if isinstance(error, _Skipped) else why(error)
            self._report(f"Moda tool list not recorded: {cause}", error)

    def record_recall(
        self, query: str, ids: Sequence[str], scores: Sequence[float], *, conversation_id: Optional[str] = None
    ) -> None:
        """Remember a memory lookup for the conversation's next capture only.

        `scores` has one finite number per ID: ingest refuses a snapshot without them.
        """
        try:
            conversation = self._conversation(conversation_id)
            if not isinstance(query, str) or isinstance(ids, (str, bytes)):
                raise _Skipped("it needs a query and a list of ids")
            names, numbers = [str(item) for item in ids], [float(score) for score in scores]
            if len(names) != len(numbers) or not all(map(math.isfinite, numbers)):
                raise _Skipped("scores must be finite numbers, one per id")
            memory = {"query": query, "ids": names, "scores": numbers}
            with _lock:
                self._recalls.pop(conversation, None)
                self._recalls[conversation] = memory
                while len(self._recalls) > MAX_WAITING_RECALLS:
                    self._recalls.popitem(last=False)
        except Exception as error:
            cause = str(error) if isinstance(error, _Skipped) else why(error)
            self._report(f"Moda recall not recorded: {cause}", error)

    def upload_media(
        self, data: bytes, content_type: str, *, file_name: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Store a file and return an `artifact_ref` block that refers to it.

        Put the block in the copy of the message that is recorded in Moda, never
        in the request to the model provider, which does not know it. Base64
        files inside traced OpenAI and Anthropic calls are captured already,
        when content tracing is on. The upload runs in the background, so the block is
        returned before it finishes. None when the file cannot be sent: not
        bytes, empty, over 16 MiB, or already refused by Moda.
        """
        try:
            target = self._target()
            if target is None:
                return None
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise _Skipped("the data must be bytes")
            content = bytes(data)
            if not 0 < len(content) <= MAX_FILE_BYTES:
                raise _Skipped(f"{len(content)} bytes is outside the limit of 1 to {MAX_FILE_BYTES}")
            kind = content_type.partition(";")[0].strip().lower() if isinstance(content_type, str) else ""
            if not _MIME_TYPE.fullmatch(kind):
                raise _Skipped("it needs a content type such as image/png")
            sha256 = sha256_hex(content)
            if not target.upload(sha256, content, kind, self._report_error, self._timeout):
                return None
            block = {"type": "artifact_ref", "sha256": sha256, "mime_type": kind, "size_bytes": len(content)}
            if isinstance(file_name, str) and file_name:
                block["name"] = file_name
            return block
        except Exception as error:
            cause = str(error) if isinstance(error, _Skipped) else why(error)
            self._report(f"Moda media upload skipped: {cause}", error)
            return None

    def retry_pending(self) -> None:
        """Send files whose upload failed again, now. Captures and `flush` also do this."""
        try:
            target = self._target()
            if target is not None:
                target.retry(wait=False)
        except Exception as error:
            self._report(f"Moda retry failed: {why(error)}", error)

    def flush(self, timeout: float = _upload.FLUSH_SECONDS) -> bool:
        """Wait until everything recorded so far is sent. `moda.flush()` does this too.

        Returns False when something is still unsent after `timeout` seconds, or
        a file is kept for a retry. True means nothing is left to send or retry,
        not that Moda accepted it all: what was lost is reported to `on_error`.
        It blocks: from asyncio, use `await asyncio.to_thread(moda.flush)`.
        """
        return flush(timeout)

    # ---------------------------------------------------------------- failures

    def _report_error(self, error: Exception) -> None:
        try:
            if self._on_error is not None:
                self._on_error(error)
            else:
                logger.warning("%s", error)
        except Exception:
            pass  # the callback's own failure must not reach the app either

    def _report(self, message: str, cause: Optional[BaseException] = None) -> None:
        error = RuntimeError(message)
        if not isinstance(cause, _Skipped):
            error.__cause__ = cause
        self._report_error(error)

    # ------------------------------------------------------- reading the inputs

    def _target(self) -> Optional[_upload.Ingest]:
        """Where to send, as `moda.init` would resolve it now. None when nothing should be sent."""
        if not self._usable or _disabled():
            return None
        try:
            traces_to, trace_headers = _trace_exporter()
            from_environment = os.getenv("MODA_BASE_URL") or os.getenv("TRACELOOP_BASE_URL")
            if traces_to == "" and not (self._api_key and (from_environment or self._endpoint)):
                raise ValueError(
                    "Moda turn snapshots need their own api_key and endpoint: "
                    "moda.init got a custom exporter or processor, so where the traces go is unknown"
                )
            base = _upload.ingest_base(from_environment or self._endpoint or traces_to or _default_endpoint())
            if not self._api_key:
                # Another key may belong to another tenant, so use what the traces are sent with, and
                # only where they are sent. Before moda.init, that is what the environment says.
                if traces_to and not _same_ingest(base, traces_to):
                    raise ValueError(
                        "Moda turn snapshots need their own api_key: they go to another endpoint than the traces"
                    )
                if trace_headers and (traces_to or from_environment or not self._endpoint):
                    return _upload.ingest_for(base, _checked(trace_headers))
            # After moda.init, a key set in the environment since then is not the one the traces use.
            from_env = "" if traces_to else os.getenv("MODA_API_KEY") or os.getenv("TRACELOOP_API_KEY") or ""
            api_key = (self._api_key or from_env).strip()
            if not api_key:
                raise ValueError("Moda turn snapshots need an API key: pass api_key, or set MODA_API_KEY")
            if not api_key.isascii() or not api_key.isprintable():
                raise ValueError("Moda turn snapshots cannot use this API key: it has characters a header cannot hold")
            return _upload.ingest_for(base, {"Authorization": f"Bearer {api_key}"})
        except Exception as error:
            message = str(error) if isinstance(error, ValueError) else why(error)
            if message not in self._reported:  # a setup mistake is the same on every turn
                self._reported.add(message)
                self._report(message)
            return None

    @staticmethod
    def _conversation(explicit: Any) -> str:
        from traceloop.sdk.conversation import get_conversation_id

        return _identifier(explicit or get_conversation_id(), "conversation_id")

    def _source(self, name: str) -> str:
        try:
            source = self._tool_source(name) if self._tool_source is not None else None
            return source if isinstance(source, str) and source else "native"
        except Exception:
            return "native"

    def _copy_state(self, state: Any) -> Optional[List[Tuple[str, str]]]:
        if state is None:
            return None
        if not isinstance(state, Mapping):
            self._report("Moda turn snapshot state must be a dict; sending the snapshot without it")
            return None
        fields = []
        for key, value in list(state.items()):
            try:
                text = json_text(value)
            except Exception as error:
                self._report(
                    f'Moda turn snapshot state field "{one_line(key)}" is not JSON-serializable: {why(error)}', error
                )
                text = '{"$error":"unserializable"}'
            fields.append((str(key), text))
        return fields

    # ------------------------------------------------- building, on a worker

    def _send(self, turn: _Turn, target: _upload.Ingest) -> None:
        try:
            target.retry()
            body = self._build(turn, target)
            if body is None:
                return
            status, reason = target.request(
                "POST", "/v1/turn-snapshots", body.encode("utf-8"), {"Content-Type": _JSON}, self._timeout
            )
            if not 200 <= status < 300:
                self._report(f"Moda turn snapshot failed (HTTP {status}){reason and ': ' + reason}")
        except Exception as error:
            self._report(f"Moda turn snapshot failed: {_upload._describe(error)}", error)

    def _file(self, target: _upload.Ingest, sha256: str, content: bytes) -> None:
        """Upload content a snapshot refers to."""
        if len(content) > MAX_FILE_BYTES:
            self._report(f"Moda snapshot file exceeds {MAX_FILE_BYTES} bytes; recording only its sha256")
        else:
            target.upload(sha256, content, _JSON, self._report_error, self._timeout)

    def _build(self, turn: _Turn, target: _upload.Ingest) -> Optional[str]:
        tools = [
            _tool(tool.name, _schema_hash(tool.description, json.loads(tool.schema)), source, True)
            for tool, source in turn.tools
        ]
        offered = {tool["name"] for tool in tools}
        lists = []
        list_files: Dict[str, bytes] = {}
        for tool_list in turn.tool_lists:
            sha256, content, listed = tool_list.read()
            list_files[sha256] = content
            lists.append({"provider": tool_list.provider, "name": tool_list.name, "sha256": sha256})
            for name, schema_hash in listed:
                if name not in offered:
                    offered.add(name)
                    tools.append(_tool(name, schema_hash, f"{tool_list.provider}:{tool_list.name}", False))

        state: Dict[str, Any] = {}
        inline: List[Tuple[int, str, bytes]] = []

        files: Dict[str, bytes] = {}

        for key, text in turn.state or ():
            value = json.loads(text)
            try:
                content = canonical_json(value).encode("utf-8")
            except ValueError as error:
                self._report(f'Moda turn snapshot state field "{one_line(key)}" is not JSON-serializable: {error}')
                value = {"$error": "unserializable"}
                content = canonical_json(value).encode("utf-8")
            depth, exact = _inspect(value)
            if not exact:
                self._report(
                    f'Moda turn snapshot state field "{one_line(key)}" has an integer beyond 2^53, '
                    "which Moda stores rounded; send it as text to keep it exact"
                )
            if len(content) > MAX_INLINE_STATE_FIELD_BYTES or depth > MAX_STATE_DEPTH or key in self._always_files:
                state[key] = _reference(content)
                files[key] = content
            else:
                state[key] = value
                inline.append((len(content), key, content))

        inline.sort(key=lambda field: -field[0])
        # The Node SDK moves every field it needs to, even one smaller than its reference, and a replay
        # compares the two. Only when that cannot be sent do the small fields stay where they are.
        smaller = [field for field in inline if field[0] > len(canonical_json(_reference(field[2])))]
        for movable in (inline, smaller):
            body, kept_lists, moved = _fit(turn, tools, lists, state, movable)
            if body is not None:
                # Only what the snapshot refers to in the end is uploaded.
                for sha256 in dict.fromkeys(item["sha256"] for item in kept_lists):
                    self._file(target, sha256, list_files[sha256])
                for content in {**files, **moved}.values():
                    self._file(target, sha256_hex(content), content)
                return body
        self._report(f"Moda turn snapshot exceeds {MAX_SNAPSHOT_BYTES} bytes even when shortened; not sent")
        return None


def _reference(content: bytes) -> Dict[str, Any]:
    return {"$artifact": {"sha256": sha256_hex(content)}}


def _fit(
    turn: _Turn,
    tools: List[Dict[str, Any]],
    lists: List[Dict[str, Any]],
    fields: Mapping[str, Any],
    movable: List[Tuple[int, str, bytes]],
) -> Tuple[Optional[str], List[Dict[str, Any]], Dict[str, bytes]]:
    """The snapshot's text within the size limit, or None, the tool lists it kept, and the fields made files.

    Over the limit, in this order: drop memory, move state fields to files
    (`movable`, largest first), then shorten the tools, then the tool lists.
    """
    state = dict(fields)
    moved: Dict[str, bytes] = {}
    body: Dict[str, Any] = {**turn.head, "tools": tools[:MAX_TOOLS], "toolLists": lists[:MAX_TOOL_LISTS]}
    if turn.memory is not None:
        body["memory"] = turn.memory
    if turn.state is not None:
        body["state"] = state
    truncated: Dict[str, Any] = {}
    if len(tools) > MAX_TOOLS:
        truncated["tools"] = {"total": len(tools), "kept": MAX_TOOLS}
    if len(lists) > MAX_TOOL_LISTS:
        truncated["toolLists"] = {"total": len(lists), "kept": MAX_TOOL_LISTS}

    def text_and_excess() -> Tuple[str, int]:
        if truncated:
            body["state"] = {**state, "$truncated": truncated}
        text = canonical_json(body)
        return text, len(text.encode("utf-8")) - MAX_SNAPSHOT_BYTES

    text, excess = text_and_excess()
    if excess > 0 and "memory" in body:
        del body["memory"]
        truncated["memory"] = True
        text, excess = text_and_excess()
    for size, key, content in movable:
        if excess <= 0:
            break
        state[key] = _reference(content)
        moved[key] = content
        excess -= size - len(canonical_json(state[key]))
    text, excess = text_and_excess()
    for field in ("tools", "toolLists"):
        if excess <= 0:
            break
        items = body[field]
        total = truncated.get(field, {}).get("total", len(items))
        kept = len(items)
        while kept > 0 and excess > 0:
            kept -= 1
            excess -= len(canonical_json(items[kept]).encode("utf-8")) + 1
        while True:
            body[field] = items[:kept]
            truncated[field] = {"total": total, "kept": kept}
            text, excess = text_and_excess()
            if excess <= 0 or kept == 0:
                break
            kept -= 1
    return (text if excess <= 0 else None), body["toolLists"], moved


def flush(timeout: float = _upload.FLUSH_SECONDS) -> bool:
    """Send what every `TurnSnapshots` in this process has recorded. Never raises."""
    try:
        return _upload.flush(timeout)
    except Exception:
        logger.debug("Moda turn snapshots: flush failed", exc_info=True)
        return False


class _Skipped(Exception):
    """Something the caller gave cannot be used. The message is ours."""


def _identifier(value: Any, name: str) -> str:
    if isinstance(value, uuid.UUID) or (isinstance(value, int) and not isinstance(value, bool)):
        value = str(value)
    if not isinstance(value, str) or not value:
        raise _Skipped(f"{name} is missing")
    if utf16_length(value) > MAX_ID_CHARS:
        raise _Skipped(f"{name} is longer than {MAX_ID_CHARS} characters")
    return value


def _tool(name: str, schema_hash: str, source: str, direct: bool) -> Dict[str, Any]:
    return {"name": name, "schemaHash": schema_hash, "source": source, "offeredDirectly": direct}


def _schema_hash(description: Any, schema: Any) -> str:
    try:
        return tool_schema_hash(description, schema)
    except ValueError:  # nested too deeply to be a real schema
        return tool_schema_hash(description, {})


def _inspect(value: Any) -> Tuple[int, bool]:
    """How deep the containers in a state field go, and whether every number survives as a double."""
    deepest, exact = 0, True
    waiting = [(value, 1)]
    while waiting:
        item, depth = waiting.pop()
        if isinstance(item, (dict, list)):
            deepest = max(deepest, depth)
            waiting.extend((child, depth + 1) for child in (item.values() if isinstance(item, dict) else item))
        elif isinstance(item, int) and abs(item) > MAX_SAFE_INTEGER:
            exact = False
    return deepest, exact


def _trace_exporter() -> Tuple[Optional[str], Mapping[str, str]]:
    """Where the traces go ("" if unknown) and the headers they are sent with, or will be once `moda.init` runs."""
    from traceloop.sdk.tracing.tracing import TracerWrapper

    if TracerWrapper.exports_to is not None:
        return TracerWrapper.exports_to
    headers = TracerWrapper.headers or os.getenv("MODA_HEADERS") or os.getenv("TRACELOOP_HEADERS") or {}
    return TracerWrapper.endpoint, _parse_headers(headers) if isinstance(headers, str) else headers


@functools.lru_cache(maxsize=8)  # it logs a header it cannot parse, which once is enough
def _parse_headers(text: str) -> Mapping[str, str]:
    from opentelemetry.util.re import parse_env_headers

    return parse_env_headers(text)


def _checked(headers: Mapping[str, str]) -> Dict[str, str]:
    # Of names that differ only in case the last counts, as for the trace exporter.
    checked = {str(name).strip().lower(): str(value).strip() for name, value in headers.items()}
    if not all(text.isascii() and text.isprintable() for field in checked.items() for text in field):
        raise ValueError("Moda turn snapshots cannot use the headers of moda.init: they have characters not allowed")
    return checked


def _same_ingest(base: str, endpoint: Optional[str]) -> bool:
    try:
        return endpoint is not None and _upload.ingest_base(endpoint) == base
    except ValueError:
        return False


def _default_endpoint() -> str:
    from traceloop.sdk import DEFAULT_ENDPOINT

    return DEFAULT_ENDPOINT


def _disabled() -> bool:
    """Whether tracing is turned off, by `moda.init(enabled=False)` or TRACELOOP_TRACING_ENABLED."""
    from traceloop.sdk.config import is_tracing_enabled
    from traceloop.sdk.tracing.tracing import TracerWrapper

    return bool(getattr(TracerWrapper, "_TracerWrapper__disabled", False)) or not is_tracing_enabled()
