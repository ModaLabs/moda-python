"""Turn snapshots (`moda_turn_snapshot.v1`): what an agent's turn started from."""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import threading
import uuid
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from moda.turn_snapshot import _upload
from moda.turn_snapshot._canonical import MAX_SAFE_INTEGER, canonical_json, sha256_hex, tool_schema_hash
from moda.turn_snapshot._inputs import DirectTool, direct_tools, input_schema, json_text, why

logger = logging.getLogger("moda.turn_snapshot")

SCHEMA = "moda_turn_snapshot.v1"
MAX_SNAPSHOT_BYTES = 64 * 1024
MAX_INLINE_STATE_FIELD_BYTES = 8 * 1024
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOOLS = 2000
MAX_TOOL_LISTS = 500
MAX_ID_CHARS = 512
MAX_COMMIT_CHARS = 64
#: Ingest refuses state nested deeper than this, counting `state` itself as level 0.
MAX_STATE_DEPTH = 64
#: Recalls waiting for their conversation's next capture, at most.
MAX_WAITING_RECALLS = 1000
_JSON = "application/json"


class _ToolList:
    """A recorded tool list. Hashing it waits for the first snapshot that needs it, on a worker thread."""

    def __init__(self, provider: str, name: str, text: str) -> None:
        self.provider = provider
        self.name = name
        self.text = text
        self._lock = threading.Lock()
        self._read: Optional[Tuple[str, bytes, List[Tuple[str, str]]]] = None

    def read(self) -> Tuple[str, bytes, List[Tuple[str, str]]]:
        """The file's sha256 and bytes, and each tool's name and schema hash."""
        with self._lock:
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
            api_key: Defaults to the key given to `moda.init`, then MODA_API_KEY.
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
        self._lock = threading.Lock()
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
        if isinstance(commit, str) and len(commit) <= MAX_COMMIT_CHARS:
            self._commit = commit
        elif commit is not None:
            self._report("Moda turn snapshot commit must be text of at most 64 characters; sending an empty commit")
        self._usable = bool(self._harness.strip()) and len(self._harness) <= MAX_ID_CHARS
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
            with self._lock:
                memory = self._recalls.pop(head["conversationId"], None)
                lists = list(self._tool_lists.values())
            turn = _Turn(head, offered, lists, memory, fields)
            size = sum(len(tool.schema) for tool, _ in offered) + sum(len(text) for _, text in fields or ())
            if not _upload.background.submit(lambda: self._send(turn, target), size, urgent=True):
                raise _Skipped("too much is waiting to be sent, or no thread can be started")
        except _Skipped as error:
            self._report(f"Moda turn snapshot skipped: {error}")
        except Exception as error:
            self._report(f"Moda turn snapshot skipped: {why(error)}", error)

    def record_tool_list(self, provider: str, name: str, tools: Sequence[Any]) -> None:
        """Remember everything a tool server or toolkit offers, for every later capture.

        For tools the model can reach without being offered them directly, such
        as an MCP server's full `tools/list`. The list is sent once, not per turn.
        Recording the same provider and name again replaces it.
        """
        try:
            if not (isinstance(provider, str) and provider and isinstance(name, str) and name):
                raise _Skipped("it needs a provider and a name")
            if not isinstance(tools, (list, tuple)):
                raise _Skipped("the tools must be a list")
            text = json_text(tools, tool_list=True)
            with self._lock:
                known = self._tool_lists.get((provider, name))
                if known is None or known.text != text:
                    self._tool_lists[(provider, name)] = _ToolList(provider, name, text)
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
            with self._lock:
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
        """Store a file and return the `artifact_ref` block to put in the message it belongs to.

        For a file that does not go through a traced model call; those are
        captured already. The upload runs in the background, so the block is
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
            kind = content_type.strip().lower() if isinstance(content_type, str) else ""
            if not kind or not kind.isascii() or not kind.isprintable():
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

        Returns False when something is still unsent after `timeout` seconds. It
        blocks: from asyncio, use `await asyncio.to_thread(moda.flush)`.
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
            client = _client()
            endpoint = (
                os.getenv("MODA_BASE_URL")
                or os.getenv("TRACELOOP_BASE_URL")
                or self._endpoint
                or getattr(client, "api_endpoint", None)
                or _default_endpoint()
            )
            api_key = (
                self._api_key
                or getattr(client, "api_key", None)
                or os.getenv("MODA_API_KEY")
                or os.getenv("TRACELOOP_API_KEY")
                or ""
            ).strip()
            if not api_key:
                raise ValueError("Moda turn snapshots need an API key: pass api_key, or set MODA_API_KEY")
            if not api_key.isascii() or not api_key.isprintable():
                raise ValueError("Moda turn snapshots cannot use this API key: it has characters a header cannot hold")
            return _upload.ingest_for(_upload.ingest_base(endpoint), api_key)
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
                self._report(f'Moda turn snapshot state field "{key}" is not JSON-serializable: {why(error)}', error)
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

    def _file(self, target: _upload.Ingest, sha256: str, content: bytes) -> Dict[str, str]:
        """Upload content a snapshot refers to, and return the reference."""
        if len(content) > MAX_FILE_BYTES:
            self._report(f"Moda snapshot file exceeds {MAX_FILE_BYTES} bytes; recording only its sha256")
        else:
            target.upload(sha256, content, _JSON, self._report_error, self._timeout)
        return {"sha256": sha256}

    def _build(self, turn: _Turn, target: _upload.Ingest) -> Optional[str]:
        tools = [
            _tool(tool.name, _schema_hash(tool.description, json.loads(tool.schema)), source, True)
            for tool, source in turn.tools
        ]
        offered = {tool["name"] for tool in tools}
        lists = []
        for tool_list in turn.tool_lists:
            sha256, content, listed = tool_list.read()
            reference = self._file(target, sha256, content)
            lists.append({"provider": tool_list.provider, "name": tool_list.name, **reference})
            for name, schema_hash in listed:
                if name not in offered:
                    offered.add(name)
                    tools.append(_tool(name, schema_hash, f"{tool_list.provider}:{tool_list.name}", False))

        state: Dict[str, Any] = {}
        inline: List[Tuple[int, str, bytes]] = []

        def to_file(key: str, content: bytes) -> None:
            state[key] = {"$artifact": self._file(target, sha256_hex(content), content)}

        for key, text in turn.state or ():
            value = json.loads(text)
            try:
                content = canonical_json(value).encode("utf-8")
            except ValueError as error:
                self._report(f'Moda turn snapshot state field "{key}" is not JSON-serializable: {error}')
                value = {"$error": "unserializable"}
                content = canonical_json(value).encode("utf-8")
            depth, exact = _inspect(value)
            if not exact:
                self._report(
                    f'Moda turn snapshot state field "{key}" has an integer beyond 2^53, which Moda stores rounded; '
                    "send it as text to keep it exact"
                )
            if len(content) > MAX_INLINE_STATE_FIELD_BYTES or depth > MAX_STATE_DEPTH or key in self._always_files:
                to_file(key, content)
            else:
                state[key] = value
                inline.append((len(content), key, content))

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

        # Over the limit, in this order: drop memory, move state fields to files
        # (largest first), then shorten the tools, then the tool lists.
        text, excess = text_and_excess()
        if excess > 0 and "memory" in body:
            del body["memory"]
            truncated["memory"] = True
            text, excess = text_and_excess()
        inline.sort(key=lambda field: -field[0])
        for size, key, content in inline:
            if excess <= 0:
                break
            to_file(key, content)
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
        if excess > 0:
            self._report(f"Moda turn snapshot exceeds {MAX_SNAPSHOT_BYTES} bytes even when shortened; not sent")
            return None
        return text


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
    if len(value) > MAX_ID_CHARS:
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


def _client() -> Any:
    from traceloop.sdk import Moda

    try:
        return Moda.get()
    except Exception:
        return None  # moda.init has not run, or has no key


def _default_endpoint() -> str:
    from traceloop.sdk import DEFAULT_ENDPOINT

    return DEFAULT_ENDPOINT


def _disabled() -> bool:
    """Whether tracing is turned off, by `moda.init(enabled=False)` or TRACELOOP_TRACING_ENABLED."""
    from traceloop.sdk.config import is_tracing_enabled
    from traceloop.sdk.tracing.tracing import TracerWrapper

    return bool(getattr(TracerWrapper, "_TracerWrapper__disabled", False)) or not is_tracing_enabled()
