"""Reading what the caller passes in: detached JSON copies, and tool definitions.

Nothing here changes a caller's object. An iterator is refused rather than
read, because reading it would use it up.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import enum
import json
import pathlib
import re
import uuid
from typing import Any, Callable, Iterable, List, Mapping, NamedTuple, Optional, Tuple

_SCHEMA_FIELDS = ("inputSchema", "input_schema", "input_parameters", "parameters")


class NotJson(TypeError):
    """A value with no JSON form. The message names a type, never a value."""


def json_text(value: Any, *, tool_list: bool = False) -> str:
    """A detached copy of `value` as JSON text. Raises when it has no JSON form."""
    return json.dumps(value, default=_tool_list_default if tool_list else _default, separators=(",", ":"))


def why(error: BaseException) -> str:
    """What went wrong, without repeating anything a customer's own serializer put in its message."""
    return str(error) if isinstance(error, NotJson) else type(error).__name__


def one_line(text: Any) -> str:
    """Text from outside, safe to put in a message: a line break in it could forge a log line."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]", " ", str(text))[:256]


def _default(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (uuid.UUID, pathlib.PurePath, decimal.Decimal)):
        return str(value)
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (set, frozenset)):
        # Sets have no order; sorting keeps the content hash the same between processes.
        return sorted(value, key=json_text)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if not isinstance(value, type):
        if callable(getattr(value, "model_dump", None)):  # pydantic 2
            return value.model_dump(mode="json")
        if hasattr(value, "__fields__") and callable(getattr(value, "dict", None)):  # pydantic 1
            return value.dict()
    raise NotJson(f"{type(value).__name__} has no JSON form")


def _tool_list_default(value: Any) -> Any:
    # MCP tools are pydantic models whose unset fields read as None. The protocol
    # leaves them out, so a replayed tool list has to as well.
    if not isinstance(value, type) and callable(getattr(value, "model_dump", None)):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True)
    return _default(value)


class DirectTool(NamedTuple):
    name: str
    description: Optional[str]
    schema: str  # JSON text


def _read(tool: Any, field: str) -> Any:
    return tool.get(field) if isinstance(tool, Mapping) else getattr(tool, field, None)


def input_schema(tool: Any) -> Any:
    """A tool's input schema under any of the names the providers and MCP give it; `{}` without one."""
    for field in _SCHEMA_FIELDS:
        schema = _read(tool, field)
        if schema is not None:
            return schema
    return {}


def _pairs(tools: Any) -> Iterable[Tuple[Optional[str], Any]]:
    if isinstance(tools, Mapping):
        return list(tools.items())
    if isinstance(tools, (str, bytes)) or iter(tools) is tools:
        raise NotJson(f"{type(tools).__name__} is not a list of tools")
    return [(None, tool) for tool in tools]


def direct_tools(tools: Any, report: Callable[[str], None]) -> List[DirectTool]:
    """The tools offered to the model, from OpenAI, Anthropic or MCP style definitions.

    Also reads a mapping of name to definition. A tool that cannot be read is
    reported and left out; the others are kept.
    """
    if tools is None:
        return []
    try:
        pairs = _pairs(tools)
    except Exception as error:
        report(f"Moda turn snapshot tools must be a list of tool definitions: {why(error)}")
        return []
    found: List[DirectTool] = []
    for key, tool in pairs:
        try:
            # Chat Completions nests the definition: {"type": "function", "function": {...}}.
            for wrapper in ("function", "custom"):
                if isinstance(tool, Mapping) and isinstance(tool.get(wrapper), Mapping):
                    tool = tool[wrapper]
            # A tool the provider hosts can have a type and no name: {"type": "web_search"}.
            name = key or _read(tool, "name") or _read(tool, "type")
            if not isinstance(name, str) or not name:
                raise NotJson(f"{type(tool).__name__} has no name")
            description = _read(tool, "description")
            schema = input_schema(tool)
        except Exception as error:
            report(f"Moda turn snapshot left out a tool it cannot read: {why(error)}")
            continue
        try:
            text = json_text(schema)
        except Exception as error:
            report(f'Moda turn snapshot recorded tool "{one_line(name)}" without its schema: {why(error)}')
            text = "{}"
        found.append(DirectTool(name, description if isinstance(description, str) else None, text))
    return found
