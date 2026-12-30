"""Canonical JSON and content hashes, byte for byte what the Node SDK produces.

Replays compare a tool's `schemaHash` with one computed by JavaScript, so the
text has to be the text JavaScript writes: object keys sorted by UTF-16 code
unit, no whitespace, non-ASCII characters as they are, and numbers in
ECMAScript's format (`1.0` is `1`, `1e-05` is `0.00001`).
"""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from typing import Any, List, Mapping

MAX_DEPTH = 200
MAX_SAFE_INTEGER = 2**53

_SURROGATE = re.compile("[\ud800-\udfff]")


def canonical_json(value: Any) -> str:
    """Canonical JSON of a JSON value. Raises ValueError past 200 levels, TypeError on anything not JSON."""
    out: List[str] = []
    _write(value, 0, out)
    return "".join(out)


def utf16_length(text: str) -> int:
    """The length JavaScript gives a string, which is how ingest counts its limits."""
    return len(_utf16(text)) // 2


def sha256_hex(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def tool_schema_hash(description: Any, schema: Any) -> str:
    """`schemaHash` of a tool: sha256 of canonical `{"d": description, "s": input schema}`."""
    text = description if isinstance(description, str) else ""
    return sha256_hex(canonical_json({"d": text, "s": {} if schema is None else schema}))


def _write(value: Any, depth: int, out: List[str]) -> None:
    if depth > MAX_DEPTH:
        raise ValueError(f"nested deeper than {MAX_DEPTH} levels")
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, str):
        out.append(_string(value))
    elif isinstance(value, (int, float)):
        out.append(_number(value))
    elif isinstance(value, Mapping):
        separator = "{"
        for key in sorted(value, key=None if all(map(str.isascii, value)) else _utf16):
            out.append(separator)
            out.append(_string(key))
            out.append(":")
            _write(value[key], depth + 1, out)
            separator = ","
        out.append("}" if separator == "," else "{}")
    elif isinstance(value, (list, tuple)):
        separator = "["
        for item in value:
            out.append(separator)
            _write(item, depth + 1, out)
            separator = ","
        out.append("]" if separator == "," else "[]")
    else:
        raise TypeError(f"{type(value).__name__} is not a JSON value")


def _utf16(text: str) -> bytes:
    return text.encode("utf-16-be", "surrogatepass")


def _string(text: str) -> str:
    if _SURROGATE.search(text):
        # Join halves that form a character, then escape the ones left alone, as JSON.stringify does.
        text = _utf16(text).decode("utf-16-be", "surrogatepass")
        quoted = json.dumps(text, ensure_ascii=False)
        return _SURROGATE.sub(lambda half: f"\\u{ord(half.group()):04x}", quoted)
    return json.dumps(text, ensure_ascii=False)


def _number(value: int | float) -> str:
    if isinstance(value, int):
        if abs(value) <= MAX_SAFE_INTEGER:
            return str(int(value))
        # JavaScript has only doubles, so a larger integer is the nearest one.
        try:
            value = float(value)
        except OverflowError:
            return "null"
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return "null"
    if value == 0:
        return "0"
    # Python and JavaScript agree on the shortest digits; only the layout differs.
    sign, digit_tuple, exponent = Decimal(repr(value)).as_tuple()
    all_digits = "".join(map(str, digit_tuple))
    digits = all_digits.rstrip("0")
    count = len(digits)
    point = int(exponent) + len(all_digits)
    if count <= point <= 21:
        text = digits + "0" * (point - count)
    elif 0 < point <= 21:
        text = f"{digits[:point]}.{digits[point:]}"
    elif -6 < point <= 0:
        text = f"0.{'0' * -point}{digits}"
    else:
        fraction = f".{digits[1:]}" if count > 1 else ""
        text = f"{digits[0]}{fraction}e{point - 1:+d}"
    return f"-{text}" if sign else text
