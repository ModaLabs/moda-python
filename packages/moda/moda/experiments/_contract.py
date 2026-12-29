"""The experiments wire contract: hashing, bucketing and the local decision.

A port of the reference implementation in ModaLabs/ModaObservability,
`packages/experiments-contract/python/moda_experiments_contract.py`, which is
specified by `docs/specs/experiments/wire-contract.md`. The Node SDK ports the
same file, and both run the same test vectors (`tests/moda_experiments/vectors`),
so the two SDKs give identical answers.

Pure, synchronous, standard library only. Nothing here touches the network,
the clock or any shared state. Change behaviour here only together with the
contract and its vectors.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

SCHEMA_VERSION = 1
BUCKETS = 10000
MAX_UNIT_ID_BYTES = 512
MAX_SAFE_INTEGER = 2**53 - 1
UNITS = ("user", "conversation", "organization")
REASONS = (
    "experiment",
    "override",
    "targeting_miss",
    "traffic_miss",
    "disabled",
    "default",
    "no_rules",
    "fallback",
    "unknown_option",
    "invalid_value",
    "missing_unit",
    "unsupported",
    "error",
)
OPERATORS = frozenset(
    (
        "in",
        "not_in",
        "exists",
        "not_exists",
        "gt",
        "gte",
        "lt",
        "lte",
        "starts_with",
        "ends_with",
        "contains",
    )
)

#: Entries of an experiment's `requires` this SDK implements. None yet.
FEATURES: frozenset = frozenset()

_SALT = re.compile(r"[A-Za-z0-9_-]{1,64}")
OPTION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_MASK = 0xFFFFFFFF


def utf8(text: str) -> bytes:
    """The contract's string encoding.

    The string as UTF-16 code units, each lone surrogate replaced by U+FFFD,
    encoded as UTF-8. No Unicode normalization. A plain `text.encode("utf-8")`
    raises on a lone surrogate, so go through UTF-16 the way JavaScript does.
    """
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace").encode("utf-8")


def murmur3_32(data: bytes, seed: int = 0) -> int:
    """MurmurHash3 x86 32-bit. Returns an unsigned 32-bit integer."""
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    length = len(data)
    tail = length - (length & 3)
    h = seed & _MASK

    for i in range(0, tail, 4):
        k = data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24)
        k = (k * c1) & _MASK
        k = ((k << 15) | (k >> 17)) & _MASK
        k = (k * c2) & _MASK
        h ^= k
        h = ((h << 13) | (h >> 19)) & _MASK
        h = (h * 5 + 0xE6546B64) & _MASK

    rest = length & 3
    if rest:
        k = data[tail]
        if rest > 1:
            k |= data[tail + 1] << 8
        if rest > 2:
            k |= data[tail + 2] << 16
        k = (k * c1) & _MASK
        k = ((k << 15) | (k >> 17)) & _MASK
        k = (k * c2) & _MASK
        h ^= k

    h ^= length
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _MASK
    h ^= h >> 16
    return h


def bucket(salt: str, draw: str, unit_id: str) -> int:
    """The bucket, 0 to 9999, for one draw: "traffic" or "option"."""
    return murmur3_32(utf8(f"{salt}:{draw}:{unit_id}"), 0) % BUCKETS


def in_traffic(salt: str, unit_id: str, traffic: int) -> bool:
    return bucket(salt, "traffic", unit_id) < traffic


def pick_option(split: List[Dict[str, Any]], option_bucket: int) -> Optional[str]:
    end = 0
    for piece in split:
        end += piece["size"]
        if option_bucket < end:
            name: str = piece["option"]
            return name
    return None


def option_probability(split: List[Dict[str, Any]], option: str) -> float:
    total: int = sum(piece["size"] for piece in split if piece["option"] == option)
    return total / BUCKETS


def normalize_unit_id(value: Any) -> Optional[str]:
    """A unit ID as the string that is hashed, or None when it cannot be used.

    `bool` is a subclass of `int` in Python, so it is excluded first. A float
    with an integer value is accepted, because JavaScript cannot tell 42.0
    from 42.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        unit_id = value
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            return None
        unit_id = str(value)
    elif isinstance(value, float):
        if not value.is_integer() or abs(value) > MAX_SAFE_INTEGER:
            return None
        unit_id = str(int(value))
    else:
        return None
    if not unit_id or len(utf8(unit_id)) > MAX_UNIT_ID_BYTES:
        return None
    return unit_id


def number(value: Any) -> Optional[float]:
    """A number as the IEEE 754 double JavaScript holds, or None when it is not a finite number.

    Python keeps integers exactly and JavaScript does not, so 2**53 + 1 would
    equal 2**53 in one SDK and not the other. Every number is compared as a
    double. An integer too large for a double is not finite, as in `JSON.parse`.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        try:
            value = float(value)
        except OverflowError:
            return None
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def is_number(value: Any) -> bool:
    return number(value) is not None


def _units(text: str) -> bytes:
    """A string as UTF-16 code units, which is what JavaScript compares."""
    return text.encode("utf-16-le", "surrogatepass")


def _contains(text: str, part: str) -> bool:
    haystack, needle = _units(text), _units(part)
    at = haystack.find(needle)
    while at >= 0 and at % 2 == 1:  # a match that starts halfway through a code unit is not one
        at = haystack.find(needle, at + 1)
    return at >= 0


def is_attribute_value(value: Any) -> bool:
    return isinstance(value, (str, bool)) or is_number(value)


def is_integer(value: Any) -> bool:
    as_double = number(value)
    return as_double is not None and as_double.is_integer()


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    return "string" if isinstance(value, str) else "number"


def _same_value(a: Any, b: Any) -> bool:
    """Strict equality with no coercion. In Python `True == 1`, so compare kinds first."""
    kind = _kind(a)
    if kind != _kind(b):
        return False
    if kind == "number":
        return number(a) == number(b)
    if kind == "string":
        return _units(a) == _units(b)
    return bool(a == b)


def json_kind(value: Any) -> str:
    """The JSON kind of a value. `bool` is checked before numbers because it is an `int` in Python."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list) else "object"


def _split_problem(split: Any) -> Optional[str]:
    if not isinstance(split, list) or not split:
        return "split must be a non-empty array"
    total = 0
    for piece in split:
        if not isinstance(piece, dict):
            return "slice must be an object"
        option = piece.get("option")
        size: Any = piece.get("size")
        if not isinstance(option, str) or not option:
            return "slice option must be a non-empty string"
        if not is_integer(size) or size < 1:
            return "slice size must be a positive integer"
        total += size
    return None if total == BUCKETS else f"slice sizes sum to {total}, not {BUCKETS}"


def _evaluate_condition(condition: Any, attributes: Mapping[str, Any]) -> Union[bool, str]:
    if not isinstance(condition, dict):
        return "error"
    op = condition.get("op")
    if not isinstance(op, str) or op not in OPERATORS:
        return "unsupported"
    attribute = condition.get("attribute")
    if not isinstance(attribute, str) or not attribute:
        return "error"
    present = attribute in attributes
    if op == "exists":
        return present
    if op == "not_exists":
        return not present

    values = condition.get("values")
    if not isinstance(values, list) or not values or not all(is_attribute_value(value) for value in values):
        return "error"
    actual = attributes.get(attribute)

    if op == "in":
        return present and any(_same_value(actual, value) for value in values)
    if op == "not_in":
        return not present or not any(_same_value(actual, value) for value in values)
    if op in ("gt", "gte", "lt", "lte"):
        if len(values) != 1 or not is_number(values[0]):
            return "error"
        if not is_number(actual):
            return False
        left, bound = number(actual), number(values[0])
        if left is None or bound is None:  # both were checked above
            return False
        if op == "gt":
            return left > bound
        if op == "gte":
            return left >= bound
        if op == "lt":
            return left < bound
        return left <= bound
    if not all(isinstance(value, str) for value in values):
        return "error"
    if not isinstance(actual, str):
        return False
    if op == "starts_with":
        return any(_units(actual).startswith(_units(value)) for value in values)
    if op == "ends_with":
        return any(_units(actual).endswith(_units(value)) for value in values)
    return any(_contains(actual, value) for value in values)


def targeting_attributes(context: Mapping[str, Any]) -> Dict[str, Any]:
    attributes: Dict[str, Any] = {}
    for name, value in (context.get("attributes") or {}).items():
        if not isinstance(name, str) or name.startswith("moda.") or not is_attribute_value(value):
            continue
        attributes[name] = value
    for unit in UNITS:
        unit_id = normalize_unit_id(context.get(unit))
        if unit_id is not None:
            attributes[f"moda.{unit}_id"] = unit_id
    return attributes


def _resolve_split(policy: Any) -> Union[List[Dict[str, Any]], str]:
    if not isinstance(policy, dict):
        return "error"
    source = policy
    if source.get("kind") != "weights":
        fallback = policy.get("fallback")
        if not isinstance(fallback, dict) or fallback.get("kind") != "weights":
            return "unsupported"
        source = fallback
    split: Any = source.get("split")
    if _split_problem(split) is not None:
        return "error"
    resolved: List[Dict[str, Any]] = split
    return resolved


# What `_prepare` returns: (reason, epoch, unit, salt, traffic, options, split,
# targeting, overrides, probabilities). `reason` is set when the experiment can
# never decide, whoever asks.
_Prepared = Tuple[
    Optional[str],
    Any,
    Optional[str],
    str,
    Any,
    Dict[str, Dict[str, Any]],
    List[Dict[str, Any]],
    List[Any],
    Optional[Dict[Any, Any]],
    Dict[str, float],
]


def _prepare(experiment: Any, features: Any) -> _Prepared:
    """Steps 3 to 5 of the decision: everything that depends on the experiment
    alone and not on who is asking. The result can be kept for as long as the
    rules document it came from.
    """
    epoch: Any = None
    unit: Optional[str] = None

    def end(reason: str) -> _Prepared:
        return reason, epoch, unit, "", 0, {}, [], [], None, {}

    if not isinstance(experiment, dict):
        return end("error")
    policy = experiment.get("policy")
    raw_epoch = policy.get("epoch") if isinstance(policy, dict) else None
    epoch = raw_epoch if is_integer(raw_epoch) else None

    # 3. The kill switch comes before anything that could fail.
    if experiment.get("status") != "running":
        return end("disabled")

    # 4. Features, kinds and modes this implementation does not know.
    if "requires" in experiment:
        requires = experiment["requires"]
        if not isinstance(requires, list):
            return end("error")
        if not all(feature in features for feature in requires):
            return end("unsupported")
    if experiment.get("decision") != "local":
        return end("unsupported")
    if experiment.get("unit") not in UNITS:
        return end("unsupported")
    unit = experiment["unit"]

    # 5. Shape checks.
    salt = experiment.get("salt")
    if not isinstance(salt, str) or not _SALT.fullmatch(salt):
        return end("error")
    traffic: Any = experiment.get("traffic")
    if not is_integer(traffic) or traffic < 0 or traffic > BUCKETS:
        return end("error")
    listed = experiment.get("options")
    if not isinstance(listed, list) or not listed:
        return end("error")
    options: Dict[str, Dict[str, Any]] = {}
    for option in listed:
        if not isinstance(option, dict) or not isinstance(option.get("name"), str) or not option["name"]:
            return end("error")
        if option["name"] in options:
            return end("error")
        options[option["name"]] = option
    split = _resolve_split(policy)
    if isinstance(split, str):
        return end(split)
    if not all(piece["option"] in options for piece in split):
        return end("error")
    targeting = experiment.get("targeting", [])
    if targeting is None:
        targeting = []
    if not isinstance(targeting, list):
        return end("error")
    overrides = experiment.get("overrides")
    probabilities = {name: option_probability(split, name) for name in options}
    return (
        None,
        epoch,
        unit,
        salt,
        traffic,
        options,
        split,
        targeting,
        overrides if isinstance(overrides, dict) else None,
        probabilities,
    )


def serve_default(decision: Dict[str, Any], reason: str, settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Turn `decision` into one that serves no option, for `reason`.

    Every decision that serves no option returns the caller's default: its
    name, when it is a valid option name, and its value, when one was given.
    """
    decision.pop("value", None)
    decision["option"] = None
    decision["probability"] = None
    decision["reason"] = reason
    default = settings.get("default")
    if isinstance(default, str) and OPTION_NAME.fullmatch(default):
        decision["option"] = default
    if "defaultValue" in settings:
        decision["value"] = settings["defaultValue"]
    return decision


def evaluate_option(
    rules: Any,
    key: str,
    context: Optional[Mapping[str, Any]] = None,
    settings: Optional[Mapping[str, Any]] = None,
    prepared: Optional[Dict[str, _Prepared]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """The local decision, and the rules entry of the option it chose.

    The first item is exactly what `evaluate` returns. The second is the
    option's object from the rules document (its `version`, `prompt` and any
    other property), or None when the caller's default applies.

    `prepared` is an optional dict the caller keeps next to one rules
    document, and one set of `features`, for as long as that document is in
    use. The checks that depend only on the experiment are then done once per
    experiment instead of once per decision. It never changes the result.
    """
    settings = settings or {}
    decision, option = _decide(rules, key, context or {}, settings, prepared)
    if option is None:
        serve_default(decision, decision["reason"], settings)
    return decision, option


def _decide(
    rules: Any,
    key: str,
    context: Mapping[str, Any],
    settings: Mapping[str, Any],
    prepared: Optional[Dict[str, _Prepared]],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    decision: Dict[str, Any] = {
        "key": key,
        "option": None,
        "probability": None,
        "reason": "no_rules",
        "rulesVersion": None,
        "epoch": None,
        "unit": None,
        "unitId": None,
    }

    # 1. No usable document.
    if not isinstance(rules, dict) or rules.get("schemaVersion") != SCHEMA_VERSION:
        return decision, None
    experiments = rules.get("experiments")
    if not isinstance(experiments, dict):
        return decision, None
    version = rules.get("version")
    decision["rulesVersion"] = version if is_number(version) else None

    # 2. The experiment is not in the document.
    if key not in experiments:
        decision["reason"] = "default"
        return decision, None

    # 3 to 5. What the experiment alone decides.
    ready = prepared.get(key) if prepared is not None else None
    if ready is None:
        ready = _prepare(experiments[key], settings.get("features") or ())
        if prepared is not None:
            prepared[key] = ready
    reason, epoch, unit, salt, traffic, options, split, targeting, overrides, probabilities = ready
    decision["epoch"] = epoch
    decision["unit"] = unit
    if reason is not None:
        decision["reason"] = reason
        return decision, None

    # 6. The unit.
    unit_id = normalize_unit_id(context.get(unit))  # type: ignore[arg-type]
    if unit_id is None:
        decision["reason"] = "missing_unit"
        return decision, None
    decision["unitId"] = unit_id

    known = settings.get("knownOptions")

    # 7. Overrides.
    name: Optional[str] = None
    reason = "experiment"
    if overrides is not None and unit_id in overrides:
        forced = overrides[unit_id]
        if isinstance(forced, str) and forced in options:
            name = forced
            reason = "override"

    if name is None:
        # 8. Targeting: every condition must hold.
        if targeting:
            attributes = targeting_attributes(context)
            matched = True
            for condition in targeting:
                result = _evaluate_condition(condition, attributes)
                if isinstance(result, str):
                    decision["reason"] = result
                    return decision, None
                if not result:
                    matched = False
            if not matched:
                decision["reason"] = "targeting_miss"
                return decision, None

        # 9. Traffic.
        if bucket(salt, "traffic", unit_id) >= traffic:
            decision["reason"] = "traffic_miss"
            return decision, None

        # 10. The option.
        name = pick_option(split, bucket(salt, "option", unit_id))
        if name is None:
            decision["reason"] = "error"
            return decision, None

    if known is not None and name not in known:
        decision["reason"] = "unknown_option"
        return decision, None
    option = options[name]
    # A prompt option is only usable when this deploy carries its version.
    known_prompts = settings.get("knownPromptVersions")
    prompt = option.get("prompt")
    if known_prompts is not None and isinstance(prompt, dict):
        version_id = prompt.get("versionId")
        if not isinstance(version_id, str) or version_id not in known_prompts:
            decision["reason"] = "unknown_option"
            return decision, None
    value_kind = settings.get("valueKind")
    if value_kind == "prompt":
        # The prompt form of the call: the option must reference a prompt version.
        if not isinstance(prompt, dict) or not isinstance(prompt.get("versionId"), str):
            decision["reason"] = "invalid_value"
            return decision, None
    elif value_kind and ("value" not in option or json_kind(option["value"]) != value_kind):
        # The caller asked for a typed value: the option must have one of the kind its code expects.
        decision["reason"] = "invalid_value"
        return decision, None
    decision["option"] = name
    decision["reason"] = reason
    if "value" in option:
        decision["value"] = option["value"]
    if reason == "experiment":
        decision["probability"] = probabilities[name]
    return decision, option


def evaluate(
    rules: Any,
    key: str,
    context: Optional[Mapping[str, Any]] = None,
    settings: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The local decision, in the contract's own field names.

    `rules` is a rules document or None. `context` holds the unit IDs the
    caller has (`user`, `conversation`, `organization`) and `attributes`.
    `settings` holds `knownOptions` (the options this process has in code),
    `knownPromptVersions` (the prompt version IDs the deploy carries),
    `valueKind` (the JSON kind a typed call expects, or `prompt`), `default`
    and `defaultValue` (the caller's default name and value) and `features`.
    The result is what `vectors/decisions.json` expects:
    `key`, `option`, `probability`, `reason`, `rulesVersion`, `epoch`,
    `unit`, `unitId`, and `value` when the chosen option has one.
    """
    return evaluate_option(rules, key, context, settings)[0]
