"""`moda.decide`: which option does this user get?"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, TypeVar, overload

from moda.experiments import _registry
from moda.experiments._runtime import (
    MISSING,
    REASON_INVALID_VALUE,
    expose,
    resolve,
    serve_default,
    whole_number,
)
from moda.experiments._types import Decision

T = TypeVar("T")


class _Mismatch(Exception):
    """The option's value in the rules cannot be used as what the code asked for."""


def _copy_json(value: Any) -> Any:
    """A copy the caller may change without touching the shared rules document."""
    if isinstance(value, dict):
        return {name: _copy_json(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


def value_kind_of(default_value: Any) -> Optional[str]:
    """The JSON kind of value the code expects, told by its default value.

    None when no default value was given, or it is `None`: the code then takes
    whatever value the option has.
    """
    if default_value is MISSING or default_value is None:
        return None
    if isinstance(default_value, bool):
        return "boolean"
    if isinstance(default_value, (int, float)):
        return "number"
    if isinstance(default_value, str):
        return "string"
    if isinstance(default_value, (list, tuple)):
        return "array"
    return "object"


def _fit(value: Any, default_value: Any) -> Any:
    """The option's value from the rules, in the shape of the default value in code.

    The decision has already checked the JSON kind. When the default value is
    a dataclass instance, the result is an instance of the same dataclass;
    properties the dataclass does not have are ignored, as the wire contract
    says of unknown properties.
    """
    if dataclasses.is_dataclass(default_value) and not isinstance(default_value, type):
        if not isinstance(value, dict):
            raise _Mismatch()
        names = {field.name for field in dataclasses.fields(default_value) if field.init}
        try:
            return type(default_value)(**{name: _copy_json(item) for name, item in value.items() if name in names})
        except Exception as error:
            raise _Mismatch() from error
    return _copy_json(value)


def make_decision(decided: Mapping[str, Any], value: Any, option_version: Optional[str]) -> "Decision[Any]":
    """A `Decision` from the wire contract's result."""
    return Decision(
        key=decided["key"],
        option=decided.get("option"),
        value=value,
        reason=decided["reason"],
        probability=decided.get("probability"),
        rules_version=whole_number(decided.get("rulesVersion")),
        epoch=whole_number(decided.get("epoch")),
        unit=decided.get("unit"),
        unit_id=decided.get("unitId"),
        option_version=option_version,
    )


@overload
def decide(
    key: str,
    *,
    default: Optional[str] = None,
    default_value: T,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> Decision[T]: ...


@overload
def decide(
    key: str,
    *,
    default: Optional[str] = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> Decision[Any]: ...


def decide(
    key: str,
    *,
    default: Optional[str] = None,
    default_value: Any = MISSING,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> "Decision[Any]":
    """Decide which option of an experiment applies. Local, synchronous, never raises.

        option = moda.decide("support-agent", default="control").option

        config = moda.decide(
            "support-agent.config", default="control", default_value={"model": "model-a"}
        ).value

    Args:
        key: The experiment's key in Moda.
        default: The name of the option to use when the experiment serves
            none: the user is outside it, it is paused, or there are no rules
            (Moda unreachable). It is what the code branches on, and it is
            logged as the option. It need not be an option Moda knows.
        default_value: The value to use when the experiment serves no option,
            for an experiment whose options carry values. It also says what
            kind of value the code can use: an option whose value is missing
            or of another kind is not served.
        user: The user's ID. Defaults to `moda.user_id`.
        conversation: The conversation's ID. Defaults to `moda.conversation_id`.
        organization: The organization's ID, for experiments split by organization.
        attributes: Facts the experiment's targeting can use, such as
            `{"plan": "pro"}`. Strings, numbers and booleans.
        wait_for_rules: Seconds to wait for the first rules download when none
            has finished yet. By default the call does not wait and returns
            the default in code. For short-lived processes.
        stamp: Pass False to decide without writing the decision on the trace,
            for a look that should not count as showing the user the option.

    Returns:
        A `Decision`. `option` is the name of the option served, or `default`.
        `value` is that option's value from the rules, or `default_value`;
        it is None for an option that is only a name. When `default_value` is
        a dataclass instance, `value` is an instance of the same dataclass.
        `reason` says what happened. The decision is stamped on the spans the
        SDK sends for this conversation, so Moda can compare the options.
    """
    decided, entry, settings = resolve(
        key,
        user=user,
        conversation=conversation,
        organization=organization,
        attributes=attributes,
        wait_for_rules=wait_for_rules,
        default=default,
        default_value=default_value,
        known_options=_registry.known_options(key),
        value_kind=value_kind_of(default_value),
    )
    value = decided.get("value")
    if entry is not None and "value" in decided:
        try:
            value = _fit(value, default_value)
        except _Mismatch:
            decided, entry = serve_default(decided, REASON_INVALID_VALUE, settings), None
            value = decided.get("value")
    option_version = expose(decided, entry, attributes, user=user, conversation=conversation, stamp=stamp)
    return make_decision(decided, value, option_version)
