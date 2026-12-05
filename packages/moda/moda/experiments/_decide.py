"""`moda.decide`: which option does this user get?"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, TypeVar, overload

from moda.experiments import _registry
from moda.experiments._registry import OPTION_NAME
from moda.experiments._runtime import REASON_INVALID_VALUE, expose, resolve, whole_number, without_option
from moda.experiments._types import Decision

T = TypeVar("T")


class _Mismatch(Exception):
    """The option's value in the rules is not what the code asked for."""


def _copy_json(value: Any) -> Any:
    """A copy the caller may change without touching the shared rules document."""
    if isinstance(value, dict):
        return {name: _copy_json(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


def value_kind_of(default: Any) -> Optional[str]:
    """The JSON kind of value the code expects, told by its default.

    None when the code only wants the option's name: no default, or a string
    that is an option name. A string that could not be an option name (a
    sentence, say) is a string value.
    """
    if default is None:
        return None
    if isinstance(default, str):
        return None if OPTION_NAME.fullmatch(default) else "string"
    if isinstance(default, bool):
        return "boolean"
    if isinstance(default, (int, float)):
        return "number"
    if isinstance(default, (list, tuple)):
        return "array"
    return "object"


def _fit(value: Any, default: Any) -> Any:
    """The option's value from the rules, in the shape of the default in code.

    The decision has already checked the JSON kind. When the default is a
    dataclass instance, the result is an instance of the same dataclass;
    properties the dataclass does not have are ignored, as the wire contract
    says of unknown properties.
    """
    if dataclasses.is_dataclass(default) and not isinstance(default, type):
        if not isinstance(value, dict):
            raise _Mismatch()
        names = {field.name for field in dataclasses.fields(default) if field.init}
        try:
            return type(default)(**{name: _copy_json(item) for name, item in value.items() if name in names})
        except Exception as error:
            raise _Mismatch() from error
    return _copy_json(value)


def default_option_name(default: Any) -> Optional[str]:
    """The option name a default in code stands for, or None when it is a value.

    A string is a name when it could be one: `"control"`, `"v2"`, `"gpt-4o"`.
    A string that could not be an option name, such as a sentence, is a value,
    and is not logged as if it were an option.
    """
    if isinstance(default, str) and OPTION_NAME.fullmatch(default):
        return default
    return None


def make_decision(
    decided: Mapping[str, Any],
    value: Any,
    default_name: Optional[str],
    option_version: Optional[str],
) -> "Decision[Any]":
    """A `Decision` from the wire contract's result."""
    option = decided.get("option")
    return Decision(
        key=decided["key"],
        option=option if option is not None else default_name,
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
    default: T,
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
    default: Any = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> "Decision[Any]":
    """Decide which option of an experiment applies. Local, synchronous, never raises.

        option = moda.decide("support-agent", default="control").option

        config = moda.decide("support-agent.config", default={"model": "model-a"}).value

    Args:
        key: The experiment's key in Moda.
        default: What to use when the experiment does not apply: the user is
            outside it, it is paused, or there are no rules (Moda unreachable).
            A string is an option name. Anything else is a value, and says
            what kind of value the code can use.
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
        A `Decision`. `option` is the chosen option's name and `value` is what
        to use: the option's value from the rules when it has one, else its
        name. `value` always has the kind of `default`: an option whose value
        does not fit (an object where the default is a number, a name where
        the default is a value) gives `default` with the reason
        `invalid_value`. When
        the default applies, `value` is `default`, and `option` is `default`
        if that is a name. `reason` says which happened. The decision is
        stamped on the spans the SDK sends for this conversation, so Moda can
        compare the options.
    """
    decided, entry = resolve(
        key,
        user=user,
        conversation=conversation,
        organization=organization,
        attributes=attributes,
        wait_for_rules=wait_for_rules,
        known_options=_registry.known_options(key),
        value_kind=value_kind_of(default),
    )
    default_name = default_option_name(default)
    value: Any = default
    option = decided.get("option")
    if option is not None:
        try:
            if isinstance(default, str):
                # The code branches on a string: the option's own string value
                # if it has one, else its name.
                listed = decided.get("value")
                value = listed if isinstance(listed, str) else option
            elif default is None:
                value = _copy_json(decided["value"]) if "value" in decided else option
            else:
                value = _fit(decided["value"], default)
        except (_Mismatch, KeyError):
            decided, entry, value = without_option(decided, REASON_INVALID_VALUE), None, default
    option_version = expose(decided, entry, attributes, default_name, user=user, conversation=conversation, stamp=stamp)
    return make_decision(decided, value, default_name, option_version)

