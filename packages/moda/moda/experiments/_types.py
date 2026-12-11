"""The result of an experiment decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Literal, Optional, TypeVar

T = TypeVar("T")

Reason = Literal[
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
]
"""Why a decision came out the way it did. The list is closed by the wire contract.

- `experiment`: the unit is in the experiment and the split chose the option.
  The only reason Moda's analysis counts.
- `override`: the unit was forced into the option, for testing.
- `targeting_miss`, `traffic_miss`: the unit is outside the experiment.
- `disabled`: the experiment is paused.
- `default`: the rules have no experiment with this key.
- `no_rules`: no usable rules yet (not fetched, or Moda unreachable with no snapshot).
- `unknown_option`: the rules chose an option this process does not have in code.
- `invalid_value`: the code asked for a typed value, and the chosen option's
  value is missing or not the kind of value the code can use.
- `missing_unit`: no ID was given for what the experiment randomizes on.
- `unsupported`: the experiment needs a newer SDK.
- `error`: the experiment's rules are malformed.
- `fallback`: reserved for cloud decisions; this SDK never returns it.

Every reason except `experiment` and `override` means no option was served,
and the default given in code was returned.
"""

Unit = Literal["user", "conversation", "organization"]


@dataclass(frozen=True)
class Decision(Generic[T]):
    """One experiment decision.

    `option` is the name to branch on and `value` is the value to use. The
    rest says why, and is what Moda logs with the trace.
    """

    key: str
    """The experiment key asked for."""

    option: Optional[str]
    """The name of the option served. When none is served: the default name
    given in code, or None when none was given."""

    value: T
    """What to use: the served option's value, or the default value given in
    code. None for an option that is only a name."""

    reason: Reason
    """Why. See `Reason`."""

    probability: Optional[float] = None
    """The chance of this option for a unit in the experiment. Set only when
    the reason is `experiment`."""

    rules_version: Optional[int] = None
    """The version of the rules document the decision was made with."""

    epoch: Optional[int] = None
    """The experiment's policy epoch. Goes up each time its split changes."""

    unit: Optional[Unit] = None
    """What the experiment randomizes on."""

    unit_id: Optional[str] = None
    """The ID that was hashed."""

    option_version: Optional[str] = None
    """The chosen option's version hash from the rules, when it has one."""


@dataclass(frozen=True)
class PromptDecision(Decision[T]):
    """A decision between versions of one prompt.

    `version_id` is the prompt version to use. `value` is that version's
    content when the caller passed `versions`, else None.
    """

    prompt_key: str = ""
    """The prompt's key in Moda's prompt registry."""

    version_id: Optional[str] = None
    """The prompt version to use: the chosen one, or the default in code."""
