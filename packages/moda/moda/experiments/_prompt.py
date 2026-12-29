"""`moda.prompt`: the decision call for versions of one prompt."""

from __future__ import annotations

from typing import Any, Mapping, Optional, TypeVar, overload

from traceloop.sdk.exposures import record_prompt_version

from moda.experiments import _contract
from moda.experiments._decide import make_decision
from moda.experiments._runtime import expose, resolve
from moda.experiments._types import PromptDecision

T = TypeVar("T")


@overload
def prompt(
    key: str,
    *,
    default: Optional[str] = None,
    default_value: Optional[str] = None,
    versions: Mapping[str, T],
    experiment: Optional[str] = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> PromptDecision[Optional[T]]: ...


@overload
def prompt(
    key: str,
    *,
    default: Optional[str] = None,
    default_value: Optional[str] = None,
    versions: None = None,
    experiment: Optional[str] = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> PromptDecision[None]: ...


def prompt(
    key: str,
    *,
    default: Optional[str] = None,
    default_value: Optional[str] = None,
    versions: Optional[Mapping[str, Any]] = None,
    experiment: Optional[str] = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    stamp: bool = True,
) -> "PromptDecision[Any]":
    """Decide which version of a prompt to use. Local, synchronous, never raises.

        chosen = moda.prompt(
            "support.triage",
            default_value="pv_6f1d2c",
            versions={"pv_6f1d2c": TRIAGE_V6, "pv_a90b37": TRIAGE_V7},
        )
        messages = [{"role": "system", "content": chosen.value}, ...]

    The same call as `moda.decide`, for an experiment whose options are prompt
    versions. The model calls that follow in this conversation are attributed
    to the version used, with the attributes Moda already reads for prompts:
    `moda.prompt_key` and `moda.prompt_version_id`.

    Args:
        key: The prompt's key. Also the experiment's key, unless `experiment` is given.
        default: The name of the option to report when the experiment serves
            none, as in `moda.decide`.
        default_value: The prompt version ID to use when the experiment
            serves no option.
        versions: Version ID to that version's content, as this process has
            it (for example from the prompts lockfile). When given, `value`
            is the content of the version used, and a version the rules
            choose that is not here is not served: the reason is
            `unknown_option`.
        experiment: The experiment's key, when it is not the prompt's key.
        user, conversation, organization, attributes, wait_for_rules, stamp: As in `moda.decide`.

    Returns:
        A `PromptDecision`: `version_id` is the version to use, `prompt_key`
        its prompt, `value` its content when `versions` was given. An option
        that references no prompt version is not served: the reason is
        `invalid_value`.
    """
    decided, entry, _ = resolve(
        experiment or key,
        user=user,
        conversation=conversation,
        organization=organization,
        attributes=attributes,
        wait_for_rules=wait_for_rules,
        default=default,
        known_prompt_versions=versions.keys() if versions is not None else None,
        value_kind="prompt",
    )
    prompt_key = key
    version_id = default_value
    if entry is not None:
        reference = entry["prompt"]  # the decision made sure of it
        version_id = reference["versionId"]
        named = reference.get("key")
        if isinstance(named, str) and named:
            prompt_key = named
    value = versions.get(version_id) if versions is not None and version_id is not None else None
    option_version = expose(decided, entry, attributes, user=user, conversation=conversation, stamp=stamp)
    if version_id and stamp:
        record_prompt_version(
            prompt_key, version_id, _contract.normalize_unit_id(conversation), _contract.normalize_unit_id(user)
        )
    base = make_decision(decided, value, option_version)
    return PromptDecision(
        key=base.key,
        option=base.option,
        value=base.value,
        reason=base.reason,
        probability=base.probability,
        rules_version=base.rules_version,
        epoch=base.epoch,
        unit=base.unit,
        unit_id=base.unit_id,
        option_version=base.option_version,
        prompt_key=prompt_key,
        version_id=version_id,
    )
