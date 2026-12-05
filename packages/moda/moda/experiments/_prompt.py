"""`moda.prompt`: the decision call for versions of one prompt."""

from __future__ import annotations

from typing import Any, Mapping, Optional, TypeVar, overload

from traceloop.sdk.exposures import record_prompt_version

from moda.experiments import _contract
from moda.experiments._decide import make_decision
from moda.experiments._runtime import (
    REASON_NOT_A_PROMPT,
    expose,
    resolve,
    without_option,
)
from moda.experiments._types import PromptDecision

T = TypeVar("T")


@overload
def prompt(
    key: str,
    *,
    default: Optional[str] = None,
    versions: Mapping[str, T],
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    experiment: Optional[str] = None,
    stamp: bool = True,
) -> PromptDecision[Optional[T]]: ...


@overload
def prompt(
    key: str,
    *,
    default: Optional[str] = None,
    versions: None = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    experiment: Optional[str] = None,
    stamp: bool = True,
) -> PromptDecision[None]: ...


def prompt(
    key: str,
    *,
    default: Optional[str] = None,
    versions: Optional[Mapping[str, Any]] = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    experiment: Optional[str] = None,
    stamp: bool = True,
) -> "PromptDecision[Any]":
    """Decide which version of a prompt to use. Local, synchronous, never raises.

        chosen = moda.prompt(
            "support.triage",
            default="pv_6f1d2c",
            versions={"pv_6f1d2c": TRIAGE_V6, "pv_a90b37": TRIAGE_V7},
        )
        messages = [{"role": "system", "content": chosen.value}, ...]

    The same call as `moda.decide`, for an experiment whose options are prompt
    versions. The model calls that follow in this conversation are attributed
    to the version used, with the attributes Moda already reads for prompts:
    `moda.prompt_key` and `moda.prompt_version_id`.

    Args:
        key: The prompt's key. Also the experiment's key, unless `experiment` is given.
        default: The prompt version ID to use when the experiment does not
            apply or the rules cannot be reached.
        versions: Version ID to that version's content, as this process has
            it (for example from the prompts lockfile). When given, `value`
            is the content of the version used, and a version the rules
            choose that is not here gives the default with the reason
            `unknown_option`.
        experiment: The experiment's key, when it is not the prompt's key.
        user, conversation, organization, attributes, wait_for_rules, stamp: As in `moda.decide`.

    Returns:
        A `PromptDecision`: `version_id` is the version to use, `prompt_key`
        its prompt, `value` its content when `versions` was given.
    """
    decided, entry = resolve(
        experiment or key,
        user=user,
        conversation=conversation,
        organization=organization,
        attributes=attributes,
        wait_for_rules=wait_for_rules,
        known_prompt_versions=versions.keys() if versions is not None else None,
    )
    prompt_key = key
    version_id = default
    if decided.get("option") is not None:
        reference = entry.get("prompt") if entry is not None else None
        chosen = reference.get("versionId") if isinstance(reference, dict) else None
        if not isinstance(chosen, str) or not chosen:
            # The option is not a prompt version, so there is nothing to serve.
            decided, entry = without_option(decided, REASON_NOT_A_PROMPT), None
        else:
            version_id = chosen
            named = reference.get("key") if isinstance(reference, dict) else None
            if isinstance(named, str) and named:
                prompt_key = named
    value = versions.get(version_id) if versions is not None and version_id is not None else None
    option_version = expose(decided, entry, attributes, user=user, conversation=conversation, stamp=stamp)
    if version_id and stamp:
        record_prompt_version(
            prompt_key, version_id, _contract.normalize_unit_id(conversation), _contract.normalize_unit_id(user)
        )
    base = make_decision(decided, value, None, option_version)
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
