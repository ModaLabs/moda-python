"""Experiments: decide locally which option a user gets, and log it on the trace.

Three levels, each a layer on the one before:

    # 1. Name only: branch on the option's name.
    option = moda.decide("support-agent", default="control").option

    # 2. Typed values: the options are values written in code.
    config = moda.define_experiment(
        "support-agent.config",
        options={"control": Config("model-a"), "candidate": Config("model-b")},
        default="control",
    ).decide().value

    # 3. Wrapped functions: the options are functions; only the chosen one runs.
    @moda.option("support-agent", "v2")
    def agent_v2(message): ...

    reply = moda.experiment("support-agent", default=agent_v1).run(message)

The rules (who gets what) are downloaded from Moda in the background and kept
in memory, so a decision is a local, synchronous call that never raises. If
Moda cannot be reached the last good rules keep being used, and with no rules
at all every decision returns the default written in code.

Everything here is also available on `moda` itself.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from traceloop.sdk.exposures import (
    EXPOSURES_ATTRIBUTE,
    clear_exposures,
    get_exposures,
)

from moda.experiments._decide import decide
from moda.experiments._options import (
    ExperimentDefinition,
    ExperimentRunner,
    define_experiment,
    experiment,
    option,
)
from moda.experiments._prompt import prompt
from moda.experiments._registry import RegisteredOption, registered_experiments
from moda.experiments._rules import RulesClient, RulesSource
from moda.experiments._runtime import runtime as _state
from moda.experiments._types import Decision, PromptDecision, Reason, Unit


def wait_for_rules(timeout: float = 1.0) -> bool:
    """Wait until the first rules download has finished, at most `timeout` seconds.

    For a script or a serverless function that should decide with real rules
    on its first call. Returns whether there are rules to decide with. Returns
    at once when there already are (a snapshot passed to `moda.init` counts).
    Never raises.
    """
    try:
        return _state.wait(timeout)
    except Exception:
        return False


async def wait_for_rules_async(timeout: float = 1.0) -> bool:
    """`wait_for_rules` for asyncio code: does not block the event loop."""
    try:
        return await _state.wait_async(timeout)
    except Exception:
        return False


def set_rules(rules: Optional[RulesSource]) -> None:
    """Use this rules document: a dict, a JSON string, or the path of a JSON file.

    For tests, and for a snapshot written at build time. A later download
    replaces it; pass `experiments=False` to `moda.init` to never download.
    `None` removes it. Never raises: rules that cannot be read are ignored
    with a warning.
    """
    try:
        _state.set_rules(rules)
    except Exception:
        pass


def get_rules() -> Optional[Dict[str, Any]]:
    """The rules document decisions are made with right now, or None."""
    try:
        return _state.document()
    except Exception:
        return None


def refresh_rules() -> bool:
    """Refresh the rules and return whether the download succeeded.

    May wait for two requests of up to five seconds each: the in-flight download and a shared fresh download.
    During backoff, keep the current rules and return False without sending a request.
    """
    try:
        return _state.refresh()
    except Exception:
        return False


__all__: List[str] = [
    "EXPOSURES_ATTRIBUTE",
    "Decision",
    "ExperimentDefinition",
    "ExperimentRunner",
    "PromptDecision",
    "Reason",
    "RegisteredOption",
    "RulesClient",
    "Unit",
    "clear_exposures",
    "decide",
    "define_experiment",
    "experiment",
    "get_exposures",
    "get_rules",
    "option",
    "prompt",
    "refresh_rules",
    "registered_experiments",
    "set_rules",
    "wait_for_rules",
    "wait_for_rules_async",
]
