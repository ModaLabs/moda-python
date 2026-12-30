"""Moda SDK - LLM Observability with Automatic Conversation Threading.

Usage:
    import moda

    moda.init("YOUR_MODA_API_KEY")

    # Set conversation ID for your session (recommended)
    moda.conversation_id = "session_" + session_id

    # Your LLM calls are now automatically tracked
    from openai import OpenAI
    client = OpenAI()
    response = client.chat.completions.create(...)

    moda.flush()
"""

import os
import sys
from types import ModuleType
from typing import Any, Optional

from traceloop.sdk import DEFAULT_ENDPOINT, Instruments, Moda
from traceloop.sdk.context import (
    set_conversation_id,
    set_user_id,
    set_conversation_id_value,
    set_user_id_value,
)
from traceloop.sdk.conversation import (
    compute_conversation_id,
    get_conversation_id,
    get_user_id,
)
from traceloop.sdk.tracing.tracing import TracerWrapper
from moda.openclaw import (
    get_openclaw_env,
    get_openclaw_otel_config,
    run_openclaw_cli,
    trace_openclaw_operation,
)

# Vapi integration
from moda.vapi import (
    process_vapi_end_of_call_report,
    is_end_of_call_report,
)

# Experiments: local decisions, logged on the trace
from moda.experiments import (
    Decision,
    ExperimentDefinition,
    ExperimentRunner,
    PromptDecision,
    decide,
    define_experiment,
    experiment,
    option,
    prompt,
    get_rules,
    refresh_rules,
    set_rules,
    wait_for_rules,
    wait_for_rules_async,
)
from moda.experiments._rules import RulesSource
from moda.experiments._runtime import runtime as _experiments_runtime
from moda.experiments._runtime import trace_environment as _trace_environment

# Reported state writes, for replays
from moda.state import _use_init_settings as _use_init_settings_for_state
from moda.state import configure_state_writes, flush_state_writes, record_state_write

# Module-level instance for convenience
_moda_instance: Moda | None = None

# `moda.conversation_id` and `moda.user_id` are properties of the module (see
# _ModaModule below). Declared here, without a value, so type checkers know them.
conversation_id: Optional[str]
user_id: Optional[str]


def init(
    api_key: str | None = None,
    app_name: str | None = None,
    endpoint: str | None = None,
    exporter: Any = None,
    debug: bool = False,
    *,
    environment: str | None = None,
    experiments: bool | None = None,
    rules: RulesSource | None = None,
    rules_url: str | None = None,
    rules_refresh_interval: float | None = 30.0,
    wait_for_rules: float | None = None,
    **kwargs: Any,
) -> None:
    """Initialize Moda SDK.

    Args:
        api_key: Your Moda API key. Can also be set via MODA_API_KEY env var.
        app_name: Optional name for your application.
        endpoint: Custom ingest endpoint. Defaults to Moda's ingest endpoint.
        exporter: Custom OpenTelemetry exporter (for testing/debugging).
        debug: Enable debug mode - disables batching, enables verbose logging.
        environment: The deployment environment, such as "staging". Sent with
            traces as the `deployment.environment` resource attribute, and
            selects which environment's experiment rules are downloaded.
            Defaults to `deployment.environment` in `resource_attributes` or
            OTEL_RESOURCE_ATTRIBUTES, else "production".
        experiments: Whether to download experiment rules. True starts the
            download now, in the background. False never downloads (decisions
            use `rules` if given, else the defaults in code). By default the
            download starts when experiments are first used: an experiment
            defined in code, or the first `moda.decide`.
        rules: A rules document to start from: a dict, a JSON string, or the
            path of a JSON file. Used until a download succeeds. For tests and
            for a snapshot written at build time.
        rules_url: Where to download the rules. Defaults to `/v1/rules` on the
            ingest endpoint, or the MODA_RULES_URL env var.
        rules_refresh_interval: Seconds between refreshes when Moda's answer
            does not say how long it is good for (it normally does). None or
            0 downloads once and never refreshes, for scripts and serverless
            functions.
        wait_for_rules: Seconds to block here until the first download has
            finished. By default init does not wait.
        **kwargs: Additional arguments passed to Moda.init()
    """
    import logging

    if debug:
        # Enable verbose logging for debugging
        logging.basicConfig(level=logging.DEBUG)
        logging.getLogger("opentelemetry").setLevel(logging.DEBUG)
        logging.getLogger("opentelemetry.exporter").setLevel(logging.DEBUG)
        logging.getLogger("urllib3").setLevel(logging.DEBUG)

        # Disable batching so spans are sent immediately
        kwargs["disable_batch"] = True

        print(f"[Moda Debug] Initializing with endpoint: {endpoint or 'default'}")
        print(f"[Moda Debug] API key: {api_key[:10]}..." if api_key else "[Moda Debug] No API key provided")

    global _moda_instance
    _moda_instance = Moda()

    # The environment the traces are attributed to is the one whose rules are used.
    resource_attributes = kwargs.get("resource_attributes")
    if environment is not None:
        resource_attributes = dict(resource_attributes or {})
        resource_attributes.setdefault(_ENVIRONMENT_ATTRIBUTE, environment)
        kwargs["resource_attributes"] = resource_attributes

    # Only pass api_endpoint if explicitly provided (don't override default with None)
    init_kwargs = {
        "api_key": api_key,
        "exporter": exporter,
        **kwargs,
    }
    if app_name is not None:
        init_kwargs["app_name"] = app_name
    if endpoint is not None:
        init_kwargs["api_endpoint"] = endpoint

    _moda_instance.init(**init_kwargs)
    _use_init_settings_for_state(
        api_key,
        endpoint or kwargs.get("api_endpoint"),
        kwargs.get("enabled", True),
        _rules_headers(kwargs.get("headers")),
        getattr(TracerWrapper, "instance", None),
    )

    # The rules used are those of the environment the spans carry. The tracer's
    # resource is built at the first init, so that is where it is read from.
    rules_environment = _trace_environment(resource_attributes)

    # Experiments. Nothing is downloaded here unless asked for: see `experiments`.
    _experiments_runtime.configure(
        api_key=api_key or os.getenv("MODA_API_KEY") or os.getenv("TRACELOOP_API_KEY"),
        endpoint=(
            os.getenv("MODA_BASE_URL")
            or os.getenv("TRACELOOP_BASE_URL")
            or endpoint
            or kwargs.get("api_endpoint")
            or DEFAULT_ENDPOINT
        ),
        headers=_rules_headers(kwargs.get("headers")),
        experiments=experiments if kwargs.get("enabled", True) else False,
        rules=rules,
        rules_url=rules_url,
        rules_refresh_interval=rules_refresh_interval,
        wait_for_rules=wait_for_rules,
        environment=rules_environment,
    )

    if debug:
        print("[Moda Debug] Initialization complete")


_ENVIRONMENT_ATTRIBUTE = "deployment.environment"


def _rules_headers(headers: Any) -> dict[str, str] | None:
    """Custom auth headers given to init or MODA_HEADERS, as the trace exporter resolves them."""
    resolved = os.getenv("MODA_HEADERS") or os.getenv("TRACELOOP_HEADERS") or headers
    if isinstance(resolved, str):
        try:
            from opentelemetry.util.re import parse_env_headers

            resolved = parse_env_headers(resolved)
        except Exception:
            return None
    return dict(resolved) if resolved else None


def flush() -> None:
    """Flush all pending telemetry data."""
    if _moda_instance:
        _moda_instance.flush()
    flush_state_writes()


# ============================================================
# Module property wrapper for cleaner API
# ============================================================


class _ModaModule(ModuleType):
    """Module wrapper that adds property-style access to conversation/user IDs.

    This allows the cleaner API:
        moda.conversation_id = 'session_123'
        moda.user_id = 'user_456'

    Instead of:
        moda.set_conversation_id_value('session_123')
        moda.set_user_id_value('user_456')
    """

    @property
    def conversation_id(self) -> Optional[str]:
        """Get or set the current conversation ID.

        Example:
            moda.conversation_id = 'session_123'
            print(moda.conversation_id)  # 'session_123'
            moda.conversation_id = None  # clear
        """
        return get_conversation_id()

    @conversation_id.setter
    def conversation_id(self, value: Optional[str]) -> None:
        set_conversation_id_value(value)

    @property
    def user_id(self) -> Optional[str]:
        """Get or set the current user ID.

        Example:
            moda.user_id = 'user_456'
            print(moda.user_id)  # 'user_456'
            moda.user_id = None  # clear
        """
        return get_user_id()

    @user_id.setter
    def user_id(self, value: Optional[str]) -> None:
        set_user_id_value(value)


# Replace this module with our property-enabled wrapper
# This is a standard Python pattern for adding properties to modules
_original_module = sys.modules[__name__]
_wrapped_module = _ModaModule(__name__)
_wrapped_module.__dict__.update(_original_module.__dict__)
sys.modules[__name__] = _wrapped_module


__all__ = [
    "init",
    "flush",
    "conversation_id",
    "user_id",
    "set_conversation_id",
    "set_user_id",
    "set_conversation_id_value",
    "set_user_id_value",
    "get_conversation_id",
    "get_user_id",
    "compute_conversation_id",
    "get_openclaw_otel_config",
    "get_openclaw_env",
    "trace_openclaw_operation",
    "run_openclaw_cli",
    "Instruments",
    "Moda",
    # Vapi integration
    "process_vapi_end_of_call_report",
    "is_end_of_call_report",
    # Experiments
    "decide",
    "define_experiment",
    "option",
    "experiment",
    "prompt",
    "wait_for_rules",
    "wait_for_rules_async",
    "set_rules",
    "get_rules",
    "refresh_rules",
    "Decision",
    "PromptDecision",
    "ExperimentDefinition",
    "ExperimentRunner",
    # Reported state writes
    "configure_state_writes",
    "record_state_write",
]
