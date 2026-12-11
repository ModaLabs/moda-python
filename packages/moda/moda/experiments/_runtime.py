"""Process-wide state for experiments: where the rules come from, and the
one function every kind of decision goes through.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.parse
from typing import Any, Dict, Iterable, Mapping, Optional, Set, Tuple

from traceloop.sdk.conversation import get_conversation_id, get_user_id
from traceloop.sdk.exposures import record_exposure

from moda.experiments import _contract
from moda.experiments._rules import (
    DEFAULT_REFRESH_INTERVAL,
    Loaded,
    RulesClient,
    RulesSource,
    load_document,
    rules_url_for,
)

logger = logging.getLogger("moda.experiments")

# Limits on the `context` of an exposure, from the wire contract.
MAX_CONTEXT_ENTRIES = 32
MAX_CONTEXT_NAME = 64
MAX_CONTEXT_STRING = 256
MAX_OPTION_VERSION = 64
MAX_OPTION_NAME = 128

_SETTINGS_FEATURES = _contract.FEATURES

# Where the SDK itself turns a decision into "serve the default". The reasons
# are the wire contract's; they are named here, in one place.

#: An exposure carries `probability` only for these reasons.
REASONS_WITH_PROBABILITY = frozenset({"experiment"})

#: The chosen option's value is missing, or cannot be used as what the code
#: asked for. The contract checks the JSON kind; the SDK reports anything more
#: it checks (a dataclass that cannot be built from the value) the same way.
REASON_INVALID_VALUE = "invalid_value"

#: Stands for "no default value was given": `None` is a value.
MISSING: Any = object()

_warned_defaults: Set[str] = set()


class _Runtime:
    """Where the rules come from in this process.

    Nothing is downloaded until somebody uses experiments: `moda.init(experiments=True)`,
    an experiment defined in code, or the first decision.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client: Optional[RulesClient] = None
        self._initialized = False
        self._enabled: Optional[bool] = None
        self._api_key: Optional[str] = None
        self._endpoint: Optional[str] = None
        self._headers: Optional[Mapping[str, str]] = None
        self._rules_url: Optional[str] = None
        self._environment: Optional[str] = None
        self._interval: Optional[float] = DEFAULT_REFRESH_INTERVAL
        self._static = Loaded(None)
        self._interest = False

    # -------------------------------------------------------------- configuring

    def configure(
        self,
        *,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        headers: Optional[Mapping[str, str]] = None,
        experiments: Optional[bool] = None,
        rules: Optional[RulesSource] = None,
        rules_url: Optional[str] = None,
        rules_refresh_interval: Optional[float] = DEFAULT_REFRESH_INTERVAL,
        wait_for_rules: Optional[float] = None,
        environment: Optional[str] = None,
    ) -> None:
        """Called by `moda.init`. Never raises."""
        try:
            with self._lock:
                if self._client is not None:
                    self._client.stop()
                self._client = None
                self._initialized = True
                self._enabled = experiments
                self._api_key = api_key
                self._endpoint = endpoint
                self._headers = headers
                self._rules_url = rules_url
                self._environment = environment
                self._interval = rules_refresh_interval
                self._static = Loaded(load_document(rules))
                start = experiments is True or (experiments is None and self._interest)
            if start or (wait_for_rules and experiments is not False):
                client = self._ensure_client()
                if client is not None and wait_for_rules:
                    client.wait(wait_for_rules)
        except Exception:
            logger.debug("Moda experiments: configure failed", exc_info=True)

    def reset(self) -> None:
        """Back to the state before `moda.init`. For tests."""
        with self._lock:
            if self._client is not None:
                self._client.stop()
            self._client = None
            self._initialized = False
            self._enabled = None
            self._api_key = self._endpoint = self._rules_url = self._environment = None
            self._headers = None
            self._interval = DEFAULT_REFRESH_INTERVAL
            self._static = Loaded(None)
            self._interest = False

    def note_interest(self) -> None:
        """An experiment was defined in code: start downloading once there is a key."""
        self._interest = True
        if self._initialized and self._enabled is None and self._client is None:
            self._ensure_client()

    def set_rules(self, rules: Optional[RulesSource]) -> None:
        document = load_document(rules)
        with self._lock:
            self._static = Loaded(document)
            if self._client is not None:
                self._client.set_document(document)

    # ------------------------------------------------------------------ reading

    def _credentials(self) -> Tuple[Optional[str], Optional[Mapping[str, str]]]:
        """The rules URL and the headers to call it with."""
        api_key, endpoint, headers = self._api_key, self._endpoint, self._headers
        if not self._initialized:
            # `Moda.init` was called directly, not through `moda.init`.
            try:
                from traceloop.sdk import Moda

                client = Moda.get()
                api_key, endpoint = client.api_key, client.api_endpoint
            except Exception:
                return None, None
            # The rules must be those of the environment the traces carry,
            # here too: `configure` never ran to say which.
            self._environment = trace_environment()
        url = self._rules_url or os.getenv("MODA_RULES_URL") or rules_url_for(endpoint)
        if headers:
            return url, headers
        if api_key:
            return url, {"Authorization": f"Bearer {api_key}"}
        return None, None

    def _ensure_client(self) -> Optional[RulesClient]:
        client = self._client
        if client is not None:
            return client
        if self._enabled is False:
            return None
        with self._lock:
            if self._client is None:
                url, headers = self._credentials()
                if url is None and not self._initialized:
                    return None  # init has not run yet; try again on the next decision
                client = RulesClient(
                    url,
                    headers,
                    refresh_interval=self._interval,
                    initial=self._static.document,
                    environment=self._environment,
                )
                client.start()
                self._client = client
            return self._client

    def loaded(self, wait: Optional[float] = None) -> Loaded:
        """The rules to decide with right now. Its `document` is None when there are none."""
        client = self._client or self._ensure_client()
        if client is None:
            return self._static
        loaded = client.loaded
        if loaded.document is None and wait:
            client.wait(wait)
            loaded = client.loaded
        return loaded

    def document(self, wait: Optional[float] = None) -> Optional[Dict[str, Any]]:
        return self.loaded(wait).document

    def wait(self, timeout: Optional[float]) -> bool:
        client = self._ensure_client()
        if client is None:
            return self._static.document is not None
        return client.wait(timeout)

    async def wait_async(self, timeout: Optional[float]) -> bool:
        client = self._ensure_client()
        if client is None:
            return self._static.document is not None
        return await client.wait_async(timeout)

    def refresh(self) -> bool:
        client = self._ensure_client()
        return client.refresh() if client is not None else False

    def shutdown(self) -> None:
        client = self._client
        if client is not None:
            client.stop()


ENVIRONMENT_ATTRIBUTE = "deployment.environment"


def environment_of(resource_attributes: Any) -> Optional[str]:
    """The environment named by the resource attributes given to init, else by
    OTEL_RESOURCE_ATTRIBUTES. None when neither names one.

    The variable's values are percent-encoded, and OpenTelemetry decodes them
    for the resource the spans carry, so they are decoded here too, once.
    """
    try:
        value = (resource_attributes or {}).get(ENVIRONMENT_ATTRIBUTE)
        if not value:
            for pair in (os.getenv("OTEL_RESOURCE_ATTRIBUTES") or "").split(","):
                name, _, candidate = pair.partition("=")
                if name.strip() == ENVIRONMENT_ATTRIBUTE and candidate.strip():
                    value = urllib.parse.unquote(candidate.strip())
        return str(value) if value else None
    except Exception:
        return None


def trace_environment(resource_attributes: Any = None) -> Optional[str]:
    """The environment the spans of this process carry: the one to download rules for.

    Read from the resource the tracer exports with. That resource is built
    once, at the first init, so a later init with other attributes changes
    neither the spans nor, therefore, the rules. Before there is a tracer, it
    is what `resource_attributes` (those given to init) and the environment
    would make it.
    """
    try:
        from traceloop.sdk.tracing.tracing import TracerWrapper

        instance = getattr(TracerWrapper, "instance", None)
        provider = getattr(instance, "_TracerWrapper__tracer_provider", None)
        resource = getattr(provider, "resource", None)
        if resource is not None:
            value = resource.attributes.get(ENVIRONMENT_ATTRIBUTE)
            return str(value) if value else None
        if resource_attributes is None:
            resource_attributes = TracerWrapper.resource_attributes
    except Exception:
        pass
    return environment_of(resource_attributes)


runtime = _Runtime()


# ---------------------------------------------------------------- deciding


def resolve(
    key: str,
    *,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    default: Optional[str] = None,
    default_value: Any = MISSING,
    known_options: Optional[Iterable[str]] = None,
    known_prompt_versions: Optional[Iterable[str]] = None,
    value_kind: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Make the local decision for `key`. Never raises.

    The unit IDs default to what the SDK already carries for the conversation:
    `moda.user_id` and `moda.conversation_id`. Returns the decision in the wire
    contract's field names, the chosen option's entry from the rules (None
    when no option is served), and the settings the decision was made with.
    When no option is served, the decision's `option` and `value` are the
    caller's default name and value.
    """
    settings: Dict[str, Any] = {
        "knownOptions": known_options,
        "knownPromptVersions": known_prompt_versions,
        "valueKind": value_kind,
        "features": _SETTINGS_FEATURES,
        "default": default,
    }
    if default_value is not MISSING:
        settings["defaultValue"] = default_value
    try:
        if default is not None and not (isinstance(default, str) and _contract.OPTION_NAME.fullmatch(default)):
            _warn_default(key, default)
        context = {
            "user": user if user is not None else get_user_id(),
            "conversation": conversation if conversation is not None else get_conversation_id(),
            "organization": organization,
            "attributes": attributes,
        }
        loaded = runtime.loaded(wait_for_rules)
        decided, entry = _contract.evaluate_option(loaded.document, key, context, settings, loaded.prepared)
        return decided, entry, settings
    except Exception:
        logger.debug("Moda experiments: deciding %r failed; using the default in code", key, exc_info=True)
        nothing_known = {"key": key, "rulesVersion": None, "epoch": None, "unit": None, "unitId": None}
        return serve_default(nothing_known, "error", settings), None, settings


def _warn_default(key: str, default: Any) -> None:
    if key in _warned_defaults or len(_warned_defaults) >= 1000:
        return
    _warned_defaults.add(key)
    logger.warning(
        "Moda experiments: the default %r given for %r is not an option name, so it is ignored. `default` names "
        "an option, such as \"control\"; pass a fallback value as `default_value`.",
        default,
        key,
    )


def serve_default(decided: Mapping[str, Any], reason: str, settings: Mapping[str, Any]) -> Dict[str, Any]:
    """`decided`, turned into a decision that serves the caller's default for `reason`."""
    return _contract.serve_default(dict(decided), reason, settings)


def whole_number(value: Any) -> Optional[int]:
    """A version or epoch from the rules as an integer, or None.

    Read as a double first, as the wire contract says of every number, so a
    value past 2^53 is logged as the same integer the Node SDK logs.
    """
    as_double = _contract.number(value)
    return int(as_double) if as_double is not None and as_double.is_integer() else None


def exposure_context(attributes: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The caller's attributes as they are logged with the decision.

    The same values targeting sees (strings, finite numbers and booleans, no
    `moda.` names), kept within the limits ingest enforces. An entry over a
    limit is left out, not cut short: a shortened value would misreport what
    the decision saw.
    """
    logged: Dict[str, Any] = {}
    if not attributes or not isinstance(attributes, Mapping):
        return logged
    for name, value in attributes.items():
        if not isinstance(name, str) or not name or len(name) > MAX_CONTEXT_NAME or name.startswith("moda."):
            continue
        if not _contract.is_attribute_value(value):
            continue
        if isinstance(value, str) and len(value) > MAX_CONTEXT_STRING:
            continue
        logged[name] = value
        if len(logged) >= MAX_CONTEXT_ENTRIES:
            break
    return logged


def expose(
    decided: Mapping[str, Any],
    entry: Optional[Mapping[str, Any]],
    attributes: Optional[Mapping[str, Any]],
    *,
    user: Any = None,
    conversation: Any = None,
    stamp: bool = True,
) -> Optional[str]:
    """Log one decision on the trace. Returns the option's version, if it has one.

    Builds the wire contract's exposure object and hands it to the
    conversation scope, which stamps it on the spans the SDK sends. Every
    decision is logged, whatever its reason, unless `stamp` is False. `user`
    and `conversation` are the IDs the caller passed to the decision, if any:
    the decision is written on that conversation's or that user's spans.
    Never raises.
    """
    option_version: Optional[str] = None
    try:
        exposure: Dict[str, Any] = {"key": decided["key"]}
        option = decided.get("option")  # the option served, or the default's name
        if isinstance(option, str) and 0 < len(option) <= MAX_OPTION_NAME:
            exposure["option"] = option
        if decided.get("unit") is not None:
            exposure["unit"] = decided["unit"]
        if decided.get("unitId") is not None:
            exposure["unit_id"] = decided["unitId"]
        probability = decided.get("probability")
        if decided["reason"] in REASONS_WITH_PROBABILITY and probability is not None and 0 < probability <= 1:
            exposure["probability"] = probability
        rules_version = whole_number(decided.get("rulesVersion"))
        if rules_version is not None:
            exposure["rules_version"] = rules_version
        epoch = whole_number(decided.get("epoch"))
        if epoch is not None:
            exposure["epoch"] = epoch
        exposure["reason"] = decided["reason"]
        context = exposure_context(attributes)
        if context:
            exposure["context"] = context
        version = entry.get("version") if entry is not None else None
        if isinstance(version, str) and 0 < len(version) <= MAX_OPTION_VERSION:
            option_version = version
            exposure["option_version"] = version
        if stamp:
            record_exposure(
                exposure,
                _contract.normalize_unit_id(conversation),
                _contract.normalize_unit_id(user),
            )
    except Exception:
        logger.debug("Moda experiments: could not log the decision", exc_info=True)
    return option_version
