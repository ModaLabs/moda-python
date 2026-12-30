"""moda.init() when a provider's library is installed but its instrumentation is not, or is broken."""

import builtins
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from traceloop.sdk.instruments import Instruments
from traceloop.sdk.tracing import tracing
from traceloop.sdk.utils import package_check

# EMBEDDINGS and WEB select spans that others make, so they have no instrumentation of their own.
INSTRUMENTED = [
    instrument for instrument in Instruments if instrument not in (Instruments.EMBEDDINGS, Instruments.WEB)]

# moda-ai depends on these instrumentations, so a missing one is a broken install.
REQUIRED = {
    Instruments.ANTHROPIC,
    Instruments.OPENAI,
    Instruments.PYMYSQL,
    Instruments.REDIS,
    Instruments.REQUESTS,
    Instruments.URLLIB3,
}


@pytest.fixture
def import_instrumentation(monkeypatch):
    """Replaces what tracing.py gets when it imports an instrumentation package."""
    replacement = MagicMock()
    real_import = builtins.__import__

    def fake_import(name, globals=None, *args, **kwargs):
        if name.startswith("opentelemetry.instrumentation.") and globals is vars(tracing):
            return replacement(name)
        return real_import(name, globals, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    return replacement


def is_library(name):
    return not name.startswith(("opentelemetry-instrumentation-", "moda-"))


def init(instrument):
    return tracing.init_instrumentations(False, None, instruments={instrument})


@pytest.mark.parametrize("instrument", INSTRUMENTED)
def test_missing_instrumentation_is_skipped(instrument, import_instrumentation, monkeypatch, caplog):
    monkeypatch.setattr(tracing, "is_package_installed", is_library)

    def not_installed(name):
        raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    import_instrumentation.side_effect = not_installed
    caplog.set_level(logging.DEBUG)

    assert init(instrument) is False

    import_instrumentation.assert_called_once()
    [record] = caplog.records
    if instrument in REQUIRED:
        assert record.levelno == logging.ERROR
    else:
        assert record.levelno == logging.DEBUG
        # The root logging functions would add a handler to the app's root logger.
        assert record.name == tracing.__name__


@pytest.mark.parametrize("instrument,library,package,module", [
    (Instruments.BEDROCK, "boto3", "opentelemetry-instrumentation-bedrock", "bedrock"),
    (Instruments.CLAUDE_AGENT_SDK, "claude-agent-sdk", "moda-claude-agent-sdk", "claude_agent_sdk"),
])
def test_installed_instrumentation_without_its_module_is_reported(
    instrument, library, package, module, import_instrumentation, monkeypatch, caplog
):
    monkeypatch.setattr(package_check, "installed_packages", {library, package})
    name = f"opentelemetry.instrumentation.{module}"
    import_instrumentation.side_effect = ModuleNotFoundError(f"No module named '{name}'", name=name)

    assert init(instrument) is False

    [record] = caplog.records
    assert record.levelno == logging.ERROR


@pytest.mark.parametrize("error", [
    ModuleNotFoundError("No module named 'tokenizers'", name="tokenizers"),
    ModuleNotFoundError(
        "No module named 'opentelemetry.instrumentation.x.y'", name="opentelemetry.instrumentation.x.y"
    ),
    # In opentelemetry-instrumentation, which every instrumentation imports.
    ModuleNotFoundError(
        "No module named 'opentelemetry.instrumentation.utils'", name="opentelemetry.instrumentation.utils"
    ),
    ImportError("cannot import name 'x'", name="opentelemetry.instrumentation.x"),
    RuntimeError("boom"),
], ids=["dependency", "submodule", "base", "name", "other"])
@pytest.mark.parametrize("instrument", INSTRUMENTED)
def test_broken_instrumentation_is_reported(instrument, error, import_instrumentation, monkeypatch, caplog):
    monkeypatch.setattr(tracing, "is_package_installed", is_library)
    import_instrumentation.side_effect = error

    assert init(instrument) is False

    [record] = caplog.records
    assert record.levelno >= logging.WARNING
    assert str(error) in record.getMessage()


@pytest.mark.parametrize("instrument,distribution", [
    (Instruments.ALEPHALPHA, "aleph-alpha-client"),
    (Instruments.HAYSTACK, "haystack-ai"),
    (Instruments.WATSONX, "ibm_watson_machine_learning"),
    (Instruments.WATSONX, "ibm_watsonx_ai"),
    (Instruments.WEAVIATE, "weaviate-client"),
])
def test_provider_is_found_by_its_published_name(instrument, distribution, import_instrumentation, monkeypatch):
    name = package_check._get_package_name(SimpleNamespace(name=distribution))
    monkeypatch.setattr(package_check, "installed_packages", {name})

    assert init(instrument) is True

    import_instrumentation.assert_called_once()
