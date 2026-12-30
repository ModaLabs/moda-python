import importlib.util
import pathlib
import sys
import types

import pytest
from claude_agent_sdk._internal import client as internal_client
from claude_agent_sdk._internal.transport import subprocess_cli
from fake_cli import FakeCLI
from opentelemetry.instrumentation.claude_agent_sdk import ClaudeAgentSDKInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


@pytest.fixture(autouse=True)
def no_content_setting(monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)


@pytest.fixture
def span_exporter():
    return InMemorySpanExporter()


@pytest.fixture
def tracer_provider(span_exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture
def instrumentor(tracer_provider):
    instrumentor = ClaudeAgentSDKInstrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider, skip_dep_check=True)
    yield instrumentor
    instrumentor.uninstrument()


@pytest.fixture
def cli(monkeypatch):
    """Replaces the Claude Code process. The SDK itself is the real one."""

    class CLI(FakeCLI):
        turns = []

    monkeypatch.setattr(subprocess_cli, "SubprocessCLITransport", CLI)
    monkeypatch.setattr(internal_client, "SubprocessCLITransport", CLI)
    return CLI


@pytest.fixture
def moda(monkeypatch):
    """The Moda SDK's own conversation and exposures modules, without the rest of it."""
    source = pathlib.Path(__file__).parents[2] / "moda" / "traceloop" / "sdk"
    for name in ("traceloop", "traceloop.sdk"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    loaded = types.SimpleNamespace()
    for name in ("conversation", "exposures"):
        spec = importlib.util.spec_from_file_location(f"traceloop.sdk.{name}", source / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        setattr(loaded, name, module)
    return loaded
