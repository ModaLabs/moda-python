"""Tells which spans only describe web requests, for `limit_capture` to leave out of Moda.

FastAPI (from 0.142.0) and others make spans without an instrumentation package, for each request and for their own
steps in it. There is no list of such libraries here. A span counts if its scope is certainly a library's, and that
library is for the web. When the scope could be the app's own, it does not.
"""

import functools
from importlib.metadata import PackageNotFoundError, distribution
from typing import AbstractSet, Optional, Set

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_AGENT_NAME
from opentelemetry.trace import SpanKind

from traceloop.sdk.instruments import Instruments

_INSTRUMENTATIONS = "opentelemetry.instrumentation."
_CLIENTS = {_INSTRUMENTATIONS + client.value: client for client in (Instruments.REQUESTS, Instruments.URLLIB3)}
_WEB_TOPIC = "Topic :: Internet :: WWW/HTTP"
_WEB_ATTRIBUTES = ("http.", "url.")
_MODEL_ATTRIBUTES = ("gen_ai.", "llm.", "openinference.")


def _scope(span: ReadableSpan) -> str:
    return span.instrumentation_scope.name if span.instrumentation_scope else ""


@functools.lru_cache(maxsize=1024)
def is_web_library(scope: str, version: Optional[str]) -> bool:
    """Whether `scope` is an installed package that says it is for the web, as all web frameworks and clients do."""
    try:
        parts = scope.split(".")
        for length in range(len(parts), 0, -1):
            try:
                package = distribution("-".join(parts[:length]))
                break
            except PackageNotFoundError:
                continue
        else:
            return False
        if len(parts) == 1 and version != package.version:
            return False  # one word can be a name the app chose
        if package.read_text("direct_url.json"):
            return False  # installed from a folder, a file or a repository, so it can be the app itself
        return any(topic.startswith(_WEB_TOPIC) for topic in package.metadata.get_all("Classifier") or ())
    except Exception:
        return False


def _is_model_span(span: ReadableSpan) -> bool:
    # Moda puts the agent's name on every span inside an agent.
    return any(key.startswith(_MODEL_ATTRIBUTES) and key != GEN_AI_AGENT_NAME for key in span.attributes or {})


def is_app_data(name: str) -> bool:
    """Whether an attribute or event is of a model call or of Moda. An app can put those on the span that is current,
    which in a request is the web framework's."""
    return name.startswith((*_MODEL_ATTRIBUTES, "moda.", "traceloop."))


class WebSpans:
    """The web spans among those one processor receives."""

    def __init__(self, instruments: AbstractSet[Instruments]) -> None:
        self._instruments = instruments
        # Instrumentations of web servers. Their spans inside a request have no web attributes when they start.
        self._servers: Set[str] = set()

    def is_web(self, span: ReadableSpan) -> bool:
        scope = _scope(span)
        if scope in _CLIENTS:
            return True
        if _is_model_span(span):
            return False
        if scope.startswith(_INSTRUMENTATIONS):
            return scope in self._servers or any(key.startswith(_WEB_ATTRIBUTES) for key in span.attributes or {})
        return is_web_library(scope, span.instrumentation_scope.version if span.instrumentation_scope else None)

    def leaves_out(self, span: ReadableSpan) -> bool:
        """Whether a span that starts now is left out."""
        scope = _scope(span)
        if not self.is_web(span):
            return False
        if scope.startswith(_INSTRUMENTATIONS) and span.kind != SpanKind.CLIENT:
            self._servers.add(scope)
        return Instruments.WEB not in self._instruments and _CLIENTS.get(scope) not in self._instruments
