"""Records what an upstream service's sampling would leave out.

A request can arrive marked as not sampled, by a `traceparent` header that ends in `-00`. That is about the traces of
the service that sent it. The model calls made during the request are still Moda's to record.
"""

import copy
import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import (
    INVALID_SPAN,
    Link,
    SpanContext,
    SpanKind,
    TraceFlags,
    TraceState,
    get_current_span,
    set_span_in_context,
)
from opentelemetry.util.types import Attributes

logger = logging.getLogger(__name__)


class RecordUnsampled(Sampler):
    """For the tracer provider that Moda makes: records the spans whose parent is not sampled.

    They stay without the sampled flag. So other exporters skip them, and the app passes the flag on as it came. The
    wrapped sampler decides as it would if the span had no parent.
    """

    def __init__(self, sampler: Sampler) -> None:
        self._sampler = sampler

    def should_sample(
        self,
        parent_context: Optional[Context],
        trace_id: int,
        name: str,
        kind: Optional[SpanKind] = None,
        attributes: Attributes = None,
        links: Optional[Sequence[Link]] = None,
        trace_state: Optional[TraceState] = None,
    ) -> SamplingResult:
        def decide(context: Optional[Context]) -> SamplingResult:
            return self._sampler.should_sample(context, trace_id, name, kind, attributes, links, trace_state)

        result = decide(parent_context)
        parent = get_current_span(parent_context).get_span_context()
        if result.decision is not Decision.DROP or not parent.is_valid or parent.trace_flags.sampled:
            return result
        alone = decide(set_span_in_context(INVALID_SPAN, parent_context))
        if alone.decision is Decision.DROP:
            return result
        return SamplingResult(Decision.RECORD_ONLY, alone.attributes, result.trace_state)

    def get_description(self) -> str:
        return f"RecordUnsampled{{{self._sampler.get_description()}}}"


def as_sampled(span: ReadableSpan) -> ReadableSpan:
    """`span`, or a sampled copy: OpenTelemetry's processors skip a span that is recorded but not sampled."""
    context = span.context
    if context is None or context.trace_flags.sampled:
        return span
    sampled = copy.copy(span)
    sampled._context = SpanContext(
        context.trace_id, context.span_id, context.is_remote,
        TraceFlags(context.trace_flags | TraceFlags.SAMPLED), context.trace_state)
    return sampled


_warned = False


def warn_not_recorded() -> None:
    """Says once that the app's sampler left out a call."""
    global _warned
    if _warned:
        return
    _warned = True
    logger.warning(
        "Some LLM calls are not being sent to Moda: this app's OpenTelemetry sampler leaves out their traces, as it "
        "does for a request that arrives marked as not sampled. To send them without changing your own traces, see "
        "\"Requests that are not sampled\" in the README of moda-ai.")


class _Reporting(Sampler):
    """Decides exactly as the app's sampler does, and warns when that leaves out a span."""

    def __init__(self, sampler: Sampler) -> None:
        self._sampler = sampler

    def should_sample(self, *args: Any, **kwargs: Any) -> SamplingResult:
        result = self._sampler.should_sample(*args, **kwargs)
        if result.decision is Decision.DROP:
            warn_not_recorded()
        return result

    def get_description(self) -> str:
        return self._sampler.get_description()


@contextmanager
def reporting_left_out_calls(provider: Any) -> Iterator[None]:
    """The tracers that instrumentations get from `provider` inside warn when its sampler leaves out a call.

    A span that is left out reaches no processor, so only its tracer can tell. A tracer keeps the sampler that the
    provider has when it is made, and the provider gets its own back right after.
    """
    sampler = getattr(provider, "sampler", None)
    if not isinstance(sampler, Sampler) or isinstance(sampler, RecordUnsampled):
        yield
        return
    provider.sampler = _Reporting(sampler)
    try:
        yield
    finally:
        provider.sampler = sampler
