"""Keeps each trace request within the size that Moda accepts."""

import logging
import time
from collections.abc import Mapping
from itertools import chain
from typing import Dict, List, Optional, Sequence, Tuple

from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult

logger = logging.getLogger(__name__)

# Moda refuses a larger request body, and with it every span in the request.
MAX_REQUEST_BYTES = 5_000_000

# More than protobuf adds around one attribute, list item, event, link or span.
_FIELD_BYTES = 16
_SPAN_BYTES = 160


class SplittingSpanExporter(OTLPSpanExporter):
    """
    The OTLP/HTTP exporter, sending spans that are too large for one request in several.

    Each part is an ordinary export with its own timeout and retries, like a smaller batch.
    """

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        parts = _split(spans)
        if parts is None:
            return super().export(spans)

        all_sent = True
        unsent = 0
        seconds_failing = 0.0
        for part, oversized_bytes in parts:
            # While Moda is unreachable, don't hold up a flush for one timeout per part.
            if getattr(self, "_shutdown", False) or seconds_failing >= self._timeout_seconds():
                sent = False
                unsent += len(part)
            else:
                started = time.monotonic()
                sent = self._export_part(part)
                if not sent:
                    seconds_failing += time.monotonic() - started
            all_sent = all_sent and sent
            if oversized_bytes and not sent:
                logger.warning(
                    "Moda could not send span %r (span ID %016x): it is %d bytes, and a request can have at most %d.",
                    part[0].name[:100],
                    part[0].get_span_context().span_id,
                    oversized_bytes,
                    MAX_REQUEST_BYTES,
                )
        if unsent:
            logger.warning(
                "Moda gave up on %d spans of a large batch: the exporter was shut down or requests kept failing.",
                unsent,
            )
        return SpanExportResult.SUCCESS if all_sent else SpanExportResult.FAILURE

    def _export_part(self, part: List[ReadableSpan]) -> bool:
        try:
            return super().export(part) is SpanExportResult.SUCCESS
        except Exception:
            logger.exception("Exception while exporting part of a large batch.")
            return False

    def _timeout_seconds(self) -> float:
        # opentelemetry-exporter-otlp-proto-http 1.45 moved the timeout to its HTTP client.
        holder = self if hasattr(self, "_timeout") else getattr(self, "_client", None)
        return getattr(holder, "_timeout", 10)


def _split(spans: Sequence[ReadableSpan]) -> Optional[List[Tuple[List[ReadableSpan], int]]]:
    """
    Returns the spans of each request to send, or None to send them all in one.

    A trace stays in one request if it fits in one.
    A span that is too large on its own is returned with its size. Those come last, because a
    server with a higher limit can still accept them and Moda's refusal must not delay the others.
    """
    try:
        if _at_most(spans) <= MAX_REQUEST_BYTES or encode_spans(spans).ByteSize() <= MAX_REQUEST_BYTES:
            return None

        # Moda reads some properties of a call from other spans of its trace in the same request.
        traces: Dict[int, List[Tuple[ReadableSpan, int]]] = {}
        oversized: List[Tuple[List[ReadableSpan], int]] = []
        for span in spans:
            # Includes the resource, which spans in one request share, so a part is never above its sum.
            span_bytes = encode_spans([span]).ByteSize()
            if span_bytes > MAX_REQUEST_BYTES:
                oversized.append(([span], span_bytes))
            else:
                traces.setdefault(span.get_span_context().trace_id, []).append((span, span_bytes))

        parts: List[Tuple[List[ReadableSpan], int]] = []
        part: List[ReadableSpan] = []
        part_bytes = 0
        for trace in traces.values():
            trace_bytes = sum(span_bytes for _, span_bytes in trace)
            for index, (span, span_bytes) in enumerate(trace):
                # Start a request with the trace if that keeps it whole, and otherwise when the next span doesn't fit.
                whole = index == 0 and trace_bytes <= MAX_REQUEST_BYTES
                if part and part_bytes + (trace_bytes if whole else span_bytes) > MAX_REQUEST_BYTES:
                    parts.append((part, 0))
                    part, part_bytes = [], 0
                part.append(span)
                part_bytes += span_bytes
        if part:
            parts.append((part, 0))
        return parts + oversized
    except Exception:
        # The exporter reports spans that can't be encoded.
        logger.debug("Could not measure a batch of spans", exc_info=True)
        return None


def _at_most(spans: Sequence[ReadableSpan]) -> int:
    """A size the encoded spans can't exceed. Encoding them to find out would double the work of every export."""
    total = 0
    shared = {}
    for span in spans:
        # Encoded once for each pair at most.
        shared[id(span.resource), id(span.instrumentation_scope)] = (span.resource, span.instrumentation_scope)
        total += _SPAN_BYTES + _value_at_most(span.name) + _value_at_most(span.attributes)
        total += _value_at_most(span.status.description) + _value_at_most(span.get_span_context().trace_state)
        for event in span.events:
            total += _FIELD_BYTES + _value_at_most(event.name) + _value_at_most(event.attributes)
        for link in span.links:
            total += 2 * _FIELD_BYTES + _value_at_most(link.attributes)
    for holder in chain.from_iterable(shared.values()):
        for field in ("name", "version", "schema_url", "attributes"):
            total += _FIELD_BYTES + _value_at_most(getattr(holder, field, None))
    return total


def _value_at_most(value: object) -> int:
    if isinstance(value, str):
        return _FIELD_BYTES + (len(value) if value.isascii() else len(value.encode("utf-8", "surrogatepass")))
    if value is None or isinstance(value, (bool, int, float)):
        return _FIELD_BYTES
    if isinstance(value, (list, tuple)):
        return _FIELD_BYTES + sum(map(_value_at_most, value))
    if isinstance(value, Mapping):
        # A span's attributes copy to a plain dict, which is several times faster to read.
        items = value.copy() if hasattr(value, "copy") else value
        total = _FIELD_BYTES + 2 * _FIELD_BYTES * len(items)
        for key, item in items.items():
            if type(item) is str and type(key) is str and item.isascii() and key.isascii():
                total += len(key) + len(item)
            else:
                total += _value_at_most(key) + _value_at_most(item)
        return total
    if isinstance(value, bytes):
        return _FIELD_BYTES + len(value)
    return MAX_REQUEST_BYTES + 1  # Unknown, so measure it.
