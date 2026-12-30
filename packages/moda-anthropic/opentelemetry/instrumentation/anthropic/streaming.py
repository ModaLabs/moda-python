import asyncio
import inspect
import logging
import time
import weakref
from typing import Optional

from opentelemetry._logs import Logger
from opentelemetry.instrumentation.anthropic.config import Config
from opentelemetry.instrumentation.anthropic.event_emitter import (
    emit_streaming_response_events,
)
from opentelemetry.instrumentation.anthropic.recorded_call import (
    end_with_error,
    recorded_call,
    unrecorded_call,
)
from opentelemetry.instrumentation.anthropic.span_utils import (
    set_streaming_response_attributes,
)
from opentelemetry.instrumentation.anthropic.utils import (
    CACHE_CREATION_INPUT_TOKENS,
    CACHE_READ_INPUT_TOKENS,
    content_override,
    count_prompt_tokens_from_request,
    dont_throw,
    error_metrics_attributes,
    set_compaction_attributes,
    set_span_attribute,
    shared_metrics_attributes,
    should_emit_events,
    usage_totals,
    with_content_override,
)
from opentelemetry.metrics import Counter, Histogram
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace.status import Status, StatusCode
from wrapt import ObjectProxy

from anthropic._streaming import AsyncStream, Stream

logger = logging.getLogger(__name__)


@dont_throw
def _process_response_item(item, complete_response):
    if item.type == "message_start":
        complete_response["model"] = item.message.model
        complete_response["usage"] = dict(item.message.usage)
        complete_response["id"] = item.message.id
    elif item.type == "content_block_start":
        index = item.index
        if len(complete_response.get("events")) <= index:
            complete_response["events"].append(
                {"index": index, "text": "", "type": item.content_block.type}
            )
            if item.content_block.type == "tool_use":
                complete_response["events"][index]["id"] = item.content_block.id
                complete_response["events"][index]["name"] = item.content_block.name
                complete_response["events"][index]["input"] = """"""
    elif item.type == "content_block_delta":
        index = item.index
        if item.delta.type == "thinking_delta":
            complete_response["events"][index]["text"] += item.delta.thinking
        elif item.delta.type == "text_delta":
            complete_response["events"][index]["text"] += item.delta.text
        elif item.delta.type == "input_json_delta":
            complete_response["events"][index]["input"] += item.delta.partial_json
    elif item.type == "message_delta":
        for event in complete_response.get("events", []):
            event["finish_reason"] = item.delta.stop_reason
        if item.usage:
            # Totals so far, which replace those in message_start. One that is left out has not changed.
            totals = {name: value for name, value in dict(item.usage).items() if value is not None}
            complete_response["usage"] = {**complete_response.get("usage", {}), **totals}
    elif item.type == "message_stop":
        complete_response["finished"] = True


def _set_token_usage(
    span,
    complete_response,
    prompt_tokens,
    completion_tokens,
    metric_attributes: dict = {},
    token_histogram: Histogram = None,
    choice_counter: Counter = None,
):
    totals = usage_totals(complete_response.get("usage", {}))
    cache_read_tokens = totals["cache_read_input_tokens"]
    cache_creation_tokens = totals["cache_creation_input_tokens"]

    input_tokens = prompt_tokens + cache_read_tokens + cache_creation_tokens
    total_tokens = input_tokens + completion_tokens

    set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    set_span_attribute(
        span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, completion_tokens
    )
    set_span_attribute(span, SpanAttributes.LLM_USAGE_TOTAL_TOKENS, total_tokens)
    set_span_attribute(span, CACHE_READ_INPUT_TOKENS, cache_read_tokens)
    set_span_attribute(span, CACHE_CREATION_INPUT_TOKENS, cache_creation_tokens)
    set_compaction_attributes(span, totals)

    set_span_attribute(
        span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, complete_response.get("model")
    )

    if token_histogram and type(input_tokens) is int and input_tokens >= 0:
        token_histogram.record(
            input_tokens,
            attributes={
                **metric_attributes,
                GenAIAttributes.GEN_AI_TOKEN_TYPE: "input",
            },
        )

    if token_histogram and type(completion_tokens) is int and completion_tokens >= 0:
        token_histogram.record(
            completion_tokens,
            attributes={
                **metric_attributes,
                GenAIAttributes.GEN_AI_TOKEN_TYPE: "output",
            },
        )

    if type(complete_response.get("events")) is list and choice_counter:
        for event in complete_response.get("events"):
            choice_counter.add(
                1,
                attributes={
                    **metric_attributes,
                    SpanAttributes.LLM_RESPONSE_FINISH_REASON: event.get(
                        "finish_reason"
                    ),
                },
            )


def _handle_streaming_response(span, event_logger, complete_response):
    if should_emit_events() and event_logger:
        emit_streaming_response_events(event_logger, complete_response)
    else:
        if not span.is_recording():
            return
        set_streaming_response_attributes(span, complete_response.get("events"))


class _RecordedStream(ObjectProxy):
    """Ends the span of a streamed call once, however the caller stops reading"""

    def _complete_instrumentation(self, error=None, exhausted=False):
        """Ends the span with what was read from the stream. Never raises."""
        if self._instrumentation_completed:
            return
        self._instrumentation_completed = True
        with with_content_override(self._content_override):
            self._end_span(error, exhausted)

    def _end_span(self, error, exhausted):
        try:
            self._record_response()
        except Exception as e:
            logger.debug("Failed to record a streamed response, error: %s", e)

        if error is not None:
            if self._exception_counter:
                self._exception_counter.add(1, attributes=error_metrics_attributes(error))
            end_with_error(self._span, error)
        elif self._span.is_recording():
            # The connection can close early, which the SDK does not raise. Text completions have no last event.
            cut_off = exhausted and "messages" in self._kwargs and not self._complete_response.get("finished")
            self._span.set_status(
                Status(StatusCode.ERROR, "The stream ended before message_stop") if cut_off else Status(StatusCode.OK)
            )
            self._span.end()

    def _record_response(self):
        metric_attributes = shared_metrics_attributes(self._complete_response)
        set_span_attribute(self._span, GenAIAttributes.GEN_AI_RESPONSE_ID, self._complete_response.get("id"))

        if self._duration_histogram:
            duration = time.time() - self._start_time
            self._duration_histogram.record(
                duration,
                attributes=metric_attributes,
            )

        # What the API reported is always recorded. Only counting tokens here is optional.
        if self._complete_response.get("usage") or Config.enrich_token_usage:
            try:
                if usage := self._complete_response.get("usage"):
                    prompt_tokens = usage_totals(usage)["input_tokens"]
                else:
                    prompt_tokens = count_prompt_tokens_from_request(self._instance, self._kwargs)

                if usage := self._complete_response.get("usage"):
                    completion_tokens = usage_totals(usage)["output_tokens"]
                else:
                    completion_content = ""
                    if self._complete_response.get("events"):
                        model_name = self._complete_response.get("model") or None
                        for event in self._complete_response.get("events"):
                            if event.get("text"):
                                completion_content += event.get("text")

                        if model_name and hasattr(self._instance, "count_tokens"):
                            completion_tokens = self._instance.count_tokens(completion_content)

                _set_token_usage(
                    self._span,
                    self._complete_response,
                    prompt_tokens,
                    completion_tokens,
                    metric_attributes,
                    self._token_histogram,
                    self._choice_counter,
                )
            except Exception as e:
                logger.warning("Failed to set token usage, error: %s", str(e))

        _handle_streaming_response(self._span, self._event_logger, self._complete_response)

    def _left(self, error):
        """The caller leaves the stream's `with` block, maybe before the last event"""
        # An error of the caller's own code says nothing about the model call.
        self._complete_instrumentation(error if isinstance(error, asyncio.CancelledError) else None)

    def __del__(self):
        try:
            self._complete_instrumentation()
        except Exception:
            pass  # not fully constructed


class AnthropicStream(_RecordedStream):
    """Wrapper for Anthropic streaming responses that handles instrumentation while preserving helper methods"""

    def __init__(
        self,
        span,
        response,
        instance,
        start_time,
        token_histogram: Histogram = None,
        choice_counter: Counter = None,
        duration_histogram: Histogram = None,
        exception_counter: Counter = None,
        event_logger: Optional[Logger] = None,
        kwargs: dict = {},
    ):
        super().__init__(response)

        self._span = span
        self._instance = instance
        self._start_time = start_time
        self._token_histogram = token_histogram
        self._choice_counter = choice_counter
        self._duration_histogram = duration_histogram
        self._exception_counter = exception_counter
        self._event_logger = event_logger
        self._kwargs = kwargs

        self._complete_response = {"events": [], "model": "", "usage": {}, "id": ""}
        self._content_override = content_override()
        # A read is running, which ends the span itself if it is the last one.
        self._reading = False
        self._instrumentation_completed = False

    def __getattr__(self, name):
        """Override helper methods to ensure they go through our instrumented iteration"""
        if name in ('get_final_message', 'get_final_text') and not hasattr(self.__wrapped__, name):
            # A raw stream has neither. Fail before anything is read from it.
            return super().__getattr__(name)
        elif name == 'get_final_message':
            return self._instrumented_get_final_message
        elif name == 'get_final_text':
            return self._instrumented_get_final_text
        elif name == 'text_stream':
            return self._instrumented_text_stream
        elif name == 'until_done':
            return self._instrumented_until_done
        else:
            return super().__getattr__(name)

    def _instrumented_get_final_message(self):
        """Instrumented version of get_final_message that goes through our proxy"""
        for _ in self:
            pass
        original_get_final_message = getattr(self.__wrapped__, 'get_final_message')
        return original_get_final_message()

    def _instrumented_get_final_text(self):
        """Instrumented version of get_final_text that goes through our proxy"""
        for _ in self:
            pass
        return self.__wrapped__.get_final_text()

    @property
    def _instrumented_text_stream(self):
        """Instrumented version of text_stream that goes through our proxy"""
        def text_generator():
            for event in self:
                if (hasattr(event, 'delta') and
                    hasattr(event.delta, 'type') and
                    event.delta.type == 'text_delta' and
                        hasattr(event.delta, 'text')):
                    yield event.delta.text
        return text_generator()

    def _instrumented_until_done(self):
        """Instrumented version of until_done that goes through our proxy"""
        for _ in self:
            pass

    def __enter__(self):
        self.__wrapped__.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._left(exc_val)
        return self.__wrapped__.__exit__(exc_type, exc_val, exc_tb)

    def close(self):
        self._complete_instrumentation()
        return self.__wrapped__.close()

    def __iter__(self):
        return self

    def __next__(self):
        self._reading = True
        try:
            item = self.__wrapped__.__next__()
        except StopIteration:
            # Stream is complete - handle instrumentation
            self._complete_instrumentation(exhausted=True)
            raise
        except BaseException as e:  # a cancelled read is a failed one too
            self._complete_instrumentation(error=e)
            raise
        finally:
            self._reading = False
        _process_response_item(item, self._complete_response)
        return item


class AnthropicAsyncStream(_RecordedStream):
    """Wrapper for Anthropic async streaming responses that handles instrumentation while preserving helper methods"""

    def __init__(
        self,
        span,
        response,
        instance,
        start_time,
        token_histogram: Histogram = None,
        choice_counter: Counter = None,
        duration_histogram: Histogram = None,
        exception_counter: Counter = None,
        event_logger: Optional[Logger] = None,
        kwargs: dict = {},
    ):
        super().__init__(response)

        self._span = span
        self._instance = instance
        self._start_time = start_time
        self._token_histogram = token_histogram
        self._choice_counter = choice_counter
        self._duration_histogram = duration_histogram
        self._exception_counter = exception_counter
        self._event_logger = event_logger
        self._kwargs = kwargs

        self._complete_response = {"events": [], "model": "", "usage": {}, "id": ""}
        self._content_override = content_override()
        # A read is running, which ends the span itself if it is the last one.
        self._reading = False
        self._instrumentation_completed = False

    def __getattr__(self, name):
        """Override helper methods to ensure they go through our instrumented iteration"""
        if name in ('get_final_message', 'get_final_text') and not hasattr(self.__wrapped__, name):
            # A raw stream has neither. Fail before anything is read from it.
            return super().__getattr__(name)
        elif name == 'get_final_message':
            return self._instrumented_get_final_message
        elif name == 'get_final_text':
            return self._instrumented_get_final_text
        elif name == 'text_stream':
            return self._instrumented_text_stream
        elif name == 'until_done':
            return self._instrumented_until_done
        else:
            return super().__getattr__(name)

    async def _instrumented_get_final_message(self):
        """Instrumented version of get_final_message that goes through our proxy"""
        # Consume the entire stream through our instrumentation
        async for _ in self:
            pass
        # Now call the original method to get the final message
        # We need to access the original method directly
        original_get_final_message = getattr(self.__wrapped__, 'get_final_message')
        return await original_get_final_message()

    async def _instrumented_get_final_text(self):
        """Instrumented version of get_final_text that goes through our proxy"""
        async for _ in self:
            pass
        return await self.__wrapped__.get_final_text()

    @property
    def _instrumented_text_stream(self):
        """Instrumented version of text_stream that goes through our proxy"""
        async def text_generator():
            async for event in self:
                if (hasattr(event, 'delta') and
                    hasattr(event.delta, 'type') and
                    event.delta.type == 'text_delta' and
                        hasattr(event.delta, 'text')):
                    yield event.delta.text
        return text_generator()

    async def _instrumented_until_done(self):
        """Instrumented version of until_done that goes through our proxy"""
        async for _ in self:
            pass

    async def __aenter__(self):
        await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._left(exc_val)
        return await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb)

    async def close(self):
        self._complete_instrumentation()
        return await self.__wrapped__.close()

    def __aiter__(self):
        return self

    async def __anext__(self):
        self._reading = True
        try:
            item = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            # Stream is complete - handle instrumentation
            self._complete_instrumentation(exhausted=True)
            raise
        except BaseException as e:  # a cancelled read is a failed one too
            self._complete_instrumentation(error=e)
            raise
        finally:
            self._reading = False
        _process_response_item(item, self._complete_response)
        return item


class UnreadCall:
    """A call whose response the caller has not read. Its span ends as the body is read, fails or is closed.

    It has no reference to the response, so a response that is dropped ends the span too.
    """

    def __init__(self, span, http_response, exception_counter, record=None):
        self._span = span
        self._exception_counter = exception_counter
        # Records the decoded JSON body, when the response is not a stream.
        self._record = record
        self._response_type, self._headers = type(http_response), http_response.headers
        self._chunks = []
        self.content_override = content_override()
        # The stream that the caller parsed, which then ends the span.
        self._stream = None
        self.error = None
        self._exhausted = False
        self._ended = False
        http_response.stream = _RecordedBody(http_response.stream, self)
        if "content-encoding" in http_response.headers and hasattr(http_response, "_get_content_decoder"):
            # Decompression fails outside the body, which is then only closed.
            http_response._decoder = _RecordedDecoder(http_response._get_content_decoder(), self)

    def parsed(self, stream):
        stream._content_override = self.content_override
        self._stream = weakref.ref(stream)

    def received(self, chunk):
        if self._record is not None and not self._ended and self._span.is_recording():
            self._chunks.append(chunk)

    def exhausted(self):
        self._exhausted = True

    def failed(self, error):
        self.error = error
        self.end()

    def end(self):
        if self._stream is not None:
            stream = self._stream()
            # The SDK closes the body during a read too, and what that read gives or raises comes after.
            if stream is not None and not stream._reading:
                stream._complete_instrumentation(self.error)
            return
        if self._ended:
            return
        self._ended = True
        chunks, self._chunks = self._chunks, []
        with with_content_override(self.content_override):
            self._end_span(chunks)

    def _end_span(self, chunks):
        if chunks and self.error is None:
            self._record_body(b"".join(chunks))
        if self.error is not None:
            if self._exception_counter:
                self._exception_counter.add(1, attributes=error_metrics_attributes(self.error))
            end_with_error(self._span, self.error)
        elif self._span.is_recording():
            self._span.set_status(Status(StatusCode.OK))
            self._span.end()

    def _record_body(self, content):
        try:
            # A response decompresses its content.
            body = self._response_type(200, headers=self._headers, content=content)
        except Exception as e:
            if self._exhausted:  # otherwise the caller closed it halfway
                self.error = e
            return
        try:
            self._record(body.json())
        except Exception as e:
            logger.debug("Failed to record a response body, error: %s", e)

    def __del__(self):
        try:
            self.end()
        except Exception:
            pass  # not fully constructed


class _RecordedBody(ObjectProxy):
    """The body of a response, which every way to read the response goes through"""

    def __init__(self, body, call):
        super().__init__(body)
        self._self_call = call

    def __iter__(self):
        try:
            for chunk in self.__wrapped__:
                self._self_call.received(chunk)
                yield chunk
            self._self_call.exhausted()
        except GeneratorExit:  # the caller stops reading
            raise
        except BaseException as e:
            self._self_call.failed(e)
            raise

    async def __aiter__(self):
        body = self.__wrapped__.__aiter__()
        try:
            async for chunk in body:
                self._self_call.received(chunk)
                yield chunk
            self._self_call.exhausted()
        except GeneratorExit:  # the caller stops reading
            raise
        except BaseException as e:  # a cancelled read is a failed one too
            self._self_call.failed(e)
            raise
        finally:
            if hasattr(body, "aclose"):
                await body.aclose()

    def close(self):
        self._self_call.end()
        return self.__wrapped__.close()

    async def aclose(self):
        self._self_call.end()
        return await self.__wrapped__.aclose()


class _RecordedDecoder(ObjectProxy):
    """Decompresses a response as the caller reads it"""

    def __init__(self, decoder, call):
        super().__init__(decoder)
        self._self_call = call

    def decode(self, data):
        return self._watched(self.__wrapped__.decode, data)

    def flush(self):
        return self._watched(self.__wrapped__.flush)

    def _watched(self, step, *args):
        try:
            decoded = step(*args)
        except Exception as e:
            self._self_call.failed(e)
            raise
        # httpx returns bytes, and httpx2 an iterator of them.
        return decoded if isinstance(decoded, bytes) else self._watched_parts(decoded)

    def _watched_parts(self, parts):
        try:
            yield from parts
        except Exception as e:
            self._self_call.failed(e)
            raise


class DeferredStreamResponse(ObjectProxy):
    """The response of `with_raw_response` or `with_streaming_response`, whose `parse()` returns the stream

    The span ends with that stream, or with the body when the caller reads the bytes itself.
    """

    def __init__(self, span, response, call, *stream_args):
        super().__init__(response)
        self._self_span = span
        self._self_call = call
        self._self_stream_args = stream_args
        self._self_stream = None

    def parse(self, *args, **kwargs):
        parsed = self.__wrapped__.parse(*args, **kwargs)
        if inspect.isawaitable(parsed):
            return self._parse_async(parsed)
        return self._recorded(parsed)

    async def _parse_async(self, parsed):
        return self._recorded(await parsed)

    def _recorded(self, parsed):
        if self._self_stream is not None and self._self_stream.__wrapped__ is parsed:
            return self._self_stream
        if isinstance(parsed, AsyncStream):
            self._self_stream = AnthropicAsyncStream(self._self_span, parsed, *self._self_stream_args)
        elif isinstance(parsed, Stream):
            self._self_stream = AnthropicStream(self._self_span, parsed, *self._self_stream_args)
        else:
            return parsed
        self._self_call.parsed(self._self_stream)
        return self._self_stream

    def __getattr__(self, name):
        value = super().__getattr__(name)
        if name != "close":  # not every response has one
            return value

        def close():
            if self._self_stream is not None:
                self._self_stream._complete_instrumentation(self._self_call.error)
            return value()

        return close


class UnrecordedStreamManager(ObjectProxy):
    """What `messages.stream()` returns when Moda is told not to record it: it sends the request when entered"""

    def __enter__(self):
        with unrecorded_call():
            return self.__wrapped__.__enter__()

    async def __aenter__(self):
        with unrecorded_call():
            return await self.__wrapped__.__aenter__()

    def __exit__(self, *exc_info):
        return self.__wrapped__.__exit__(*exc_info)

    async def __aexit__(self, *exc_info):
        return await self.__wrapped__.__aexit__(*exc_info)


class WrappedMessageStreamManager:
    """Wrapper for MessageStreamManager that handles instrumentation"""

    def __init__(
        self,
        stream_manager,
        span,
        instance,
        start_time,
        token_histogram,
        choice_counter,
        duration_histogram,
        exception_counter,
        event_logger,
        kwargs,
    ):
        self._stream_manager = stream_manager
        self._span = span
        self._instance = instance
        self._start_time = start_time
        self._token_histogram = token_histogram
        self._choice_counter = choice_counter
        self._duration_histogram = duration_histogram
        self._exception_counter = exception_counter
        self._event_logger = event_logger
        self._kwargs = kwargs
        self._content_override = content_override()
        self._stream = None

    def __enter__(self):
        # Call the original stream manager's __enter__ to get the actual stream
        with with_content_override(self._content_override), recorded_call(self._span):
            stream = self._stream_manager.__enter__()
        # Return the proxy that preserves helper methods
        self._stream = AnthropicStream(
            self._span,
            stream,
            self._instance,
            self._start_time,
            self._token_histogram,
            self._choice_counter,
            self._duration_histogram,
            self._exception_counter,
            self._event_logger,
            self._kwargs,
        )
        self._stream._content_override = self._content_override
        return self._stream

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._stream is not None:
            self._stream._left(exc_val)
        return self._stream_manager.__exit__(exc_type, exc_val, exc_tb)

    def __getattr__(self, name):
        if name == '_complete_instrumentation':
            return self._complete_instrumentation
        return getattr(self._stream_manager, name)

    def _complete_instrumentation(self):
        """Complete the instrumentation when stream is fully consumed"""
        pass


class WrappedAsyncMessageStreamManager:
    """Wrapper for AsyncMessageStreamManager that handles instrumentation"""

    def __init__(
        self,
        stream_manager,
        span,
        instance,
        start_time,
        token_histogram,
        choice_counter,
        duration_histogram,
        exception_counter,
        event_logger,
        kwargs,
    ):
        self._stream_manager = stream_manager
        self._span = span
        self._instance = instance
        self._start_time = start_time
        self._token_histogram = token_histogram
        self._choice_counter = choice_counter
        self._duration_histogram = duration_histogram
        self._exception_counter = exception_counter
        self._event_logger = event_logger
        self._kwargs = kwargs
        self._content_override = content_override()
        self._stream = None

    async def __aenter__(self):
        # Call the original stream manager's __aenter__ to get the actual stream
        with with_content_override(self._content_override), recorded_call(self._span):
            stream = await self._stream_manager.__aenter__()
        # Return the proxy that preserves helper methods
        self._stream = AnthropicAsyncStream(
            self._span,
            stream,
            self._instance,
            self._start_time,
            self._token_histogram,
            self._choice_counter,
            self._duration_histogram,
            self._exception_counter,
            self._event_logger,
            self._kwargs,
        )
        self._stream._content_override = self._content_override
        return self._stream

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._stream is not None:
            self._stream._left(exc_val)
        return await self._stream_manager.__aexit__(exc_type, exc_val, exc_tb)

    def __getattr__(self, name):
        if name == '_complete_instrumentation':
            return self._complete_instrumentation
        return getattr(self._stream_manager, name)

    def _complete_instrumentation(self):
        """Complete the instrumentation when stream is fully consumed"""
        pass
