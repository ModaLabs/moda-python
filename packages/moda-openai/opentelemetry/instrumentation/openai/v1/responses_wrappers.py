import json
import logging
from collections.abc import Hashable, Mapping
from contextvars import Context
import pydantic
import re
import threading
import time
from typing import Any, Optional, Union

from openai import AsyncStream, Stream
from openai._legacy_response import LegacyAPIResponse
from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import SpanKind, Span, StatusCode, Tracer
from typing_extensions import NotRequired
from wrapt import ObjectProxy

from opentelemetry.instrumentation.openai.shared.inline_files import (
    file_uploads_enabled,
    replace_inline_file,
    replace_inline_files,
)
from opentelemetry.instrumentation.openai.shared import (
    _extract_model_name_from_provider_format,
    _get_openai_base_url,
    _set_request_attributes,
    _set_span_attribute,
    keep_newest,
    model_as_dict,
)
from opentelemetry.instrumentation.openai.utils import (
    _with_tracer_wrapper,
    dont_throw,
    should_send_prompts,
)

logger = logging.getLogger(__name__)


def _get_openai_sentinel_types() -> tuple:
    """Dynamically discover OpenAI sentinel types available in this SDK version.

    OpenAI SDK uses sentinel objects (NOT_GIVEN, Omit) for unset optional parameters.
    These types may not exist in older SDK versions, so we discover them at runtime.
    """
    sentinel_types = []
    try:
        from openai import NotGiven
        sentinel_types.append(NotGiven)
    except ImportError:
        pass
    try:
        from openai import Omit
        sentinel_types.append(Omit)
    except ImportError:
        pass
    return tuple(sentinel_types)


# Tuple of OpenAI sentinel types for isinstance() checks (empty if none available)
_OPENAI_SENTINEL_TYPES: tuple = _get_openai_sentinel_types()

# Conditional imports for backward compatibility
try:
    from openai.types.responses import (
        FunctionToolParam,
        Response,
        ResponseInputItemParam,
        ResponseInputParam,
        ResponseOutputItem,
        ResponseUsage,
        ToolParam,
    )
    from openai.types.responses.response_output_message_param import (
        ResponseOutputMessageParam,
    )
    RESPONSES_AVAILABLE = True
except ImportError:
    # Fallback types for older OpenAI SDK versions
    from typing import Dict, List

    # Create basic fallback types
    FunctionToolParam = Dict[str, Any]
    Response = Any
    ResponseInputItemParam = Dict[str, Any]
    ResponseInputParam = Union[str, List[Dict[str, Any]]]
    ResponseOutputItem = Dict[str, Any]
    ResponseUsage = Dict[str, Any]
    ToolParam = Dict[str, Any]
    ResponseOutputMessageParam = Dict[str, Any]
    RESPONSES_AVAILABLE = False

SPAN_NAME = "openai.response"

# What a background response reports until it ends. Any other status is final.
PENDING_STATUSES = ("queued", "in_progress")

FINAL_EVENTS = ("response.completed", "response.failed", "response.incomplete", "response.cancelled")

# How many background responses to wait for at once. The app may never collect
# one, for example when a webhook tells another process that it is done.
MAX_PENDING_RESPONSES = 1000


def _sanitize_sentinel_values(kwargs: dict) -> dict:
    """Remove OpenAI sentinel values (NOT_GIVEN, Omit) from kwargs.

    OpenAI SDK uses sentinel objects for unset optional parameters.
    These don't have dict methods like .get(), causing errors when
    code chains calls like kwargs.get("reasoning", {}).get("summary").

    This removes sentinel values so the default (e.g., {}) is used instead
    when calling .get() on the sanitized dict.

    If no sentinel types are available (older SDK), returns kwargs unchanged.
    """
    if not _OPENAI_SENTINEL_TYPES:
        return kwargs
    return {k: v for k, v in kwargs.items()
            if not isinstance(v, _OPENAI_SENTINEL_TYPES)}


def prepare_input_param(input_param: ResponseInputItemParam) -> ResponseInputItemParam:
    """
    Looks like OpenAI API infers the type "message" if the shape is correct,
    but type is not specified.
    It is marked as required on the message types. We add this to our
    traced data to make it work, on a copy: the item belongs to the app.
    """
    try:
        return {"type": "message", **model_as_dict(input_param)}
    except Exception:
        return input_param


def process_input(inp: ResponseInputParam) -> ResponseInputParam:
    if not isinstance(inp, list):
        return inp
    return [prepare_input_param(item) for item in inp]


def is_validator_iterator(content):
    """
    Some OpenAI objects contain fields typed as Iterable, which pydantic
    internally converts to a ValidatorIterator, and they cannot be trivially
    serialized without consuming the iterator to, for example, a list.

    See: https://github.com/pydantic/pydantic/issues/9541#issuecomment-2189045051
    """
    return re.search(r"pydantic.*ValidatorIterator'>$", str(type(content)))


# OpenAI API accepts output messages without an ID in its inputs, but
# the ID is marked as required in the output type.
if RESPONSES_AVAILABLE:
    class ResponseOutputMessageParamWithoutId(ResponseOutputMessageParam):
        id: NotRequired[str]
else:
    # Fallback for older SDK versions
    ResponseOutputMessageParamWithoutId = dict


def _capture_conversation_ids() -> dict[str, Optional[str]]:
    try:
        from traceloop.sdk.conversation import get_conversation_id, get_user_id
    except ImportError:  # Moda SDK not installed
        return {}
    ids = {"conversation_id": get_conversation_id(), "user_id": get_user_id()}
    try:
        # Experiment decisions made so far (moda.decide), as the span attribute
        # value. Captured with the IDs because the span is created later, and
        # possibly in another context.
        from traceloop.sdk.exposures import exposures_attribute

        ids["exposures"] = exposures_attribute()
    except ImportError:  # a Moda SDK without experiments
        pass
    try:
        # The prompt version chosen by moda.prompt, captured for the same
        # reason. The span is not an LLM span when it starts, so the SDK's
        # span processor does not attribute it either.
        from traceloop.sdk.exposures import prompt_version_attributes

        prompt = prompt_version_attributes()
        if prompt:
            ids["prompt_key"], ids["prompt_version_id"] = prompt
    except ImportError:
        pass
    return ids


class TracedData(pydantic.BaseModel):
    start_time: float  # time.time_ns()
    response_id: str
    # actually Union[str, list[Union[ResponseInputItemParam, ResponseOutputMessageParamWithoutId]]],
    # but this only works properly in Python 3.10+ / newer pydantic
    input: Any
    # system message
    instructions: Optional[str] = pydantic.Field(default=None)
    # TODO: remove Any with newer Python / pydantic
    tools: Optional[list[Union[Any, ToolParam]]] = pydantic.Field(default=None)
    output_blocks: Optional[dict[str, ResponseOutputItem]] = pydantic.Field(
        default=None
    )
    usage: Optional[ResponseUsage] = pydantic.Field(default=None)
    output_text: Optional[str] = pydantic.Field(default=None)
    request_model: Optional[str] = pydantic.Field(default=None)
    response_model: Optional[str] = pydantic.Field(default=None)

    # Reasoning attributes
    request_reasoning_summary: Optional[str] = pydantic.Field(default=None)
    request_reasoning_effort: Optional[str] = pydantic.Field(default=None)
    response_reasoning_effort: Optional[str] = pydantic.Field(default=None)

    # OpenAI service tier
    request_service_tier: Optional[str] = pydantic.Field(default=None)
    response_service_tier: Optional[str] = pydantic.Field(default=None)

    conversation_ids: dict[str, Any] = pydantic.Field(default_factory=_capture_conversation_ids)

    # How the response ended, once it has
    status: Optional[str] = pydantic.Field(default=None)
    error: Optional[dict[str, Any]] = pydantic.Field(default=None)
    streamed: bool = pydantic.Field(default=False)

    # Whether the request allows its content to be recorded. The response can
    # arrive where another answer applies.
    trace_content: bool = pydantic.Field(default_factory=lambda: bool(should_send_prompts()))

    # The API and account that made the response, from `_scope`
    scope: tuple = pydantic.Field(default=())

    # The text a background response has streamed so far, by sequence number. It
    # can come in parts, or twice, over several streams.
    deltas: dict[int, str] = pydantic.Field(default_factory=dict)

    # Started with the request, so it belongs to the request's trace whoever
    # collects the response.
    span: Any = pydantic.Field(default=None)

    class Config:
        arbitrary_types_allowed = True

    @property
    def key(self) -> tuple[tuple, str]:
        return self.scope, self.response_id


# Background responses that have not ended yet, by scope and response ID.
responses: dict[tuple[tuple, str], TracedData] = {}
# Held to add, change or take out an entry. Whoever takes one out owns it, and
# nobody else may change it. Reentrant, because a stream that is garbage
# collected can need it in a thread that already holds it.
_responses_lock = threading.RLock()


def _scope(instance, kwargs: dict) -> tuple:
    """Where a response ID is valid. Behind one gateway, two accounts can have
    the same ID. Only a hash is kept, never the credentials."""
    client = getattr(instance, "_client", None)
    # A key that a function supplies can change between two polls. The function stays.
    names = ["_azure_ad_token_provider", "_azure_ad_token", "workload_identity", "organization", "project"]
    names.append("_api_key_provider" if getattr(client, "_api_key_provider", None) else "api_key")
    account = [str(getattr(client, "base_url", "")), *(getattr(client, name, None) for name in names)]
    headers = {**(getattr(client, "_custom_headers", None) or {}), **(kwargs.get("extra_headers") or {})}
    account += sorted(
        (name.lower(), str(value)) for name, value in headers.items()
        if name.lower() in ("authorization", "api-key", "x-api-key", "openai-organization", "openai-project")
    )
    return _get_openai_base_url(instance), hash(tuple(v if isinstance(v, Hashable) else id(v) for v in account))


def _update_pending(traced: TracedData, **fields: Any) -> None:
    """Change a pending response, unless it has been taken out to be recorded."""
    with _responses_lock:
        if responses.get(traced.key) is traced:
            for name, value in fields.items():
                setattr(traced, name, value)


def _add_delta(traced: TracedData, sequence_number: Optional[int], text: str) -> None:
    """Add streamed text to a pending response, once."""
    with _responses_lock:
        if responses.get(traced.key) is traced:
            if sequence_number is None:
                sequence_number = max(traced.deltas, default=-1) + 1
            traced.deltas[sequence_number] = text


def _claim(traced: TracedData) -> bool:
    """Take out a pending response to record it. Only one caller gets it."""
    with _responses_lock:
        if responses.get(traced.key) is not traced:
            return False
        del responses[traced.key]
        return True


def get_tools_from_kwargs(kwargs: dict) -> list[ToolParam]:
    # The tools key can exist with the value None
    # (e.g., when wrappers like openai-guardrails pass tools=None)
    tools_input = kwargs.get("tools") or []
    tools = []

    for tool in tools_input:
        tool = model_as_dict(tool)
        if tool.get("type") == "function":
            if RESPONSES_AVAILABLE:
                tools.append(FunctionToolParam(**tool))
            else:
                tools.append(tool)

    return tools


def process_content_block(
    block: dict[str, Any],
) -> dict[str, Any]:
    # TODO: keep the original type once backend supports it
    if block.get("type") in ["text", "input_text", "output_text"]:
        return {"type": "text", "text": block.get("text")}
    elif block.get("type") in ["image", "input_image", "output_image"]:
        return {
            "type": "image",
            "image_url": block.get("image_url"),
            "detail": block.get("detail"),
            "file_id": block.get("file_id"),
        }
    elif block.get("type") in ["file", "input_file", "output_file"]:
        file = {
            "type": "file",
            "file_id": block.get("file_id"),
            "filename": block.get("filename"),
            "file_data": block.get("file_data"),
        }
        if block.get("file_url"):
            file["file_url"] = block["file_url"]
        return file
    return block


@dont_throw
def prepare_kwargs_for_shared_attributes(kwargs):
    """
    Prepare kwargs for the shared _set_request_attributes function.
    Maps responses API specific parameters to the common format.
    """
    prepared_kwargs = kwargs.copy()

    # Map max_output_tokens to max_tokens for the shared function
    if "max_output_tokens" in kwargs:
        prepared_kwargs["max_tokens"] = kwargs["max_output_tokens"]

    return prepared_kwargs


def _drop_span_attribute(span: Span, name: str) -> None:
    """Take an attribute off a span that has not ended. OpenTelemetry has no
    call for it, so fall back to an empty list, which ingest reads as nothing."""
    try:
        attributes = getattr(span, "attributes", None)
        if not attributes or name not in attributes:
            return
        try:
            del span._attributes[name]  # type: ignore[attr-defined]
        except Exception:
            span.set_attribute(name, "[]")
    except Exception:
        pass


def _set_conversation_attributes(traced_response: TracedData, span: Span) -> None:
    """moda.conversation_id and moda.user_id, as the chat wrapper sets them, so a
    Responses turn joins its conversation instead of one derived by ingest."""
    try:
        from traceloop.sdk.conversation import compute_conversation_id
    except ImportError:  # Moda SDK not installed
        return
    messages = [{"role": "system", "content": traced_response.instructions}] if traced_response.instructions else []
    if isinstance(traced_response.input, str):
        messages.append({"role": "user", "content": traced_response.input})
    elif isinstance(traced_response.input, list):
        for item in traced_response.input:
            item = model_as_dict(item)
            if isinstance(item, dict) and item.get("type", "message") == "message":
                messages.append({"role": item.get("role"), "content": item.get("content")})
    conversation_id = traced_response.conversation_ids.get("conversation_id")
    if not conversation_id and messages:
        # Compute without adopting an override from the stream consumer's context.
        conversation_id = Context().run(compute_conversation_id, messages)
    if conversation_id:
        _set_span_attribute(span, "moda.conversation_id", conversation_id)
    user_id = traced_response.conversation_ids.get("user_id")
    if user_id:
        _set_span_attribute(span, "moda.user_id", user_id)
    if "exposures" in traced_response.conversation_ids:
        # What was captured with the request is the whole answer, also when it
        # is nothing: this span may be created while another conversation is
        # current, whose decisions the span processor has just written on it.
        exposures = traced_response.conversation_ids.get("exposures")
        if exposures:
            _set_span_attribute(span, "moda.exposures", exposures)
        else:
            _drop_span_attribute(span, "moda.exposures")
    prompt_key = traced_response.conversation_ids.get("prompt_key")
    prompt_version_id = traced_response.conversation_ids.get("prompt_version_id")
    if prompt_key and prompt_version_id:
        _set_span_attribute(span, "moda.prompt_key", prompt_key)
        _set_span_attribute(span, "moda.prompt_version_id", prompt_version_id)


def _field(obj: Any, name: str) -> Any:
    """A field of a dict or a model. OpenAI-compatible servers leave some out."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _set_tool_output(span: Span, prefix: str, call_id: Optional[str], output: Any) -> None:
    """What a tool returned. Ingest pairs plain text with its call through
    `tool_call_id`; anything else has to name the call itself, as a block."""
    _set_span_attribute(span, f"{prefix}.role", "tool")
    if isinstance(output, str) and output:
        _set_span_attribute(span, f"{prefix}.tool_call_id", call_id)
        _set_span_attribute(span, f"{prefix}.content", output)
        return
    if isinstance(output, list):
        parts = map(model_as_dict, output)
        output = replace_inline_files([process_content_block(p) if isinstance(p, dict) else p for p in parts])
    result = {"type": "tool_result", "tool_use_id": call_id, "content": output}
    _set_span_attribute(span, f"{prefix}.content", json.dumps([result], default=str))


# Moda cannot tell repeated messages apart yet, and a conversation with a repeat
# loses its processed view. So two parts of a request are left out. Both can be
# recorded once repeated messages get their own IDs.
# 1. Tool calls and results that the app sends back in `input`.
UNRECORDED_INPUT_TYPES = ("function_call", "function_call_output")


# 2. The input of a response that did not complete, because the app's next call
#    sends it again. Streams and requests that raised have always recorded it.
def _records_input(traced: TracedData) -> bool:
    return traced.streamed or traced.status in (None, "completed")


def set_data_attributes(traced_response: TracedData, span: Span):
    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_ID, traced_response.response_id)
    _set_conversation_attributes(traced_response, span)

    response_model = _extract_model_name_from_provider_format(traced_response.response_model)
    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response_model)

    _set_span_attribute(span, OpenAIAttributes.OPENAI_RESPONSE_SERVICE_TIER, traced_response.response_service_tier)
    if usage := traced_response.usage:
        _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, _field(usage, "input_tokens"))
        _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, _field(usage, "output_tokens"))
        _set_span_attribute(span, SpanAttributes.LLM_USAGE_TOTAL_TOKENS, _field(usage, "total_tokens"))
        _set_span_attribute(
            span,
            SpanAttributes.LLM_USAGE_CACHE_READ_INPUT_TOKENS,
            _field(_field(usage, "input_tokens_details"), "cached_tokens"),
        )
        _set_span_attribute(
            span,
            SpanAttributes.LLM_USAGE_REASONING_TOKENS,
            _field(_field(usage, "output_tokens_details"), "reasoning_tokens") or 0,
        )

    _set_span_attribute(
        span,
        f"{SpanAttributes.LLM_REQUEST_REASONING_SUMMARY}",
        traced_response.request_reasoning_summary or (),
    )
    _set_span_attribute(
        span,
        f"{SpanAttributes.LLM_REQUEST_REASONING_EFFORT}",
        traced_response.request_reasoning_effort or (),
    )
    _set_span_attribute(
        span,
        f"{SpanAttributes.LLM_RESPONSE_REASONING_EFFORT}",
        traced_response.response_reasoning_effort or (),
    )

    if traced_response.trace_content:
        prompt_index = 0
        if traced_response.tools:
            for i, tool_param in enumerate(traced_response.tools):
                tool_dict = model_as_dict(tool_param)
                description = tool_dict.get("description")
                parameters = tool_dict.get("parameters")
                name = tool_dict.get("name")
                if parameters is None:
                    continue
                _set_span_attribute(
                    span,
                    f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.{i}.description",
                    description,
                )
                _set_span_attribute(
                    span,
                    f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.{i}.parameters",
                    json.dumps(parameters),
                )
                _set_span_attribute(
                    span,
                    f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.{i}.name",
                    name,
                )
        instructions, model_input = traced_response.instructions, traced_response.input
        if not _records_input(traced_response):
            instructions = model_input = None
        if instructions:
            _set_span_attribute(
                span,
                f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.content",
                instructions,
            )
            _set_span_attribute(span, f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.role", "system")
            prompt_index += 1

        if isinstance(model_input, str):
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.content", model_input
            )
            _set_span_attribute(span, f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.role", "user")
            prompt_index += 1
        else:
            for block in model_input or []:
                block_dict = model_as_dict(block)
                if block_dict.get("type") in UNRECORDED_INPUT_TYPES:
                    continue
                if block_dict.get("type", "message") == "message":
                    content = block_dict.get("content")
                    if is_validator_iterator(content):
                        # we're after the actual call here, so we can consume the iterator
                        content = [process_content_block(block) for block in content]
                    elif isinstance(content, list):
                        # input_text and friends as the text blocks ingest reads
                        content = [
                            process_content_block(block) if isinstance(block, dict) else block for block in content
                        ]
                    content = replace_inline_files(content)
                    try:
                        stringified_content = (
                            content if isinstance(content, str) else json.dumps(content)
                        )
                    except Exception:
                        stringified_content = (
                            str(content) if content is not None else ""
                        )
                    _set_span_attribute(
                        span,
                        f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.content",
                        stringified_content,
                    )
                    _set_span_attribute(
                        span,
                        f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.role",
                        block_dict.get("role"),
                    )
                    prompt_index += 1
                elif block_dict.get("type") == "computer_call_output":
                    _set_span_attribute(
                        span, f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.role", "computer-call"
                    )
                    output_image_url = block_dict.get("output", {}).get("image_url")
                    if output_image_url:
                        # The screenshot after a computer action, usually a data URL.
                        _set_span_attribute(
                            span,
                            f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.content",
                            json.dumps(
                                [
                                    replace_inline_file({
                                        "type": "image_url",
                                        "image_url": {"url": output_image_url},
                                    })
                                ]
                            ),
                        )
                    prompt_index += 1
                elif block_dict.get("type") == "computer_call":
                    _set_span_attribute(
                        span, f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.role", "assistant"
                    )
                    call_content = {}
                    if block_dict.get("id"):
                        call_content["id"] = block_dict.get("id")
                    if block_dict.get("call_id"):
                        call_content["call_id"] = block_dict.get("call_id")
                    if block_dict.get("action"):
                        call_content["action"] = block_dict.get("action")
                    _set_span_attribute(
                        span,
                        f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}.content",
                        json.dumps(call_content),
                    )
                    prompt_index += 1
                elif block_dict.get("type") == "function_call":
                    prefix = f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}"
                    _set_span_attribute(span, f"{prefix}.role", "assistant")
                    # The result refers to `call_id`; `id` names only this item.
                    _set_span_attribute(span, f"{prefix}.tool_calls.0.id", block_dict.get("call_id"))
                    _set_span_attribute(span, f"{prefix}.tool_calls.0.name", block_dict.get("name"))
                    _set_span_attribute(span, f"{prefix}.tool_calls.0.arguments", block_dict.get("arguments"))
                    prompt_index += 1
                elif block_dict.get("type") == "function_call_output":
                    prefix = f"{GenAIAttributes.GEN_AI_PROMPT}.{prompt_index}"
                    _set_tool_output(span, prefix, block_dict.get("call_id"), block_dict.get("output"))
                    prompt_index += 1
                # TODO: handle other block types

        _set_span_attribute(span, f"{GenAIAttributes.GEN_AI_COMPLETION}.0.role", "assistant")
        output_blocks = list((traced_response.output_blocks or {}).values())
        # Images the model generated come after its text, as files.
        generated = [
            replace_inline_file(block_dict)
            for block_dict in map(model_as_dict, output_blocks)
            if file_uploads_enabled() and block_dict.get("type") == "image_generation_call" and block_dict.get("result")
        ]
        if generated:
            text = [{"type": "text", "text": traced_response.output_text}] if traced_response.output_text else []
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content", json.dumps(text + generated)
            )
        elif traced_response.output_text:
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content", traced_response.output_text
            )
        tool_call_index = 0
        for block in output_blocks:
            block_dict = model_as_dict(block)
            if block_dict.get("type") == "message":
                # either a refusal or handled in output_text above
                continue
            if block_dict.get("type") == "function_call":
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.id",
                    # The ID that the tool's result will refer to
                    block_dict.get("call_id") or block_dict.get("id"),
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.name",
                    block_dict.get("name"),
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.arguments",
                    block_dict.get("arguments"),
                )
                tool_call_index += 1
            elif block_dict.get("type") == "file_search_call":
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.id",
                    block_dict.get("id"),
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.name",
                    "file_search_call",
                )
                tool_call_index += 1
            elif block_dict.get("type") == "web_search_call":
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.id",
                    block_dict.get("id"),
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.name",
                    "web_search_call",
                )
                tool_call_index += 1
            elif block_dict.get("type") == "computer_call":
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.id",
                    block_dict.get("call_id"),
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.name",
                    "computer_call",
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{tool_call_index}.arguments",
                    json.dumps(block_dict.get("action")),
                )
                tool_call_index += 1
            elif block_dict.get("type") == "reasoning":
                reasoning_summary = block_dict.get("summary")
                if reasoning_summary is not None and reasoning_summary != []:
                    if isinstance(reasoning_summary, (dict, list)):
                        reasoning_value = json.dumps(reasoning_summary)
                    else:
                        reasoning_value = reasoning_summary
                    _set_span_attribute(
                        span, f"{GenAIAttributes.GEN_AI_COMPLETION}.0.reasoning", reasoning_value
                    )
            # TODO: handle other block types, in particular other calls


def _traced_request(kwargs: dict, call: dict, span: Optional[Span]) -> TracedData:
    """The request. `call` is what `_begin_call` returned."""
    known = dict(call, span=span, response_id="", output_blocks={}, input=process_input(kwargs.get("input")))
    # Not before the span starts: Moda's span processor decides it then, for this
    # request, and an earlier request's decision can still be in the context.
    known["trace_content"] = bool(should_send_prompts())
    try:
        reasoning = kwargs.get("reasoning") or {}
        return TracedData(
            **known,
            instructions=kwargs.get("instructions"),
            tools=get_tools_from_kwargs(kwargs),
            request_model=kwargs.get("model"),
            request_reasoning_summary=_field(reasoning, "summary"),
            request_reasoning_effort=_field(reasoning, "effort"),
            request_service_tier=kwargs.get("service_tier"),
        )
    except Exception:
        # The app can send anything, and the API's answer to it still counts.
        logger.debug("Could not read all of a request", exc_info=True)
        return TracedData(**known)


def _in_background(kwargs: dict) -> bool:
    """Whether the request sent asks for it. `extra_body` overrides the arguments."""
    extra = kwargs.get("extra_body")
    if isinstance(extra, Mapping) and "background" in extra:
        return bool(extra["background"])
    return bool(kwargs.get("background"))


def _start(tracer: Tracer, instance, kwargs: dict, call: dict) -> TracedData:
    """The request, on a span that starts when the call did."""
    span = tracer.start_span(SPAN_NAME, kind=SpanKind.CLIENT, start_time=call["start_time"])
    keep_newest(span)
    try:
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(kwargs), instance)
    except Exception:
        logger.debug("Could not record all of a request", exc_info=True)
    traced = _traced_request(kwargs, call, span)
    try:
        traced.scope = _scope(instance, kwargs)
    except Exception:
        logger.debug("Could not tell which account a request is for", exc_info=True)
    return traced


def _read(response: Any, streams: Any = False) -> Optional[Response]:
    """The model's response, or None where the app reads it by itself: from
    `with_streaming_response`, or from a raw response that streams."""
    if isinstance(response, LegacyAPIResponse):
        if streams:
            return None
        response = response.parse()
    # Some servers answer with something else, such as an HTML page.
    return response if isinstance(_field(response, "id"), str) else None


def _add_response(traced: TracedData, response: Response, streamed_text: str) -> None:
    traced.response_id = _field(response, "id")
    traced.response_model = _field(response, "model")
    traced.response_service_tier = _field(response, "service_tier")
    traced.response_reasoning_effort = (
        _field(_field(response, "reasoning"), "effort") or traced.request_reasoning_effort
    )
    traced.usage = _field(response, "usage")
    # An item's ID can be missing, or repeated.
    traced.output_blocks = {str(i): block for i, block in enumerate(_field(response, "output") or [])}
    if _field(response, "status") not in PENDING_STATUSES:
        traced.status = _field(response, "status")
    if error := _field(response, "error"):
        traced.error = {"code": _field(error, "code"), "message": _field(error, "message")}
    elif _field(response, "status") not in (*PENDING_STATUSES, "failed"):
        traced.error = None  # what broke a stream did not stop the response
    # A response that failed can come without the text that a stream already gave.
    traced.output_text = streamed_text
    traced.output_text = _field(response, "output_text") or streamed_text


def _record(
    traced: TracedData,
    response: Optional[Response] = None,
    exception: Optional[BaseException] = None,
    streamed_text: str = "",
) -> None:
    """Put what is known on the span and end it. A part that fails must not
    take the others with it, nor reach the app."""
    span = traced.span
    try:
        streamed_text = streamed_text or "".join(text for _, text in sorted(traced.deltas.items()))
        if response is not None:
            _add_response(traced, response, streamed_text)
        else:
            traced.output_text = streamed_text
    except Exception:
        logger.debug("Could not read a response", exc_info=True)
    try:
        set_data_attributes(traced, span)
    except Exception:
        logger.debug("Could not record all of a response", exc_info=True)
    try:
        _set_outcome(traced, span, exception)
    finally:
        span.end()


def _set_outcome(traced: TracedData, span: Span, exception: Optional[BaseException]) -> None:
    if traced.status and traced.status != "completed":
        _set_span_attribute(span, SpanAttributes.LLM_RESPONSE_FINISH_REASON, traced.status)
    if exception is not None:
        name = exception.__class__.__name__
        span.set_attribute(ERROR_TYPE, name)
        # The message can repeat the prompt.
        if traced.trace_content:
            span.record_exception(exception)
        span.set_status(StatusCode.ERROR, str(exception) if traced.trace_content else name)
    elif traced.error or traced.status == "failed":
        error = traced.error or {}
        code = error.get("code") or "response_failed"
        message = (error.get("message") if traced.trace_content else None) or code
        span.set_attribute(ERROR_TYPE, code)
        span.set_attribute("llm.response.error", json.dumps({"code": code, "message": message}))
        span.set_status(StatusCode.ERROR, message)
    else:
        span.set_status(StatusCode.OK)


def _wait_for(traced: TracedData, response: Response) -> None:
    """Keep a background response's request until the app sees how it ended."""
    traced.response_id = response.id
    traced.status = response.status
    with _responses_lock:
        responses[traced.key] = traced
        oldest = [responses.pop(key) for key in list(responses)[:-MAX_PENDING_RESPONSES]]
    # Over the limit, record the oldest as they are, without their final output.
    for entry in oldest:
        _record(entry)


@dont_throw
def _begin_call() -> dict:
    return {
        "start_time": time.time_ns(),
        "conversation_ids": _capture_conversation_ids(),
    }


@dont_throw
def _on_create_error(tracer: Tracer, instance, kwargs: dict, call: dict, exception: Exception) -> None:
    _record(_start(tracer, instance, _sanitize_sentinel_values(kwargs), call), exception=exception)


@dont_throw
def _on_create(tracer: Tracer, instance, kwargs: dict, call: dict, response: Any) -> Optional["ResponseStream"]:
    """Record a new response, or return the stream that will."""
    # Without OpenAI's sentinel values (NOT_GIVEN, Omit), which stand for unset parameters
    kwargs = _sanitize_sentinel_values(kwargs)
    traced = _start(tracer, instance, kwargs, call)
    if isinstance(response, (Stream, AsyncStream)):
        return ResponseStream(span=traced.span, response=response, request_kwargs=kwargs, traced_data=traced)
    try:
        parsed = _read(response, kwargs.get("stream"))
    except Exception:
        parsed = None
    if parsed is not None and _field(parsed, "status") in PENDING_STATUSES:
        _wait_for(traced, parsed)
    else:
        _record(traced, parsed)


@dont_throw
def _on_collect(instance, args: tuple, kwargs: dict, response: Any) -> Optional["ResponseStream"]:
    """Record a background response that has ended, or return the stream that
    will. `retrieve()` and `cancel()` start no model call themselves, so they
    record nothing for a response that is already recorded or that this process
    did not create."""
    response_id = kwargs["response_id"] if "response_id" in kwargs else args[0]
    kwargs = _sanitize_sentinel_values(kwargs)
    traced = responses.get((_scope(instance, kwargs), response_id))
    if traced is None:
        return
    if isinstance(response, (Stream, AsyncStream)):
        return ResponseStream(span=traced.span, response=response, traced_data=traced, pending=True)
    parsed = _read(response, kwargs.get("stream"))
    if parsed is None:
        return
    status = _field(parsed, "status")
    if status in PENDING_STATUSES:
        _update_pending(traced, status=status)  # not the error of a stream that broke
    elif _claim(traced):  # else another thread got here first
        _record(traced, parsed)


@_with_tracer_wrapper
def responses_create_wrapper(tracer: Tracer, wrapped, instance, args, kwargs):
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)
    call = _begin_call()
    try:
        response = wrapped(*args, **kwargs)
    except Exception as e:
        _on_create_error(tracer, instance, kwargs, call, e)
        raise
    stream = _on_create(tracer, instance, kwargs, call, response)
    return response if stream is None else stream


@_with_tracer_wrapper
async def async_responses_create_wrapper(tracer: Tracer, wrapped, instance, args, kwargs):
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return await wrapped(*args, **kwargs)
    call = _begin_call()
    try:
        response = await wrapped(*args, **kwargs)
    except Exception as e:
        _on_create_error(tracer, instance, kwargs, call, e)
        raise
    stream = _on_create(tracer, instance, kwargs, call, response)
    return response if stream is None else stream


@_with_tracer_wrapper
def responses_collect_wrapper(tracer: Tracer, wrapped, instance, args, kwargs):
    """For `retrieve()` and `cancel()`"""
    response = wrapped(*args, **kwargs)
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return response
    stream = _on_collect(instance, args, kwargs, response)
    return response if stream is None else stream


@_with_tracer_wrapper
async def async_responses_collect_wrapper(tracer: Tracer, wrapped, instance, args, kwargs):
    """For `retrieve()` and `cancel()`"""
    response = await wrapped(*args, **kwargs)
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return response
    stream = _on_collect(instance, args, kwargs, response)
    return response if stream is None else stream


class ResponseStream(ObjectProxy):
    """Proxy class for streaming responses to capture telemetry data"""

    # Declared here because ObjectProxy keeps an attribute on itself only if the
    # class has it. It would set any other on the app's own stream.
    _traced_data = None
    _pending = False
    _request_kwargs = None
    _last_response = None
    _output_text = ""
    _stream_error = None
    _ended = False
    _cleanup_lock = None
    _cleanup_completed = True

    def __init__(
        self,
        span,
        response,
        start_time=None,
        request_kwargs=None,
        traced_data=None,
        conversation_ids=None,
        pending=False,
    ):
        """`pending` is for a stream that follows a background response already
        in `responses`, whose `traced_data` has its request."""
        super().__init__(response)
        # Filter sentinel values (defensive, in case called directly without prior filtering)
        self._request_kwargs = _sanitize_sentinel_values(request_kwargs or {})
        if traced_data is None:
            call = {"start_time": start_time}
            if conversation_ids is not None:
                call["conversation_ids"] = conversation_ids
            traced_data = _traced_request(self._request_kwargs, call, span)
        traced_data.streamed = True
        self._traced_data = traced_data
        self._pending = pending
        self._cleanup_lock = threading.Lock()
        self._cleanup_completed = False

    def __del__(self):
        """Cleanup when object is garbage collected"""
        if not self._cleanup_completed:
            self._finish()

    def __enter__(self):
        """Context manager entry"""
        if hasattr(self.__wrapped__, "__enter__"):
            self.__wrapped__.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        suppress = False
        try:
            if exc_type is not None:
                self._finish(exc_val)
            else:
                self._finish()
        finally:
            if hasattr(self.__wrapped__, "__exit__"):
                suppress = bool(self.__wrapped__.__exit__(exc_type, exc_val, exc_tb))
        return suppress

    async def __aenter__(self):
        """Async context manager entry"""
        if hasattr(self.__wrapped__, "__aenter__"):
            await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        suppress = False
        try:
            if exc_type is not None:
                self._finish(exc_val)
            else:
                self._finish()
        finally:
            if hasattr(self.__wrapped__, "__aexit__"):
                suppress = bool(await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb))
        return suppress

    def close(self):
        try:
            self._finish()
        finally:
            if hasattr(self.__wrapped__, "close"):
                return self.__wrapped__.close()

    async def aclose(self):
        try:
            self._finish()
        finally:
            if hasattr(self.__wrapped__, "aclose"):
                return await self.__wrapped__.aclose()

    def __iter__(self):
        """Synchronous iterator"""
        return self

    def __next__(self):
        """Synchronous iteration"""
        try:
            chunk = self.__wrapped__.__next__()
        except StopIteration:
            self._finish(exhausted=True)
            raise
        except Exception as e:
            self._finish(e)
            raise
        else:
            self._process_chunk(chunk)
            return chunk

    def __aiter__(self):
        """Async iterator"""
        return self

    async def __anext__(self):
        """Async iteration"""
        try:
            chunk = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._finish(exhausted=True)
            raise
        except Exception as e:
            self._finish(e)
            raise
        else:
            self._process_chunk(chunk)
            return chunk

    @dont_throw
    def _process_chunk(self, chunk):
        """Process a streaming chunk"""
        kind = getattr(chunk, "type", None)
        if kind == "response.output_text.delta":
            self._output_text += chunk.delta or ""
            if self._pending:
                _add_delta(self._traced_data, _field(chunk, "sequence_number"), chunk.delta or "")
        elif kind == "error":
            self._stream_error = {"code": _field(chunk, "code"), "message": _field(chunk, "message")}

        response = getattr(chunk, "response", None)
        if not response:
            return
        self._last_response = response
        if kind in FINAL_EVENTS:
            # Now, because the app may stop here and keep the stream.
            self._ended = True
            self._finish()
        elif not self._pending and (_in_background(self._request_kwargs) or _field(response, "background")):
            # The app can already collect it elsewhere. Whichever sees it end first records it.
            self._pending = True
            if self._output_text:
                self._traced_data.deltas[-1] = self._output_text
            _wait_for(self._traced_data, response)

    @dont_throw
    def _finish(self, exception=None, exhausted=False):
        """Record the response once: when it ends, or the stream breaks or is let go of"""
        with self._cleanup_lock:
            if self._cleanup_completed:
                return
            self._cleanup_completed = True

        traced = self._traced_data
        if self._pending and not self._ended:
            # It goes on without this stream. Keep what there is, in case the app never collects it.
            error = self._stream_error
            if exception is not None:
                error = {"code": exception.__class__.__name__, "message": str(exception)}
            if error:
                _update_pending(traced, error=error)
            return
        if self._pending and not _claim(traced):
            return
        if self._stream_error:
            traced.error = self._stream_error
        if exhausted and not self._ended:
            traced.status = _field(self._last_response, "status")
            if traced.status is None or traced.status in PENDING_STATUSES:
                traced.error = traced.error or {
                    "code": "stream_interrupted", "message": "The stream stopped before the response ended"
                }
        # A pending response has the text of all its streams already.
        _record(traced, self._last_response, exception, "" if self._pending else self._output_text)
