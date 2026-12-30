"""OpenTelemetry Claude Agent SDK instrumentation.

Instruments the Claude Agent SDK (claude-agent-sdk) to record what the agent was
asked, answered and did. Since the SDK runs Claude Code as a subprocess, standard
Anthropic API instrumentation doesn't capture any calls. This instrumentor wraps
the SDK's own methods and records the prompts and messages that pass through them.
"""

import logging
from collections.abc import AsyncIterable
from typing import Collection

from opentelemetry.instrumentation.claude_agent_sdk.recorder import Recorder
from opentelemetry.instrumentation.claude_agent_sdk.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import is_instrumentation_enabled, unwrap
from opentelemetry.trace import get_tracer
from wrapt import resolve_path, wrap_function_wrapper

logger = logging.getLogger(__name__)

_instruments = ("claude-agent-sdk",)


class ClaudeAgentSDKInstrumentor(BaseInstrumentor):
    """OpenTelemetry instrumentor for the Claude Agent SDK."""

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):
        tracer = get_tracer(__name__, __version__, kwargs.get("tracer_provider"))
        self._wrapped = []
        for method, wrapper in (
            ("connect", _wrap_connect(tracer)),
            ("query", _wrap_client_query(tracer)),
            # `receive_response()` reads through this one too.
            ("receive_messages", _wrap_receive_messages(tracer)),
            ("disconnect", _wrap_disconnect),
        ):
            self._wrap("claude_agent_sdk", f"ClaudeSDKClient.{method}", wrapper)
        # Behind the public `query()`, so that an app that imported the function
        # before Moda started is recorded too.
        if not self._wrap("claude_agent_sdk._internal.client", "InternalClient.process_query", _wrap_query(tracer)):
            self._wrap("claude_agent_sdk", "query", _wrap_query(tracer))

    def _wrap(self, module: str, name: str, wrapper) -> bool:
        try:
            wrap_function_wrapper(module, name, wrapper)
        except Exception as e:
            logger.debug(f"Failed to wrap {module}.{name}: {e}")
            return False
        self._wrapped.append((module, name))
        return True

    def _uninstrument(self, **kwargs):
        for module, name in self._wrapped:
            try:
                owner, method, _ = resolve_path(module, name)
                unwrap(owner, method)
            except Exception as e:
                logger.debug(f"Failed to unwrap {module}.{name}: {e}")


def _recorder(tracer, client) -> Recorder:
    """The recorder of this client's session."""
    recorder = getattr(client, "_moda_recorder", None)
    if recorder is None:
        recorder = client._moda_recorder = Recorder(tracer, getattr(client, "options", None))
    return recorder


def _wrap_connect(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        if not is_instrumentation_enabled():
            return await wrapped(*args, **kwargs)
        previous = getattr(instance, "_moda_recorder", None)
        if previous is not None:
            previous.close()
            instance._moda_recorder = None
        return await _send(_recorder(tracer, instance), wrapped, args, kwargs)

    return wrapper


def _wrap_client_query(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        if not is_instrumentation_enabled():
            return await wrapped(*args, **kwargs)
        return await _send(_recorder(tracer, instance), wrapped, args, kwargs)

    return wrapper


async def _send(recorder, wrapped, args, kwargs):
    prompt, args, kwargs = _record_prompt(recorder, args, kwargs)
    try:
        return await wrapped(*args, **kwargs)
    except BaseException:
        recorder.not_sent(prompt)
        raise


def _wrap_receive_messages(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        stream = wrapped(*args, **kwargs)
        recorder = _recorder(tracer, instance) if is_instrumentation_enabled() else None
        reader = object()
        try:
            async for message in stream:
                if recorder:
                    recorder.message(message, reader)
                yield message
            if recorder:
                recorder.close()
        except Exception as e:
            if recorder:
                recorder.close(e)
            raise
        finally:
            if recorder:
                recorder.stop_reading(reader)
            await _close_stream(stream)

    return wrapper


async def _wrap_disconnect(wrapped, instance, args, kwargs):
    recorder = getattr(instance, "_moda_recorder", None)
    if recorder is not None:
        recorder.close()
    return await wrapped(*args, **kwargs)


def _wrap_query(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        recorder = None
        if is_instrumentation_enabled():
            recorder = Recorder(tracer, kwargs.get("options") or (args[1] if len(args) > 1 else None))
            _, args, kwargs = _record_prompt(recorder, args, kwargs)
        stream = wrapped(*args, **kwargs)
        try:
            async for message in stream:
                if recorder:
                    recorder.message(message)
                yield message
        except Exception as e:
            if recorder:
                recorder.close(e)
            raise
        finally:
            if recorder:
                recorder.close()
            await _close_stream(stream)

    return wrapper


def _record_prompt(recorder, args, kwargs):
    """Record the prompt of this call, or each one of a stream when the SDK takes it."""
    prompt = args[0] if args else kwargs.get("prompt")
    if isinstance(prompt, str):
        return recorder.prompt(prompt), args, kwargs
    if isinstance(prompt, AsyncIterable):
        recorded = _record_prompt_stream(recorder, prompt)
        if args:
            args = (recorded, *args[1:])
        else:
            kwargs = {**kwargs, "prompt": recorded}
    return None, args, kwargs


async def _record_prompt_stream(recorder, prompts):
    async for prompt in prompts:
        if isinstance(prompt, dict) and prompt.get("type") == "user" and isinstance(prompt.get("message"), dict):
            recorder.prompt(prompt["message"].get("content"))
        yield prompt


async def _close_stream(stream) -> None:
    # `async for` leaves the generator open when it stops early.
    close = getattr(stream, "aclose", None)
    if close is not None:
        await close()
