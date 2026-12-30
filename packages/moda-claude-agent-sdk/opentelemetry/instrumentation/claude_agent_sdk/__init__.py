"""OpenTelemetry Claude Agent SDK instrumentation.

Instruments the Claude Agent SDK (claude-agent-sdk) to record what the agent was
asked, answered and did. Since the SDK runs Claude Code as a subprocess, standard
Anthropic API instrumentation doesn't capture any calls. This instrumentor wraps
the SDK's own methods and records the prompts and messages that pass through them.
"""

import contextlib
import logging
import weakref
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
            # `receive_response()` reads through `receive_messages()`, but not with
            # `wait_for_background_agents`. The recorder takes each message once.
            ("receive_messages", _wrap_receive(tracer, until_the_end=True)),
            ("receive_response", _wrap_receive(tracer, until_the_end=False)),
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
        # For an app that stops reading and never disconnects.
        client._moda_close = weakref.finalize(client, recorder.close)
    return recorder


def _close_recorder(client) -> None:
    if getattr(client, "_moda_recorder", None) is not None:
        client._moda_recorder = None
        client._moda_close()  # which also makes it forget the recorder


def _wrap_connect(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        if not is_instrumentation_enabled():
            return await wrapped(*args, **kwargs)
        _close_recorder(instance)
        return await _send(_recorder(tracer, instance), wrapped, args, kwargs)

    return wrapper


def _wrap_client_query(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        if not is_instrumentation_enabled():
            return await wrapped(*args, **kwargs)
        return await _send(_recorder(tracer, instance), wrapped, args, kwargs)

    return wrapper


async def _send(recorder, wrapped, args, kwargs):
    prompt, stream, args, kwargs = _record_prompt(recorder, args, kwargs)
    try:
        result = await wrapped(*args, **kwargs)
        recorder.sent(prompt)
        return result
    except BaseException:
        recorder.not_sent(prompt)
        if stream is not None:
            with contextlib.suppress(RuntimeError):  # the SDK is still reading it
                await stream.aclose()
        raise


def _wrap_receive(tracer, until_the_end):
    async def wrapper(wrapped, instance, args, kwargs):
        stream = wrapped(*args, **kwargs)
        recorder = _recorder(tracer, instance) if is_instrumentation_enabled() else None
        try:
            async for message in stream:
                if recorder:
                    recorder.message(message)
                yield message
            if recorder and until_the_end:
                recorder.close()
        except Exception as e:
            if recorder:
                recorder.close(e)
            raise
        finally:
            # An app that stops early can read the rest later, so what is unfinished
            # is recorded then, or when it disconnects.
            await _close_stream(stream)

    return wrapper


async def _wrap_disconnect(wrapped, instance, args, kwargs):
    _close_recorder(instance)
    return await wrapped(*args, **kwargs)


def _wrap_query(tracer):
    async def wrapper(wrapped, instance, args, kwargs):
        recorder = None
        if is_instrumentation_enabled():
            recorder = Recorder(tracer, kwargs.get("options") or (args[1] if len(args) > 1 else None))
            prompt, _, args, kwargs = _record_prompt(recorder, args, kwargs)
            recorder.sent(prompt)  # recorded also if the CLI does not start, with the error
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
        return recorder.prompt(prompt), None, args, kwargs
    if not isinstance(prompt, AsyncIterable):
        return None, None, args, kwargs
    stream = _record_prompt_stream(recorder, prompt)
    if args:
        args = (stream, *args[1:])
    else:
        kwargs = {**kwargs, "prompt": stream}
    return None, stream, args, kwargs


async def _record_prompt_stream(recorder, prompts):
    async for prompt in prompts:
        recorded = None
        if isinstance(prompt, dict) and prompt.get("type") == "user" and isinstance(prompt.get("message"), dict):
            recorded = recorder.prompt(prompt["message"].get("content"), prompt.get("uuid"))
        try:
            yield prompt
        except GeneratorExit:
            recorder.not_sent(recorded)
            raise
        recorder.sent(recorded)  # the SDK asks for the next one after that


async def _close_stream(stream) -> None:
    # `async for` leaves the generator open when it stops early.
    close = getattr(stream, "aclose", None)
    if close is not None:
        await close()
