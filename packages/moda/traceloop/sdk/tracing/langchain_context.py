"""Stops LangChain's instrumentation from leaving a finished run's context behind.

Versions that install next to `moda-ai` leave the span of a finished model call current, and the run's `metadata` in
the context. The next, unrelated call then joined the same trace, which is its conversation when no ID is set, and got
the metadata, which can hold a `session_id`.
"""

import functools
import weakref
from typing import Any, Callable, Tuple

from opentelemetry.context import _RUNTIME_CONTEXT, Context, attach, get_current
from opentelemetry.trace import Span, get_current_span
from wrapt import wrap_function_wrapper

from traceloop.sdk.tracing.native_spans import SENDS_ONE_REQUEST

_PATCHED = "_moda_restores_context"
_ANTHROPIC_MODELS = ("ChatAnthropic", "AnthropicLLM")
_ASYNC_ENDS = [
    ("langchain_core.language_models.chat_models", "BaseChatModel.agenerate"),
    ("langchain_core.language_models.llms", "BaseLLM.agenerate"),
    *(
        ("langchain_core.callbacks.manager", f"AsyncCallbackManagerFor{run}Run.on_{event}_{end}")
        for run, event in (("LLM", "llm"), ("Chain", "chain"), ("Tool", "tool"), ("Retriever", "retriever"))
        for end in ("end", "error")
    ),
]


def restore_context_after_runs() -> None:
    """Call it after `instrument()`. Calling it again does nothing."""
    from opentelemetry.instrumentation.langchain.callback_handler import TraceloopCallbackHandler as Handler

    create_span = getattr(Handler, "_create_span", None)
    end_span = getattr(Handler, "_end_span", None)
    if not create_span or not end_span:  # a version that works differently
        return
    if getattr(Handler, _PATCHED, False):
        return
    setattr(Handler, _PATCHED, True)
    # The context each run's span started in, and the token that restores it, or None once the run is over.
    runs: "weakref.WeakKeyDictionary[Span, Tuple[Context, Any]]" = weakref.WeakKeyDictionary()

    def leave_finished_runs() -> None:
        context = get_current()
        while (run := runs.get(get_current_span(context))) and run[1] is None:
            context = run[0]
        if context is not get_current():
            attach(context)

    @functools.wraps(create_span)
    def creating(self: Any, *args: Any, **kwargs: Any) -> Span:
        leave_finished_runs()
        context = get_current()
        token = attach(context)
        span: Span = create_span(self, *args, **kwargs)
        runs[span] = context, token
        return span

    @functools.wraps(end_span)
    def ending(self: Any, span: Span, *args: Any, **kwargs: Any) -> None:
        end_span(self, span, *args, **kwargs)
        context, token = runs.get(span, (None, None))
        if context is None or token is None:
            return
        runs[span] = context, None
        try:
            _RUNTIME_CONTEXT.detach(token)
        except ValueError:  # async runs end in a task of their own: `finishing` leaves this one in the caller's
            return
        # Runs that started together end in the same order, so the one this started in can be over too.
        leave_finished_runs()

    def creating_model_span(create: Callable[..., Span], _: Any, args: Any, kwargs: Any) -> Span:
        span = create(*args, **kwargs)
        # The class, because the span has the name the app gave the model. A subclass can do anything.
        if ((kwargs.get("serialized") or {}).get("id") or [""])[-1] in _ANTHROPIC_MODELS:
            SENDS_ONE_REQUEST[span] = None  # not sent yet
        return span

    async def finishing(method: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
        try:
            return await method(*args, **kwargs)
        finally:
            leave_finished_runs()

    def starting_graph(stream: Callable[..., Any], graph: Any, args: Any, kwargs: Any) -> Any:
        leave_finished_runs()
        return stream(*args, **kwargs)

    Handler._create_span = creating
    Handler._end_span = ending
    if hasattr(Handler, "_create_llm_span"):
        wrap_function_wrapper(Handler, "_create_llm_span", creating_model_span)
    # What the task that started an async run awaits last. Models end their runs in tasks that `agenerate` gathers.
    for module, method in _ASYNC_ENDS:
        try:
            wrap_function_wrapper(module, method, finishing)
        except (ImportError, AttributeError):  # another version of LangChain
            pass
    # A graph's own span does not go through the handler.
    for method in ("Pregel.stream", "Pregel.astream"):
        try:
            wrap_function_wrapper("langgraph.pregel", method, starting_graph)
        except (ImportError, AttributeError):  # LangGraph is not installed
            pass
