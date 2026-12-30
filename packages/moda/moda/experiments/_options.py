"""Options defined in code: typed values and wrapped functions."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Generic,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    ParamSpec,
    Tuple,
    TypeVar,
    Union,
    overload,
)

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from traceloop.sdk.conversation import (
    _conversation_id_var,
    _user_id_var,
    get_conversation_id,
    get_user_id,
)
from traceloop.sdk.exposures import stamp_exposures
from traceloop.sdk.utils import record_exception

from moda.experiments import _contract, _registry
from moda.experiments._decide import make_decision
from moda.experiments._registry import RegisteredOption, check_key, check_name
from moda.experiments._runtime import expose, resolve, runtime
from moda.experiments._types import Decision

T = TypeVar("T")
R = TypeVar("R")
S = TypeVar("S")
P = ParamSpec("P")

OPTION_SPAN_NAME = "moda.experiment.option"
# Not `moda.experiment.<something>`: ingest reads that prefix as an exposure.
EXPERIMENT_KEY_ATTRIBUTE = "moda.experiment_key"
EXPERIMENT_OPTION_ATTRIBUTE = "moda.experiment_option"
EXPERIMENT_REASON_ATTRIBUTE = "moda.experiment_reason"
EXPERIMENT_FALLBACK_ATTRIBUTE = "moda.experiment_fallback"

_OPTION_MARK = "__moda_option__"


# ------------------------------------------------------------ typed values


class ExperimentDefinition(Generic[T]):
    """An experiment whose options are values written in code.

    Made by `moda.define_experiment`. Moda chooses among these options only,
    and `decide().value` is one of the objects given here, with its type.
    """

    def __init__(
        self,
        key: str,
        options: Mapping[str, T],
        default: str,
        description: Optional[str] = None,
        wait_for_rules: Optional[float] = None,
    ) -> None:
        self.key = check_key(key)
        self.options: Dict[str, T] = {check_name(name): value for name, value in options.items()}
        if default not in self.options:
            raise ValueError(f"the default {default!r} is not one of the options of {key!r}: {sorted(self.options)}")
        self.default = default
        self.description = description
        self.wait_for_rules = wait_for_rules

    def decide(
        self,
        *,
        user: Any = None,
        conversation: Any = None,
        organization: Any = None,
        attributes: Optional[Mapping[str, Any]] = None,
        wait_for_rules: Optional[float] = None,
        stamp: bool = True,
    ) -> Decision[T]:
        """Decide which of the options applies. Local, synchronous, never raises.

        The arguments are those of `moda.decide`. `value` is the chosen
        option's value from this definition; when the experiment does not
        apply, it is the default option's value.
        """
        decided, entry, _ = resolve(
            self.key,
            user=user,
            conversation=conversation,
            organization=organization,
            attributes=attributes,
            wait_for_rules=wait_for_rules if wait_for_rules is not None else self.wait_for_rules,
            default=self.default,
            known_options=self.options.keys(),
        )
        value = self.options.get(decided.get("option") or self.default, self.options[self.default])
        option_version = expose(decided, entry, attributes, user=user, conversation=conversation, stamp=stamp)
        return make_decision(decided, value, option_version)


def define_experiment(
    key: str,
    *,
    options: Mapping[str, T],
    default: str,
    description: Optional[str] = None,
    wait_for_rules: Optional[float] = None,
) -> ExperimentDefinition[T]:
    """Define an experiment's options as typed values, in code.

        @dataclass(frozen=True)
        class AgentConfig:
            model: str
            temperature: float

        support_config = moda.define_experiment(
            "support-agent.config",
            options={
                "control": AgentConfig("model-a", 0.2),
                "candidate": AgentConfig("model-b", 0.2),
            },
            default="control",
        )

        config = support_config.decide().value      # an AgentConfig

    Args:
        key: The experiment's key in Moda.
        options: Option name to value. The values can be anything; a frozen
            dataclass or a `TypedDict` gives the caller a precise type.
        default: The name of the option to use when the experiment does not
            apply or the rules cannot be reached.
        description: Shown next to the experiment in Moda.
        wait_for_rules: Seconds each decision may wait for the first rules
            download. For short-lived processes. A decision can override it.

    Raises:
        ValueError: The key, an option name or the default is not valid. This
            is a mistake in the code, so it fails where the experiment is defined.
    """
    definition = ExperimentDefinition(key, options, default, description, wait_for_rules)
    _registry.register_all(
        definition.key,
        [
            RegisteredOption(
                experiment=definition.key,
                name=name,
                kind="value",
                description=description,
                value=value,
                is_default=name == default,
            )
            for name, value in definition.options.items()
        ],
    )
    return definition


# -------------------------------------------------------- wrapped functions


def option(
    experiment: str,
    name: str,
    *,
    description: Optional[str] = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Register a function as one option of an experiment.

        @moda.option("support-agent", "v1")
        def agent_v1(message: str) -> str: ...

        @moda.option("support-agent", "v2", description="Planner plus executor")
        def agent_v2(message: str) -> str: ...

        reply = moda.experiment("support-agent", default=agent_v1).run(message)

    The function is returned unchanged, so it can still be called directly.
    Works on `async def` functions too.

    Raises:
        ValueError: The experiment key or the option name is not valid.
    """
    check_key(experiment)
    check_name(name)

    def register(function: Callable[P, R]) -> Callable[P, R]:
        _registry.register(
            RegisteredOption(
                experiment=experiment,
                name=name,
                kind="function",
                description=description,
                function=function,
            )
        )
        try:
            marks = dict(getattr(function, _OPTION_MARK, {}))
            marks[experiment] = name
            setattr(function, _OPTION_MARK, marks)
        except Exception:
            pass
        return function

    return register


def _option_name(function: Callable[..., Any], experiment: str) -> Optional[str]:
    marks = getattr(function, _OPTION_MARK, None)
    name = marks.get(experiment) if isinstance(marks, dict) else None
    return name if isinstance(name, str) else None


def _tracer() -> Tracer:
    try:
        from traceloop.sdk.tracing.tracing import TracerWrapper

        if hasattr(TracerWrapper, "instance"):
            tracer: Tracer = TracerWrapper.instance.get_tracer()
            return tracer
    except Exception:
        pass
    return trace.get_tracer("moda.experiments")


def _start_option_span(decision: "Decision[Any]", name: Optional[str], fallback: bool) -> Span:
    """Start the span for one option's run. `_running` makes it current and ends it."""
    span = _tracer().start_span(OPTION_SPAN_NAME)
    try:
        span.set_attribute(EXPERIMENT_KEY_ATTRIBUTE, decision.key)
        if name:
            span.set_attribute(EXPERIMENT_OPTION_ATTRIBUTE, name)
        span.set_attribute(EXPERIMENT_REASON_ATTRIBUTE, decision.reason)
        if fallback:
            span.set_attribute(EXPERIMENT_FALLBACK_ATTRIBUTE, True)
        conversation_id = get_conversation_id()
        if conversation_id:
            span.set_attribute("moda.conversation_id", conversation_id)
        user_id = get_user_id()
        if user_id:
            span.set_attribute("moda.user_id", user_id)
        stamp_exposures(span)
    except Exception:
        pass
    return span


@contextmanager
def _running(span: Span, end: bool = True) -> Iterator[Span]:
    """Make an option's span current while its code runs.

    An error is recorded on the span, ends it, and is raised again. Without an
    error the span ends here unless `end` is false: the option returned
    something still to be awaited, and whoever awaits it ends the span.
    """
    failed = False
    try:
        with trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
            yield span
    except BaseException as error:
        failed = True
        if isinstance(error, Exception):
            try:
                record_exception(span, error)
                span.set_attribute("error.type", type(error).__qualname__)
                span.set_status(Status(StatusCode.ERROR, str(error)))
            except Exception:
                pass
        raise
    finally:
        if end or failed:
            span.end()


@contextmanager
def _option_span(decision: "Decision[Any]", name: Optional[str], fallback: bool) -> Iterator[Span]:
    """The span around one option's run. Its duration and its error belong to the option."""
    with _running(_start_option_span(decision, name, fallback)) as span:
        yield span


class ExperimentRunner(Generic[P, R]):
    """Runs the one function an experiment chose. Made by `moda.experiment`."""

    def __init__(
        self,
        key: str,
        default: Union[str, Callable[P, R]],
        options: Optional[Iterable[Callable[P, R]]] = None,
        *,
        user: Any = None,
        conversation: Any = None,
        organization: Any = None,
        attributes: Optional[Mapping[str, Any]] = None,
        wait_for_rules: Optional[float] = None,
        fallback_on_error: bool = False,
    ) -> None:
        self.key = key
        self._default = default
        self._options = list(options) if options is not None else None
        self._user = user
        self._conversation = conversation
        self._organization = organization
        self._attributes = attributes
        self._wait_for_rules = wait_for_rules
        self._fallback_on_error = fallback_on_error

    def _functions(self) -> Tuple[Dict[str, Callable[..., Any]], Optional[str], Callable[..., Any]]:
        """The functions this process has, the default's name, and the default."""
        if self._options is None:
            functions = _registry.functions(self.key)
        else:
            functions = {}
            for function in self._options:
                name = _option_name(function, self.key)
                if name is None:
                    raise LookupError(
                        f"{getattr(function, '__name__', function)!r} is not an option of {self.key!r}: "
                        f'decorate it with @moda.option("{self.key}", "<name>")'
                    )
                functions[name] = function
        default = self._default
        if isinstance(default, str):
            if default not in functions:
                raise LookupError(
                    f"the default option {default!r} of {self.key!r} is not registered in this process: "
                    f'decorate a function with @moda.option("{self.key}", "{default}") '
                    "and make sure its module is imported"
                )
            return functions, default, functions[default]
        default_name = _option_name(default, self.key)
        if default_name is not None:
            functions.setdefault(default_name, default)
        return functions, default_name, default

    def _decide(self, wait_for_rules: Optional[float]) -> Decision[Callable[P, R]]:
        functions, default_name, default = self._functions()
        decided, entry, _ = resolve(
            self.key,
            user=self._user,
            conversation=self._conversation,
            organization=self._organization,
            attributes=self._attributes,
            wait_for_rules=wait_for_rules,
            default=default_name,
            known_options=functions.keys(),
        )
        function = functions[decided["option"]] if entry is not None else default
        option_version = expose(
            decided, entry, self._attributes, user=self._user, conversation=self._conversation
        )
        return make_decision(decided, function, option_version)

    def decide(self) -> Decision[Callable[P, R]]:
        """Decide without running anything. `value` is the function that `run` would call."""
        return self._decide(self._wait_for_rules)

    @contextmanager
    def _scope(self) -> Iterator[None]:
        """The IDs given to the runner, as the current conversation and user.

        The decision was made for them, so the option's span, and every span
        the option's code starts, must belong to them too. What was current
        before is restored afterwards.
        """
        tokens = []
        try:
            conversation = _contract.normalize_unit_id(self._conversation)
            if conversation is not None:
                tokens.append((_conversation_id_var, _conversation_id_var.set(conversation)))
            user = _contract.normalize_unit_id(self._user)
            if user is not None:
                tokens.append((_user_id_var, _user_id_var.set(user)))
        except Exception:
            pass
        try:
            yield
        finally:
            for variable, token in reversed(tokens):
                try:
                    variable.reset(token)
                except Exception:
                    pass

    def _fallback(self, function: Any) -> Optional[Tuple[Optional[str], Callable[..., Any]]]:
        """The default to run after `function` raised, or None to let the error out.

        Never the function that just raised: when the split itself chose the
        default, running it again would repeat its side effects.
        """
        if not self._fallback_on_error:
            return None
        _, default_name, default = self._functions()
        if function is default:
            return None
        return default_name, default

    def _call(self, decision: "Decision[Any]", args: Any, kwargs: Any) -> Any:
        function = decision.value
        if inspect.iscoroutinefunction(inspect.unwrap(function)):
            return self._call_async(decision, args, kwargs)
        with self._scope():
            span = _start_option_span(decision, decision.option, False)
            try:
                with _running(span, end=False):
                    result = function(*args, **kwargs)
            except Exception:
                fallback = self._fallback(function)
                if fallback is None:
                    raise
                return self._call_default(decision, fallback, args, kwargs)
            if inspect.isawaitable(result):
                # An object with an async `__call__`, or a plain function that
                # returns a coroutine: the work has not happened yet. It is
                # awaited inside the same scope and span, with the same
                # fallback, as an `async def` option.
                return self._finish(decision, function, result, span, args, kwargs)
            span.end()
            return result

    def _call_default(
        self,
        decision: "Decision[Any]",
        fallback: Tuple[Optional[str], Callable[..., Any]],
        args: Any,
        kwargs: Any,
    ) -> Any:
        """Run the default after the chosen option raised. Its own error is final."""
        default_name, default = fallback
        span = _start_option_span(decision, default_name, True)
        with _running(span, end=False):
            result = default(*args, **kwargs)
        if inspect.isawaitable(result):
            return self._finish(decision, None, result, span, args, kwargs)
        span.end()
        return result

    async def _finish(
        self,
        decision: "Decision[Any]",
        function: Any,
        awaitable: Any,
        span: Span,
        args: Any,
        kwargs: Any,
    ) -> Any:
        """Await what an option returned, inside the option's scope and span.

        `function` is the option that returned it, or None when it was already
        the default running as the fallback.
        """
        with self._scope():
            try:
                with _running(span):
                    return await awaitable
            except Exception:
                fallback = self._fallback(function) if function is not None else None
                if fallback is None:
                    raise
            result = self._call_default(decision, fallback, args, kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result

    async def _call_async(self, decision: "Decision[Any]", args: Any, kwargs: Any) -> Any:
        with self._scope():
            try:
                with _option_span(decision, decision.option, False):
                    return await decision.value(*args, **kwargs)
            except Exception:
                fallback = self._fallback(decision.value)
                if fallback is None:
                    raise
            result = self._call_default(decision, fallback, args, kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result

    def run(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run the chosen function with these arguments and return what it returns.

        Only one function runs: the option the experiment chose, or the default
        for a user outside the experiment, when the rules are missing, and when
        the rules name an option this process does not have. A span is opened
        around it. If it raises, the error is recorded on that span and raised
        again; no other option is tried unless `fallback_on_error` was set.

        For an `async def` option this returns its awaitable; `arun` awaits it.
        """
        # Decided before the runner's IDs become current: a span that is
        # already open belongs to whoever opened it, and must not be handed a
        # decision made for someone else. `_call` scopes the run itself.
        decision = self._decide(self._wait_for_rules)
        result: R = self._call(decision, args, kwargs)
        return result

    async def arun(self: "ExperimentRunner[P, Awaitable[S]]", *args: P.args, **kwargs: P.kwargs) -> S:
        """`run` for asyncio code: awaits the chosen function.

        Waiting for the first rules (`wait_for_rules`) does not block the
        event loop here.
        """
        if self._wait_for_rules:
            await runtime.wait_async(self._wait_for_rules)
        decision = self._decide(None)
        result = self._call(decision, args, kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result  # type: ignore[no-any-return]


@overload
def experiment(
    key: str,
    *,
    default: Callable[P, R],
    options: Optional[Iterable[Callable[P, R]]] = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    fallback_on_error: bool = False,
) -> ExperimentRunner[P, R]: ...


@overload
def experiment(
    key: str,
    *,
    default: str,
    options: Iterable[Callable[P, R]],
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    fallback_on_error: bool = False,
) -> ExperimentRunner[P, R]: ...


@overload
def experiment(
    key: str,
    *,
    default: str,
    options: None = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    fallback_on_error: bool = False,
) -> ExperimentRunner[..., Any]: ...


def experiment(
    key: str,
    *,
    default: Any,
    options: Any = None,
    user: Any = None,
    conversation: Any = None,
    organization: Any = None,
    attributes: Optional[Mapping[str, Any]] = None,
    wait_for_rules: Optional[float] = None,
    fallback_on_error: bool = False,
) -> "ExperimentRunner[Any, Any]":
    """Run the function an experiment chooses among those registered with `@moda.option`.

        reply = moda.experiment("support-agent", default=agent_v1).run(message)
        reply = await moda.experiment("support-agent", default=agent_v1).arun(message)

    Args:
        key: The experiment's key in Moda.
        default: The option to run when the experiment does not apply or the
            rules cannot be reached: the decorated function itself (its
            signature then types `run`), or its option name.
        options: The decorated functions to choose among. Defaults to every
            function registered for `key` in this process.
        user, conversation, organization, attributes, wait_for_rules: As in `moda.decide`.
        fallback_on_error: If the chosen option raises, run the default option
            instead of raising. Off by default: a second run can repeat side
            effects the first one already had, such as a sent email.

    Returns:
        An `ExperimentRunner`. Call `run(...)` or `await arun(...)` with the
        function's own arguments. Nothing is decided until then.

    Raises:
        ValueError: The key is not valid.
        LookupError (from `run`): `default` names an option that no imported
            module registered, or `options` holds an undecorated function.
    """
    check_key(key)
    return ExperimentRunner(
        key,
        default,
        options,
        user=user,
        conversation=conversation,
        organization=organization,
        attributes=attributes,
        wait_for_rules=wait_for_rules,
        fallback_on_error=fallback_on_error,
    )
