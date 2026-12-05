"""The experiment options this process has in code.

Filled at import time by `moda.define_experiment` and `@moda.option`. The
decision uses it to know which options this deploy can serve: when the rules
choose one that is not here (a rolling deploy, old and new servers side by
side), the default runs and the reason is `unknown_option`.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional

from moda.experiments._runtime import runtime

_KEY = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
OPTION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


@dataclass(frozen=True)
class RegisteredOption:
    """One option defined in code."""

    experiment: str
    name: str
    kind: str
    """`value` (from `define_experiment`) or `function` (from `@option`)."""
    description: Optional[str] = None
    value: Any = None
    function: Optional[Callable[..., Any]] = None
    is_default: bool = False


_lock = threading.Lock()
_options: Dict[str, Dict[str, RegisteredOption]] = {}
_known: Dict[str, FrozenSet[str]] = {}


def check_key(key: str) -> str:
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError(
            f"{key!r} is not a valid experiment key: use lowercase letters, digits, '.', '_' and '-', "
            "starting with a letter or digit, at most 128 characters"
        )
    return key


def check_name(name: str) -> str:
    if not isinstance(name, str) or not OPTION_NAME.fullmatch(name):
        raise ValueError(
            f"{name!r} is not a valid option name: use letters, digits, '.', '_' and '-', "
            "starting with a letter or digit, at most 64 characters"
        )
    return name


def register(option: RegisteredOption, replace_experiment: bool = False) -> None:
    with _lock:
        options = {} if replace_experiment else dict(_options.get(option.experiment, {}))
        options[option.name] = option
        _options[option.experiment] = options
        _known[option.experiment] = frozenset(options)
    runtime.note_interest()


def register_all(experiment: str, options: List[RegisteredOption]) -> None:
    """Replace every option of one experiment at once."""
    with _lock:
        _options[experiment] = {option.name: option for option in options}
        _known[experiment] = frozenset(option.name for option in options)
    runtime.note_interest()


def known_options(key: str) -> Optional[FrozenSet[str]]:
    """The option names this process has for `key`, or None when it defines none."""
    return _known.get(key)


def functions(key: str) -> Dict[str, Callable[..., Any]]:
    return {
        name: option.function
        for name, option in _options.get(key, {}).items()
        if option.function is not None
    }


def registered_experiments() -> Dict[str, List[RegisteredOption]]:
    """Every experiment defined in code, with its options. For tooling such as a sync command."""
    return {key: list(options.values()) for key, options in _options.items()}


def clear() -> None:
    """Forget every definition. For tests."""
    with _lock:
        _options.clear()
        _known.clear()
