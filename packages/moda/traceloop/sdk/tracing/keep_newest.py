"""Long conversations on one span.

OpenTelemetry keeps 128 attributes on a span by default and drops the oldest one
to add another. A message takes two or more, so a long conversation pushed out
what was recorded before it: the model, the conversation ID, the tokens.
"""

import re
from typing import Any, Dict, List, Mapping, Optional

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.trace import Span

MESSAGE = re.compile(r"gen_ai\.prompt\.(\d+)\.(role$)?")
TOOL = re.compile(r"llm\.request\.functions\.(\d+)\.")


def keep_newest(span: Span) -> None:
    """Have a span that Moda started drop its oldest messages when it is full,
    each of them whole. Other spans, also the app's own, stay as they are."""
    attributes = getattr(span, "_attributes", None)
    if type(attributes) is BoundedAttributes and attributes.maxlen:
        # OpenTelemetry has no setting for what a full span drops.
        attributes.__class__ = KeepNewest


class KeepNewest(BoundedAttributes):
    """A span's attributes, where the oldest messages make room for new ones."""

    # Attribute names by the index of their message or tool, once the span is full
    _messages: Optional[Dict[int, List[str]]] = None
    _tools: Dict[int, List[str]]
    _last_reply: int

    def __setitem__(self, key: str, value: Any) -> None:
        try:
            if key not in self and not self._immutable:
                self._make_room(key, value)
        except Exception:  # OpenTelemetry then drops its oldest attribute
            pass
        super().__setitem__(key, value)

    def _set_items(self, attributes: Mapping[str, Any]) -> None:
        # Newer versions of OpenTelemetry add several attributes at once.
        for key, value in attributes.items():
            self[key] = value

    def _make_room(self, key: str, value: Any) -> None:
        full = len(self) >= self.maxlen
        if self._messages is None:
            if not full:
                return
            self._messages, self._tools, self._last_reply = {}, {}, -1
            for name in self:
                self._note(name, self[name])
        self._note(key, value)
        while full and (names := self._least_needed(key)):
            for name in names:
                if name in self:
                    del self[name]
                    self.dropped += 1
            full = len(self) >= self.maxlen

    def _note(self, name: str, value: Any) -> None:
        if match := MESSAGE.match(name):
            index = int(match[1])
            self._messages.setdefault(index, []).append(name)
            if match[2] and value == "assistant":
                self._last_reply = max(index, self._last_reply)
        elif match := TOOL.match(name):
            self._tools.setdefault(int(match[1]), []).append(name)

    def _least_needed(self, new: str) -> List[str]:
        """The attributes to drop for a new one. First the oldest message, up to
        the last reply in the history, because Moda reads the messages after it.
        Then the first tool definition, and last the messages after that reply.
        Never the newest message, nor the tool that is being recorded."""
        messages, tools = self._messages, self._tools
        oldest = min(messages, default=0)
        if len(messages) > 1 and oldest < self._last_reply:
            return messages.pop(oldest)
        if tools and new not in tools[min(tools)]:
            return tools.pop(min(tools))
        return messages.pop(oldest) if len(messages) > 1 else []
