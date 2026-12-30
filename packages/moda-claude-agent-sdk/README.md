# moda-claude-agent-sdk

OpenTelemetry instrumentation for the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python).
It needs `claude-agent-sdk` 0.1.0 or later. Install it next to `moda-ai`, and `moda.init()` turns it on:

```bash
pip install moda-ai moda-claude-agent-sdk
```

The SDK runs Claude Code as a subprocess, so an instrumented Anthropic client sees none
of its calls. This package reads the prompts that the app sends and the messages that it
reads, through `query()` and through `ClaudeSDKClient` (`receive_response()` and
`receive_messages()`).

## What is recorded

One span for each model message and one for each message of tool results, sent when they
are complete:

| Span | Kind | Messages on it |
| --- | --- | --- |
| `claude_agent.chat` | client | `llm.prompts.N`: the user prompts since the last reply, if any. `llm.completions.0`: the reply. |
| `claude_agent.tool_result` | internal | `llm.prompts.0`, with the role `tool`. |

For a question that takes one tool call:

```
claude_agent.chat         llm.prompts.0.role         user
                          llm.prompts.0.content      Find me a tent
                          llm.completions.0.role     assistant
                          llm.completions.0.content  [{"type": "thinking", "thinking": "…"},
                                                      {"type": "text", "text": "Let me look."},
                                                      {"type": "tool_use", "id": "toolu_1", "name": "find_tent", "input": {"size": 2}}]
claude_agent.tool_result  llm.prompts.0.role         tool
                          llm.prompts.0.content      [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "…", "is_error": false}]
claude_agent.chat         llm.completions.0.role     assistant
                          llm.completions.0.content  This one is $199.
```

Content that is one piece of text is sent as it is. Anything else is a JSON list of blocks,
and so is text that starts with `[`, which could be mistaken for one.

A reply, a message of tool results, or the prompts on one span are made smaller if they have
more than 500,000 bytes, because Moda refuses a request of more than 5 MB with every span
in it. The texts inside are cut, with a note of how much was left out, and large images and
files are replaced by a note, so the JSON stays valid. For a lower limit, set
OpenTelemetry's `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT`, which cuts the JSON itself.

A model message is every part that the CLI prints with the same message ID. With an SDK
that gives no message ID (before 0.1.60), it ends at a tool result, or where the token
counts change.

### Attributes

Both spans have:

- `moda.conversation_id` and `moda.user_id`.
- `moda.message_order`: whole seconds since 2020-01-01 UTC, increased when needed so that
  no two spans of a conversation have the same one. It is the time Moda stores the
  messages at.
- `claude_agent.session_id`.
- For a subagent, `gen_ai.agent.name` and `claude_agent.parent_tool_use_id`.

`claude_agent.chat` also has:

- `gen_ai.system` (`Anthropic`) and `llm.request.type` (`chat`).
- `gen_ai.request.model` and `gen_ai.response.model`: the model that wrote the message. It
  can differ from the one in the options, which is used when a message names none.
- `gen_ai.response.id` and `gen_ai.response.finish_reasons`, when the SDK gives them.
- The tokens, below.
- On the last one of a turn, `claude_agent.num_turns` and `claude_agent.tool_call_count`.

`claude_agent.tool_result` has no model, request type or tokens, because it is not a model
call.

### Tokens

`gen_ai.usage.input_tokens` includes the cached tokens, which are also sent as
`gen_ai.usage.cache_read.input_tokens` and `gen_ai.usage.cache_creation.input_tokens`.
Output is `gen_ai.usage.output_tokens`.

**The spans of a turn add up to its `ResultMessage`.** Each message has its own input
tokens. The CLI prints a message before its output is counted, so the output of the whole
turn is on the last span, unless the app reads partial messages
(`include_partial_messages=True`), which have the count of each message.

If the app stops reading in the middle of a turn, the last reply stays open. Reading on
completes it. Otherwise it is sent when the client disconnects or is discarded, with the
counts printed so far, which can be low for the output.

### Errors

A `ResultMessage` with `is_error` marks the last span of the turn as an error.
`error.type` is the API's status code or the result's subtype, such as `error_max_turns`.
An exception marks it too, with the name of its class. Stopping early is not an error.

## How sessions are recorded

- **Several turns of one client** stay in one conversation: the one set with Moda when the
  prompt was sent, or else the last one set for that client, unless that was for a user who
  is not this prompt's, or else the agent's own session ID. The user is the one set when the
  prompt was sent. The IDs of a task that only reads the replies are not used.
- **A prompt sent during a turn** goes with the next reply. If more than 32 prompts wait for one
  reply, the first ones have spans of their own, because OpenTelemetry limits a span to 128
  attributes.
- **A client shared by several users or conversations** is recorded correctly when each
  prompt is sent after the last answer is complete. If prompts of several senders wait
  together, it depends on the CLI's version which of them a reply answers. Newer SDKs say so
  if you send prompts as messages with a `uuid`, and that is used. Without it, the reply gets
  only the IDs that the senders share, and otherwise the agent's session ID and no user, so
  that it never ends up with the wrong one. Each prompt keeps its sender's IDs, on a span of
  its own.
- **The answer to a background task** belongs to the sender who started the task. If the
  task ends in another sender's turn, the replies after that can be about either, so they get
  only the IDs that both share.
- **Any other turn that the CLI starts by itself** gets the IDs that all senders so far share.
  Newer SDKs say in the result that a turn was one of these. So once a client has had several
  senders, the spans of a turn can be sent at its result. If the result does not say, because
  the app stopped reading, a background task is running or the SDK is older, the reply is
  treated like one that could answer several.
- **Parallel tool calls** are in the one reply that made them. Each result has its own span
  and names its call in `tool_use_id`.
- **Subagents** are in the same conversation. `claude_agent.parent_tool_use_id` is the ID of
  the call that started the subagent, and `gen_ai.agent.name` is its `subagent_type`. One
  that goes on in the background still belongs to the sender whose turn started it. Its
  prompt is the input of that call, and its answer is the result. The CLI gives a subagent's
  tool calls and results, and its text and thinking only with `forward_subagent_text=True`.
  Its spans have no tokens, because `ResultMessage` leaves them out.
- **Concurrent sessions** share nothing. Each has its own conversation and user.

Not recorded: the system prompt, and text that the CLI adds or repeats as a user message.

## Why this shape

- **Tool results have a span of their own**, and are not on the span of the next reply. Moda
  stores a message under its conversation, trace, second and text, and a tool result and a
  reply without text have the same text there. On one span they share the rest too, and one
  replaces the other.
- **No span is added around a turn.** It would have no message, and Moda shows a span
  without one as a tool call. If the app has a span of its own, these are its children.

## Content

Set `TRACELOOP_TRACE_CONTENT=false` to send no text: no prompts, replies, thinking, tool
names, inputs or results, subagent names or error messages. Models, tokens, times, IDs and
error types are still sent, and `claude_agent.tool_result` spans are not.

When it is allowed for some requests only, each prompt needs its own permission, and a reply
needs that of every prompt that it can answer.
