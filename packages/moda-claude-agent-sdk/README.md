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

One span for each prompt, each model message and each message of tool results:

| Span | Kind | Messages on it |
| --- | --- | --- |
| `claude_agent.prompt` | internal | `llm.prompts.0`, with the role `user`. |
| `claude_agent.chat` | client | `llm.completions.0`: the reply. |
| `claude_agent.tool_result` | internal | `llm.prompts.0`, with the role `tool`. |

They are sent when the reply is complete, a prompt just before it. If there is no reply, or
an error without one, the `claude_agent.chat` span has the last prompt instead.

For a question that takes one tool call:

```
claude_agent.prompt       llm.prompts.0.role         user
                          llm.prompts.0.content      Find me a tent
claude_agent.chat         llm.completions.0.role     assistant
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

A prompt, a reply or a message of tool results is made smaller if it has more than
500,000 bytes, because Moda refuses a request of more than 5 MB with every span
in it. The texts inside are cut, with a note of how much was left out, and large images and
files are replaced by a note, so the JSON stays valid. For a lower limit, set
OpenTelemetry's `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT`, which cuts the JSON itself.

A model message is every part that the CLI prints with the same message ID. With an SDK
that gives no message ID (before 0.1.60), it ends at a tool result, or where the token
counts change.

### Attributes

All of them have:

- `moda.conversation_id` and `moda.user_id`.
- `moda.message_order`: whole seconds since 2020-01-01 UTC, increased when needed so that
  no two spans of a conversation have the same one. It is the time Moda stores the
  messages at.
- `moda.external_message_id`: a random ID for the message on the span, unless your app has
  set one, for example in a span processor. It is the same when an export is sent again.
- `claude_agent.session_id`.
- For a subagent, `gen_ai.agent.name` and `claude_agent.parent_tool_use_id`.

`claude_agent.chat` also has:

- `gen_ai.system` (`Anthropic`) and `llm.request.type` (`chat`).
- `gen_ai.request.model` and `gen_ai.response.model`: the model that wrote the message. It
  can differ from the one in the options, which is used when a message names none.
- `gen_ai.response.id` and `gen_ai.response.finish_reasons`, when the SDK gives them.
- The tokens, below.
- On the last one of a turn, `claude_agent.num_turns` and `claude_agent.tool_call_count`.

The other two have no model, request type or tokens, because they are not model calls.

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
- **A prompt sent during a turn** is recorded before the next reply.
- **A client shared by several users** gives a reply a user only when the SDK says which
  prompt it answers. Send every prompt as a message with a `uuid` of its own, and read each
  turn to its `ResultMessage`, which lists the prompts that the turn took in. The spans of a
  turn are then sent at its result. This needs a `claude-agent-sdk` whose `ResultMessage` has
  `user_message_uuids`. Otherwise, once a client has had prompts from several users, its
  replies have no user, so that none ends up with the wrong one: nothing else shows for
  certain which prompt a reply answers. They have the agent's session ID as their
  conversation, unless all prompts were for the same one. Each prompt keeps its own user and
  conversation. For complete traces, use one client for each user.
- **One user who goes on to another conversation** with the same client has the replies in
  the conversation of the last prompt, or of the prompt that the SDK names.
- **A turn that the CLI starts by itself**, such as after a background task, belongs to the
  sender of the prompts on that client. If there were several, it has no user.
- **Parallel tool calls** are in the one reply that made them. Each result has its own span
  and names its call in `tool_use_id`.
- **Subagents** are in the same conversation. `claude_agent.parent_tool_use_id` is the ID of
  the call that started the subagent, and `gen_ai.agent.name` is its `subagent_type`. On a
  client shared by several users, one that goes on after the call has its result has no
  user, and neither has other late output of a tool. A subagent's prompt is the input of the
  call, and its answer is the result. The CLI gives its tool calls and results, and its text
  and thinking only with `forward_subagent_text=True`. Its spans have no tokens, because
  `ResultMessage` leaves them out.
- **Concurrent sessions** share nothing. Each has its own conversation and user.

Not recorded: the system prompt, and text that the CLI adds or repeats as a user message.

## Why this shape

- **Each message has a span and an ID of its own.** Without an ID, Moda tells the messages of
  a trace apart by who sent them and their text. Tool calls and tool results have no text
  there, so Moda would take two of them for the same message, and not process a request that
  has both. An ID is for every message on its span, so a span has only one.
- **No span is added around a turn.** It would have no message, and Moda shows a span
  without one as a tool call. If the app has a span of its own, these are its children.

## Content

Set `TRACELOOP_TRACE_CONTENT=false` to send no text: no prompts, replies, thinking, tool
names, inputs or results, subagent names or error messages. Models, tokens, times, IDs and
error types are still sent, and the spans of prompts and tool results are not.

When it is allowed for some requests only, each prompt needs its own permission. A reply or a
tool result needs that of the prompts it answers, if the SDK says which (see the shared client
above), and otherwise that of every prompt so far on that client.
