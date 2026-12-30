# moda-ai

Moda's Python SDK for LLM observability with automatic conversation threading. Built on OpenTelemetry.

## Installation

```bash
pip install moda-ai
```

## Quick Start

```python
import moda
from openai import OpenAI

moda.init("YOUR_MODA_API_KEY")

# Set conversation ID for your session (recommended)
moda.conversation_id = "session_" + session_id

client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello!"}]
)

moda.flush()
```

## Conversation Tracking

### Setting Conversation ID (Recommended)

For production use, explicitly set a conversation ID to group related LLM calls:

```python
# Property-style (recommended)
moda.conversation_id = "support_ticket_123"
client.chat.completions.create(...)
moda.conversation_id = None  # clear when done

# Or use the setter function
moda.set_conversation_id_value("support_ticket_123")
moda.set_conversation_id_value(None)  # clear

# Or use context manager (scoped)
with moda.set_conversation_id("support_ticket_123"):
    client.chat.completions.create(...)
```

### Setting User ID

Associate LLM calls with specific users:

```python
moda.user_id = "user_12345"
client.chat.completions.create(...)
moda.user_id = None  # clear
```

## Experiments

Run an A/B test, a rollout or remote config on anything about your agent: a
model, a prompt, a config object, or a whole agent. You name an experiment in
code; in Moda you choose who gets which **option**, change the split, or pause
it, with no deploy. The SDK decides locally (no network call, tens of
microseconds), writes each decision on the spans of the conversation, and Moda
compares the options on your signals.

Nothing changes in `moda.init`. The rules (who gets what) start downloading in
the background the first time you use an experiment; pass `experiments=True`
to start at init instead.

Pick the level you need. All three decide the same way and log the same way.

### Level 1: name only

Moda picks a name; your code branches on it.

```python
moda.conversation_id = conversation_id  # the IDs you already set for tracing
moda.user_id = user_id

option = moda.decide("support-agent", default="control").option

model = "model-b" if option == "candidate" else "model-a"
client.chat.completions.create(model=model, messages=messages)  # traced, with the decision on it
```

- **`default` is the option you get whenever the experiment serves none**: the
  user is outside it, it is paused, or the rules have not arrived. Always pass
  one. It is a name, like the options in Moda.
- **IDs come from `moda.user_id` and `moda.conversation_id`**, or pass them:
  `moda.decide(key, user=..., conversation=..., default=...)`. Use the same
  conversation ID your traces use, so the decision lands on them.
- **`attributes` are what targeting rules match on**:
  `moda.decide(key, attributes={"plan": "pro"}, default="control")`.
- **The same user gets the same answer** every time and in every service
  (the Node SDK included), so call `decide` wherever you need it.

### Level 2: typed values

Define the options in code and get a typed value back.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class AgentConfig:
    model: str
    temperature: float

support_config = moda.define_experiment(
    "support-agent.config",
    options={
        "control": AgentConfig(model="model-a", temperature=0.2),
        "candidate": AgentConfig(model="model-b", temperature=0.2),
    },
    default="control",
)

config = support_config.decide(attributes={"plan": "pro"}).value  # an AgentConfig
client.chat.completions.create(model=config.model, temperature=config.temperature, messages=messages)
```

Moda can only pick an option that exists in this code. For values edited in
Moda instead, pass `default_value`: the value to use when no option is served.
The result has its type, and an option whose value in Moda does not fit it is
not served:

```python
config = moda.decide(
    "support-agent.config", default="control", default_value=AgentConfig("model-a", 0.2)
).value                                                           # an AgentConfig
limits = moda.decide("support-agent.limits", default_value={"max_steps": 8}).value
```

### Level 3: wrapped functions

Register two versions of an agent and let Moda choose which one runs.

```python
@moda.option("support-agent", "v1")
def agent_v1(message: str) -> str:
    ...  # the current agent

@moda.option("support-agent", "v2", description="Planner plus executor")
def agent_v2(message: str) -> str:
    ...  # the whole new agent

reply = moda.experiment("support-agent", default=agent_v1).run(message)

# async def options work the same way:
reply = await moda.experiment("support-agent", default=agent_v1).arun(message)
```

- **Only the chosen function runs.** The default runs for users outside the
  experiment and whenever rules are missing.
- **It runs inside a span**, so its errors and latency count against that
  option and every model call inside is tagged with it.
- **An error is not retried on another option**, because a second run could
  repeat side effects. Pass `fallback_on_error=True` to run the default once.
- **During a rolling deploy** a server that does not have the chosen option yet
  runs the default, with the reason `unknown_option`.

### Prompt versions

```python
triage = moda.prompt(
    "support.triage",
    default_value="pv_current",                                           # the version ID to fall back to
    versions={"pv_current": CURRENT_TEMPLATE, "pv_next": NEXT_TEMPLATE},  # what this deploy can render
)
# triage.value is the template to use; triage.version_id is the version chosen.
```

Model calls that follow in the conversation are attributed to the chosen
version (`moda.prompt_key`, `moda.prompt_version_id`).

### What a decision returns

```python
d = moda.decide("support-agent", default="control")
d.option       # "candidate": the option served, or the default's name
d.value        # the option's value, or default_value; None for an option that is only a name
d.reason       # why: see below
d.probability  # 0.5: the chance of this option; set when reason is "experiment"
```

| `reason` | Meaning | You get |
|---|---|---|
| `experiment` | The split chose this option. The only reason Moda counts in results. | The option |
| `override` | This user was forced into an option in Moda, for testing | The option |
| `targeting_miss`, `traffic_miss` | The user does not match the targeting, or is outside the traffic share | Default |
| `disabled` | The experiment is paused (the kill switch) | Default |
| `default` | Moda has no experiment with this key | Default |
| `no_rules` | Rules have not been downloaded yet, or could not be | Default |
| `missing_unit` | No user or conversation ID to decide for | Default |
| `unknown_option` | The chosen option is not in this process: a function or prompt version this deploy does not have | Default |
| `invalid_value` | You asked for a typed value or a prompt, and the option in Moda has none, or one of the wrong kind | Default |
| `unsupported`, `error` | The experiment needs a newer SDK, or its rules are malformed | Default |

### When Moda is unreachable

A decision never raises, never waits on the network, and never changes what
your agent does beyond serving the default.

- **Rules download in the background** and are re-checked as often as Moda
  says (every 30 seconds). `moda.init` does not wait for them; until they
  arrive, decisions return the default with the reason `no_rules`.
- **Rules are per environment.** `moda.init(key, environment="staging")` uses
  staging's rules and marks the traces as staging; the default is production.
- **If a refresh fails**, for any reason, the last good rules stay in use, and
  the SDK asks again later (after five minutes if the key was rejected).
- **To start from known rules**, pass a snapshot: a dict, or the path of the
  file `moda experiments pull` writes at build time,
  `moda.init(key, rules=".moda/experiments.rules.production.json")`. It is used
  until downloaded rules replace it.
- **To wait for the first download**, pass `wait_for_rules=2.0` (seconds) to
  `moda.init`, or call `moda.wait_for_rules(timeout=0.5)`
  (`await moda.wait_for_rules_async(...)` in asyncio code).
- **Forked workers** (gunicorn, celery) and threads need nothing special.

### Scripts and serverless functions

A short-lived process downloads once and chooses, per call, between waiting
for that download and using the default in code:

```python
moda.init(os.environ["MODA_API_KEY"], experiments=True, rules_refresh_interval=None)  # once, no refresh

def handler(event, context):
    moda.user_id = event["user_id"]
    d = moda.decide("support-agent", default="control", wait_for_rules=0.15)  # cold start only; leave it out to never wait
    ...
    moda.flush()
```

### In tests

```python
moda.init(exporter=exporter, experiments=False, rules={"schemaVersion": 1, "version": 1, "experiments": {...}})
# or, at any time:
moda.set_rules({...})  # no network, no API key
```

A runnable walkthrough of all of this, offline, is in
[`examples/experiments.py`](https://github.com/ModaLabs/moda-python/blob/main/packages/moda/examples/experiments.py):
`cd packages/moda && uv run python examples/experiments.py`.

## Reported State Writes

A replay runs a past turn of your agent again, with the state it had then: its
memories, files, calendar, settings. Moda can infer that state from traces, but
it is exact when you report each write yourself. Do it in the code that every
write goes through, after the write has landed:

```python
import moda

moda.init("YOUR_MODA_API_KEY")
moda.configure_state_writes(stores=["memories", "posts", "files", "config"])  # once; `stores` is optional

moda.record_state_write(store="memories", op="upsert", key="m_1", value={"text": "Likes tea"}, user_id="u_42")
moda.record_state_write(store="posts", op="update", key="p_7", fields={"status": "scheduled"}, user_id="u_42")
moda.record_state_write(store="files", op="upsert", key="/USER.md", value="# Me", user_id="u_42")
moda.record_state_write(store="config", op="update", key="tenant", fields={"plan": "pro"}, shared=True)  # all users
moda.record_state_write(store="memories", op="delete", key="m_1", user_id="u_42")

moda.flush()  # before a script or a sandbox ends
```

State writes are enabled per workspace. Ask Moda to turn them on. Until then,
they are refused with a 404, which is logged.

| Field | |
|---|---|
| `store`, `key` | The collection, and the row's ID in it, as text. Use the names your replay seed expects. |
| `op` | `create` or `upsert` (the whole row in `value`), `update` (the changed `fields`), or `delete`. |
| `before` | Optional, on an `update`: the row before it, so a replay can fill in fields the update did not touch. |
| `user_id` | The end user the row belongs to, the same ID as on your traces. If you leave it out, see "Whose state it is" below. |
| `shared` | `True` for state that all your users share. |
| `conversation_id`, `trace_id` | Links to the turn. They default to the current ones. |
| `at` | When the write landed: a `datetime`, ISO 8601 text or a Unix time. Defaults to now. |
| `write_id` | Identifies the write; generated. To report a write again, use the same `write_id`, `at` and `user_id` or `shared=True`, and it is stored once. |

- **It returns at once and never raises**, from any thread or asyncio task. A
  background thread sends writes in batches and tries each batch three times.
  Failures are logged by the `moda.state` logger, or go to `on_error`.
- **Whose state it is.** A write belongs to its `user_id`. Without one, it gets
  the user of the current span, then `moda.user_id`. If none of them is set, all
  your users share the row. For state that they do share, pass `shared=True`,
  which ignores the span and `moda.user_id`. A write with both `shared=True` and
  a `user_id` is dropped and reported, and so is one whose user ID is not text.
  - If you pass a `trace_id` other than the current one, to report a write of
    another turn, also pass `user_id` or `shared=True`. The current user may not
    be that turn's, so without them the write is dropped and reported.
  - Set the user before you report the write. One that you add to the span
    afterwards does not count.
  - `moda.user_id` does not reach threads that you start yourself, and a span
    that is not sampled has no user. Pass `user_id` there.
- **The conversation** is found the same way: `conversation_id`, the current
  span's, then `moda.conversation_id`. It records where a write came from. It
  does not limit who sees the row, so a shared write keeps it too.
- **Writes are sent apart from your traces**, over HTTP, with the ID of the
  current trace. They are not on your spans, so your other exporters do not get
  them, and sampling does not drop them.
- **Before a process ends, call `moda.flush()`.** It sends finished spans and
  waits up to 30 seconds for state writes. In asyncio code, use `await
  asyncio.to_thread(moda.flush)`, which does not block the event loop.
  `moda.state.flush_state_writes_async()` waits only for state writes, not for
  spans. A normal interpreter exit flushes too, waiting about 10 seconds at most
  for state writes, or longer if the server answers very slowly. `os._exit`, a
  `multiprocessing` worker that ends and a killed sandbox do not flush. A flush
  does not mean that every write was stored: failures go to `on_error`.
- **Fields named like credentials are never sent.** A field is removed, at any
  depth, if its name contains `token`, `secret`, `password`, `passwd`, `api_key`,
  `authorization`, `cookie`, `refresh`, `access_key`, `private_key`,
  `code_verifier`, `session_key` or `credential`, in any case, and with `_`, `-`
  or nothing between the words. Other names, such as `pin` or `jwt`, and text
  that holds a secret are sent. Set your own pattern with `drop_keys`.
- **`redact` has the last look.** It gets a copy of each write and returns it,
  changed or not, or `None` to drop it. If it raises, the write is not sent. It
  sees the IDs that Moda filled in, so it can hash them. If it removes the user,
  it must set `shared` to `True`:

  ```python
  def redact(write):
      if write["store"] == "memories":
          write["value"] = {"text": mask(write["value"]["text"])}
      return write

  moda.configure_state_writes(redact=redact)
  ```
- **Turning content tracing off does not stop state writes.** With
  `TRACELOOP_TRACE_CONTENT=false`, Moda leaves prompts and output out of your
  traces, but each write you report is still sent with its content, because your
  code reports it explicitly. `moda.init(enabled=False)` and
  `TRACELOOP_TRACING_ENABLED=false` do stop them, unless you pass `api_key` to
  the writer.
- **Limits:** 64 KiB for `value`, `fields` and `before` together, and 32 levels
  of nesting. At most 5,000 writes or 64 MiB wait to be sent. What does not fit
  is dropped and reported.
- **Values** can hold dataclasses, Pydantic models, datetimes, UUIDs, Decimals,
  enums and NumPy arrays. Integers beyond 2^53 are sent as text, because JSON
  readers round them. Convert anything else to a dict first.

`moda.state.StateWriter(...)` takes the same options and gives you a writer to
pass around instead of the process-wide one.

## OpenClaw Integration

OpenClaw can export OpenTelemetry data via its `diagnostics-otel` plugin.
Moda provides helpers to generate OpenClaw config/env and trace OpenClaw runtime operations.

```python
import moda
from moda.openclaw import (
    get_openclaw_otel_config,
    get_openclaw_env,
    run_openclaw_cli,
)

moda.init("YOUR_MODA_API_KEY")

config = get_openclaw_otel_config(service_name="openclaw-gateway")
env = get_openclaw_env()

# Optional traced CLI invocation
result = run_openclaw_cli(["--help"], check=False)

# If OpenClaw is not installed globally, run via npx:
result = run_openclaw_cli(
    ["agent", "--help"],
    command_prefix=["npx", "-y", "openclaw@latest"],
    check=False,
)
print(result.returncode)
```

## Automatic Fallback

If you don't set a conversation ID, the SDK automatically computes one from the first user message and system prompt. This works for simple use cases but explicit IDs are recommended for production.

## Full Documentation

See the [main repository README](https://github.com/ModaLabs/moda-python) for complete documentation.
