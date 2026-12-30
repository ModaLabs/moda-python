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

## Turn Snapshots

A turn snapshot records what an agent's turn started from: the tools the model
was offered, the state your code reads, and the version of the agent. Moda uses
it to replay the turn later. It works with any Python agent, sync or async.
Moda turns it on per account; until then the SDK reports `HTTP 404`.

A code review agent recording its starting point:

```python
import os
import moda

moda.init()  # reads MODA_API_KEY

snapshots = moda.TurnSnapshots(
    "code-review",
    commit=os.environ["GIT_SHA"],  # the agent's own version, not the reviewed code
)

def review(run_id, pr, tools):
    moda.conversation_id = f"{pr.repo}#{pr.number}"
    snapshots.capture(
        run_id,
        tools=tools,  # the list you pass to OpenAI or Anthropic
        state={
            "review": {
                "repo": pr.repo,
                "pr": pr.number,
                "baseSha": pr.base_sha,
                "headSha": pr.head_sha,
            }
        },
    )
    ...  # run the agent
    moda.flush()  # before a script or sandbox exits
```

Create one `TurnSnapshots` per agent and keep it. Call `capture` once per turn,
before the first model call.

| `capture` argument | |
|---|---|
| `turn_id` | Your own ID for the turn |
| `conversation_id` | Defaults to `moda.conversation_id`. Must match the turn's traces |
| `tools` | OpenAI, Anthropic or MCP tool definitions, as a list or a dict by name |
| `state` | Whatever the agent's behavior depends on, by name. Moda stores it as it is, even with content tracing off, so leave secrets out |
| `continuation` | `True` for a later step of a turn that already has a snapshot |
| `trace_id`, `span_id` | Hex IDs of the turn's trace in Moda. Leave them out if it has not started |

Two more things a turn can depend on:

```python
# Everything an MCP server or toolkit offers, when the model is not given all of it directly.
# Goes with every later capture of this TurnSnapshots.
snapshots.record_tool_list("mcp", "github", tools)

# A memory lookup, with one score per ID. Goes with the conversation's next capture only.
snapshots.record_recall("user goals", ids=["mem_1"], scores=[0.82])
```

With content tracing on, files sent inline (as base64) in a traced OpenAI or
Anthropic call are uploaded for you. For a model call you record yourself,
upload the file and put the returned block in the recorded message. Don't send
the block to the model provider, which doesn't accept it.

```python
import json

from opentelemetry import trace
from traceloop.sdk.tracing.manual import LLMMessage, track_llm_call

content = [{"type": "text", "text": "What does this chart show?"}]
block = snapshots.upload_media(image_bytes, "image/png", file_name="chart.png")
if block:
    content.append(block)

with track_llm_call(vendor="my-provider", type="chat") as span:
    # Links the message to the turn. Automatic only for traced provider calls.
    trace.get_current_span().set_attribute("moda.conversation_id", moda.conversation_id)
    span.report_request(model="my-model", messages=[LLMMessage(role="user", content=json.dumps(content))])
    answer = call_my_model(image_bytes)  # your own call, with the image itself
    span.report_response(model="my-model", completions=[answer])
```

- **Your app is not affected.** Inputs are copied, never changed, and sent from
  background threads. Failures go to `on_error` (default: a log warning), usually
  on one of those threads.
- **Flush before a short-lived process exits.** `moda.flush()` waits up to 30
  seconds and tries failed files once more. It blocks, so in asyncio use
  `await asyncio.to_thread(moda.flush)`. Without it, exit waits up to 5 seconds.
  `snapshots.flush()` returns `True` when nothing is left to send or retry. What
  was lost goes to `on_error`.
- **Large content is sent once.** Tool lists, `state` fields over 8 KB and those
  named in `state_artifact_keys` are uploaded as files, once per content, and
  referenced by hash.
- **A snapshot is at most 64 KB.** Beyond that the SDK drops the memory lookup,
  then moves `state` fields to files, largest first, then shortens the tools and
  tool lists. `state["$truncated"]` says what was left out.
- **State must have a JSON form.** Dataclasses, pydantic models, dates, enums,
  UUIDs and sets work. Any other field is replaced by an error marker and
  reported. Send integers beyond 2^53 as text to keep them exact.
- **A tool list nested over 200 levels is refused** and reported. The list
  recorded before it stays in use.
- **Failed requests are tried once more.** A file that still fails is kept in
  memory for up to 24 hours and sent by a later `capture`, `retry_pending()` or
  flush. A snapshot that still fails is lost.
- **Nothing is sent when Moda is disabled**, with `moda.init(enabled=False)` or
  `TRACELOOP_TRACING_ENABLED=false`. That includes what was still waiting.

`TurnSnapshots` also takes `timeout` in seconds, `tool_source`, a function that
names where an offered tool comes from, and `api_key` and `endpoint`.

Leave those two out after a plain `moda.init`: snapshots go where the traces go,
with the same credentials, even if `moda.init` runs again. Pass both if you don't
call `moda.init`, or if you give it a custom `exporter` or `processor`, because
Moda can't tell where those send. Until you do, no snapshot is sent and
`on_error` says so.

Snapshots don't use the OpenTelemetry certificate variables. For an endpoint with
a private certificate authority, set `SSL_CERT_FILE`. An endpoint that requires a
client certificate gets traces, but no snapshots.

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
