# Moda Python SDK

LLM Observability with Automatic Conversation Threading

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## Installation

```bash
pip install moda-ai
```

## Quick Start

```python
import moda
from openai import OpenAI

# Initialize Moda with your API key
moda.init("moda_xxx")

# Set conversation ID for your session (recommended)
moda.conversation_id = "session_" + session_id

# Use OpenAI as normal - all calls are automatically tracked
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello!"}]
)

# Ensure all traces are sent
moda.flush()
```

## Features

### Conversation Tracking

#### Setting Conversation ID (Recommended)

For production use, explicitly set a conversation ID to group related LLM calls:

```python
# Property-style (recommended)
moda.conversation_id = "support_ticket_123"
client.chat.completions.create(...)
moda.conversation_id = None  # clear when done

# Or use the setter function
moda.set_conversation_id_value("support_ticket_123")

# Or use context manager (scoped)
with moda.set_conversation_id("support_ticket_123"):
    client.chat.completions.create(...)
```

#### Setting User ID

Associate LLM calls with specific users:

```python
moda.user_id = "user_12345"
client.chat.completions.create(...)
moda.user_id = None  # clear
```

#### Threads

The IDs belong to the current context, so concurrent requests never see each other's.
asyncio tasks, `asyncio.to_thread` and LangChain's `batch()` carry them along. A new
thread, a `ThreadPoolExecutor` and `loop.run_in_executor` start without them. Wrap the
function you hand over, in each request:

```python
threading.Thread(target=moda.propagate_context(work)).start()

with ThreadPoolExecutor() as pool:
    pool.map(moda.propagate_context(work), items)
```

### Automatic Fallback

If you don't set a conversation ID, the SDK computes a stable one for OpenAI and Anthropic calls from:
- The first user message
- The system prompt (if present)

With other providers, each call without an ID is its own conversation. So is each LangChain run, with
everything inside it.

This works for simple use cases but explicit IDs are recommended for production.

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
[`packages/moda/examples/experiments.py`](https://github.com/ModaLabs/moda-python/blob/main/packages/moda/examples/experiments.py):
`cd packages/moda && uv run python examples/experiments.py`.

## Supported Providers

- **OpenAI** (via `moda-openai`)
- **Anthropic** (via `moda-anthropic`)

### Anthropic calls without output or tokens

For Anthropic calls through `with_streaming_response`, and for streamed calls
through `with_raw_response`, Moda records the conversation ID and, when content
tracing is enabled for the call, the prompt. It records **no output or tokens**.
Your app reads those responses itself. To record token usage and capture output
when content tracing is enabled, use `messages.create()`, `messages.stream()`,
or `with_raw_response` without `stream=True`.

The exception is a `with_streaming_response` call without `stream=True` whose body
is already in memory when the call returns, for example from a custom HTTP
transport that buffers it. Moda then records it like a `messages.create()` call.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `MODA_API_KEY` | Your Moda API key |
| `MODA_BASE_URL` | Custom endpoint (default: `https://moda-ingest.modas.workers.dev/v1/traces`) |
| `MODA_RULES_URL` | Where experiment rules are downloaded from (default: `/v1/rules` on the endpoint above) |

## API Reference

### `moda.init(api_key, **kwargs)`

Initialize the Moda SDK.

**Parameters:**
- `api_key` (str): Your Moda API key
- `app_name` (str): Name of your application
- `endpoint` (str): Custom ingest endpoint
- `enabled` (bool): Enable/disable instrumentation

### `moda.conversation_id`

Property to get/set conversation ID (recommended).

```python
moda.conversation_id = "conv-123"  # set
print(moda.conversation_id)        # get
moda.conversation_id = None        # clear
```

### `moda.user_id`

Property to get/set user ID.

```python
moda.user_id = "user-456"  # set
print(moda.user_id)        # get
moda.user_id = None        # clear
```

### `moda.set_conversation_id(id)`

Context manager to set scoped conversation ID.

```python
with moda.set_conversation_id("conv-123"):
    # LLM calls here use "conv-123"
```

### `moda.set_user_id(id)`

Context manager to set scoped user ID.

```python
with moda.set_user_id("user-456"):
    # LLM calls here are attributed to "user-456"
```

### `moda.propagate_context(function)`

Wraps a function so that it runs with the current conversation and user IDs in another thread.

```python
executor.submit(moda.propagate_context(work), item)
```

### `moda.flush()`

Force flush all pending spans.

```python
moda.flush()  # Ensure traces are sent before exit
```

### Experiments

```python
moda.decide(key, *, default=None, default_value=..., user=None, conversation=None, organization=None,
            attributes=None, wait_for_rules=None, stamp=True) -> Decision
moda.define_experiment(key, *, options, default, description=None, wait_for_rules=None) -> ExperimentDefinition  # .decide(...)
moda.option(key, name, *, description=None)             # decorator
moda.experiment(key, *, default, options=None, fallback_on_error=False, wait_for_rules=None,
                user=None, conversation=None, organization=None, attributes=None) -> ExperimentRunner  # .run(...), .arun(...), .decide()
moda.prompt(key, *, default=None, default_value=None, versions=None, experiment=None, ...) -> PromptDecision
moda.wait_for_rules(timeout=1.0) -> bool                # await moda.wait_for_rules_async(timeout)
moda.refresh_rules() -> bool
moda.set_rules(document) / moda.get_rules()
moda.init(..., environment=None, experiments=None, rules=None, rules_url=None, rules_refresh_interval=30.0,
          wait_for_rules=None)
```

See [Experiments](#experiments).

## Span Attributes

Moda adds these attributes to LLM spans:

| Attribute | Description |
|-----------|-------------|
| `moda.conversation_id` | Stable conversation identifier |
| `moda.user_id` | User identifier (if set) |
| `moda.exposures` | Experiment decisions made for the conversation, as a JSON array (only after `moda.decide`) |

## Development

### Setup

```bash
# Clone the repository
git clone https://github.com/ModaLabs/moda-python.git
cd moda-python

# Install dependencies
cd packages/moda
uv sync --all-extras --dev
```

### Running Tests

```bash
# Unit tests
uv run pytest tests/test_conversation.py -v

# Integration tests
uv run pytest tests/test_integration.py -v
```

### Linting

```bash
uv run ruff check traceloop/
```

## Based on OpenLLMetry

This SDK is based on [OpenLLMetry](https://github.com/traceloop/openllmetry), an open-source observability framework built on OpenTelemetry. We've extended it with automatic conversation threading capabilities.

## License

Apache 2.0 - See [LICENSE](LICENSE) for details.
