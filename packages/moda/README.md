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

## What Is Recorded

By default, `moda.init` records model calls: those of the LLM providers and agent
frameworks in `moda.DEFAULT_INSTRUMENTS` whose package is installed. The rest can
carry your application's data, so it is recorded only when you name it:

| Off by default | `Instruments` |
|---|---|
| HTTP calls made with `requests` or `urllib3` | `REQUESTS`, `URLLIB3` |
| Web requests that a library records itself, as FastAPI does from 0.142.0, or an OpenTelemetry instrumentation that your app turned on | `WEB` |
| SQL statements (SQLAlchemy) and Redis commands | `PYMYSQL`, `REDIS` |
| Vector databases | `CHROMA`, `LANCEDB`, `MARQO`, `MILVUS`, `PINECONE`, `QDRANT`, `WEAVIATE` |
| Embedding calls of the providers and frameworks that are on | `EMBEDDINGS` |

`instruments` **replaces** the defaults, so add to them to keep recording model calls:

```python
from moda import DEFAULT_INSTRUMENTS, Instruments

# Model calls, plus HTTP and embedding calls
moda.init("YOUR_MODA_API_KEY", instruments=DEFAULT_INSTRUMENTS | {Instruments.REQUESTS, Instruments.EMBEDDINGS})

# Only OpenAI
moda.init("YOUR_MODA_API_KEY", instruments={Instruments.OPENAI})

# The defaults without LangChain
moda.init("YOUR_MODA_API_KEY", block_instruments={Instruments.LANGCHAIN})
```

- **`REQUESTS` and `URLLIB3` leave out query strings, fragments and `user:pass@`**,
  also in error messages. A recorded header ends at its first `?` or `#`. The rest of
  the address is sent, so a secret in the path is too.
- **They also add a `traceparent` header to the requests they record.** Without them,
  a service you call through `requests` or `urllib3` does not continue the trace,
  unless you use OpenTelemetry's own instrumentation. Chat calls of the OpenAI SDK
  carry the header either way.
- **`EMBEDDINGS` also covers metrics.** Without it, embedding calls send neither spans nor metrics.
  If your app turned Bedrock's instrumentation on before `moda.init`, its embedding calls
  are still sent. Let Moda turn it on to leave them out.
- **Spans your app creates itself** are always sent to Moda when both use the same tracer
  provider. So are those of instrumentation it turns on, except for web requests.
- **Web requests are recognised by the library that records them:** a web framework or client,
  or OpenTelemetry's instrumentation of one. The model calls inside a request are sent as
  usual. If your app puts model or Moda data on a web span, such as the option of
  `moda.decide`, only that data is sent.
- **Query strings, fragments and `user:pass@` are removed from the URL and header attributes
  of every span** sent to Moda, such as `url.query` and `http.url`. Your app's own exporters still
  get every span as it was recorded.

### Requests that are not sampled

A request can arrive with a `traceparent` header that marks it as not sampled (it ends in `-00`).
A web library that reads the header, as FastAPI does from 0.142.0, puts everything in the request
in that trace. The mark is about the traces of the service that sent it, so Moda records the
model calls of the request all the same. OpenTelemetry's batch and simple processors skip them,
so your own exporters do not get them, and your app passes the mark on as it came. A span
processor you wrote does get them, so that it can add or redact data in what Moda receives. If
it exports spans, let it skip those without `span.context.trace_flags.sampled`.

**If your app sets up its own tracer provider**, that provider's sampler decides, and by default
it leaves these requests out. Moda then logs one warning. To send every model call to Moda and
keep your own traces as they are, wrap your sampler:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult


class RecordForModa(Sampler):
    """Samples what your sampler samples, and records the rest for Moda."""

    def __init__(self, sampler):
        self.sampler = sampler

    def should_sample(self, parent_context, trace_id, name, kind=None, attributes=None, links=None, trace_state=None):
        result = self.sampler.should_sample(parent_context, trace_id, name, kind, attributes, links)
        if result.decision is Decision.DROP:
            return SamplingResult(Decision.RECORD_ONLY, attributes, result.trace_state)
        return result

    def get_description(self):
        return f"RecordForModa({self.sampler.get_description()})"


provider = TracerProvider()  # with your own sampler, if you have one
provider.sampler = RecordForModa(provider.sampler)
trace.set_tracer_provider(provider)
moda.init("YOUR_MODA_API_KEY")
```

Moda then also gets the other spans of requests you don't sample. Do not use this with Sentry's
`SentrySpanProcessor`: it exports without checking the mark, so Sentry would get them too.

What you pass to `moda.init` is used as it is. A `sampler` decides alone. A `processor` that skips
unsampled spans, as OpenTelemetry's own do, does not export these requests; the one from
`moda.Moda.get_default_span_processor()` does. Without the example above, a rate in
`OTEL_TRACES_SAMPLER` also limits what Moda gets.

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
