"""One process, a local stack, the real exporter.

A fresh interpreter initialises the SDK against a local server that stands in
for Moda (`GET /v1/rules`, `POST /v1/traces`) and for the model providers. It
downloads the rules, decides, calls OpenAI and Anthropic through the real
client libraries and instrumentation, and exports over OTLP/HTTP. The test
then decodes what arrived at `/v1/traces`, which is what Moda's ingest would
read.
"""

import json
import os
import subprocess
import sys
import textwrap

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from .test_exposures import ANTHROPIC_MESSAGE, CHAT_COMPLETION

AGENT = """
import moda
from traceloop.sdk.decorators import workflow

moda.init("test-key", app_name="sample-agent", endpoint=BASE, disable_batch=True, wait_for_rules=10)

from anthropic import Anthropic
from openai import OpenAI

openai = OpenAI(api_key="test", base_url=BASE, max_retries=0)
try:
    anthropic = Anthropic(api_key="test", base_url=BASE, max_retries=0)
except TypeError:  # anthropic releases from before httpx 0.28
    import httpx
    anthropic = Anthropic(api_key="test", base_url=BASE, max_retries=0, http_client=httpx.Client())


@moda.option("support-agent", "v1")
def agent_v1(message):
    return openai.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": message}])


@moda.option("support-agent", "v2")
def agent_v2(message):
    return anthropic.messages.create(
        model="claude-3-haiku-20240307", max_tokens=16, messages=[{"role": "user", "content": message}]
    )


@moda.option("support-agent", "v3")
def agent_v3(message):
    return agent_v1(message)


@workflow(name="handle_turn")
def handle_turn(message):
    config = moda.decide(
        "support-agent.config",
        attributes={"plan": "pro"},
        default="control",
        default_value={"model": "model-a", "temperature": 0.2},
    )
    reply = moda.experiment("support-agent", default=agent_v1).run(message)
    anthropic.messages.create(
        model="claude-3-haiku-20240307", max_tokens=16, messages=[{"role": "user", "content": "Summarise."}]
    )
    openai.chat.completions.create(model=config.value["model"], messages=[{"role": "user", "content": "Title?"}])
    return reply


moda.user_id = "user-1"
moda.conversation_id = "c_1"
handle_turn("Where is my order?")
moda.flush()
"""


def header(request, name):
    """A header of a request the stub received. Header names are not case-sensitive,
    and newer OTLP exporters send them in lower case."""
    for key, value in request["headers"].items():
        if key.lower() == name.lower():
            return value
    return None


def value_of(any_value):
    return getattr(any_value, any_value.WhichOneof("value"))


def exported_spans(stub):
    spans = []
    for post in stub.posts:
        if post["path"] != "/v1/traces":
            continue
        request = ExportTraceServiceRequest()
        request.ParseFromString(post["body"])
        for resource_spans in request.resource_spans:
            for scope_spans in resource_spans.scope_spans:
                for span in scope_spans.spans:
                    spans.append((span.name, {item.key: value_of(item.value) for item in span.attributes}))
    return spans


def test_a_sample_agent_run_exports_the_exposures_over_otlp(stub, capsys):
    stub.post_replies = {"/chat/completions": CHAT_COMPLETION, "/v1/messages": ANTHROPIC_MESSAGE}
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(AGENT).replace("BASE", repr(stub.base))],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "TRACELOOP_METRICS_ENABLED": "false", "TRACELOOP_LOGGING_ENABLED": "false"},
    )
    assert done.returncode == 0, done.stderr

    # The rules were downloaded with the API key the SDK already has.
    assert stub.requests[0]["path"] == "/v1/rules?environment=production&schemaVersion=1"
    assert header(stub.requests[0], "Authorization") == "Bearer test-key"
    # The traces went out with the same key, as before.
    trace_posts = [post for post in stub.posts if post["path"] == "/v1/traces"]
    assert trace_posts and all(header(post, "Authorization") == "Bearer test-key" for post in trace_posts)

    spans = exported_spans(stub)
    names = [name for name, _ in spans]
    # Newer client libraries add spans of their own; these are the SDK's.
    assert {"anthropic.chat", "handle_turn.workflow", "moda.experiment.option", "openai.chat"} <= set(names)

    by_name = {}
    for name, attributes in spans:
        by_name.setdefault(name, []).append(attributes)

    # Exactly what the wire contract specifies, on spans from both provider
    # instrumentations: a string attribute holding a JSON array.
    config_exposure = {
        "key": "support-agent.config",
        "option": "candidate",
        "unit": "user",
        "unit_id": "user-1",
        "probability": 0.5,
        "rules_version": 412,
        "epoch": 1,
        "reason": "experiment",
        "context": {"plan": "pro"},
        "option_version": "51d7a3f0",
    }
    final_calls = [by_name["anthropic.chat"][-1], by_name["openai.chat"][-1]]
    for attributes in final_calls + by_name["handle_turn.workflow"]:
        assert isinstance(attributes["moda.exposures"], str)
        exposures = json.loads(attributes["moda.exposures"])
        assert exposures[0] == config_exposure
        agent = exposures[1]
        assert agent["key"] == "support-agent" and agent["reason"] == "experiment"
        assert agent["unit"] == "conversation" and agent["unit_id"] == "c_1"
        assert agent["option"] in ("v1", "v2", "v3") and agent["rules_version"] == 412 and agent["epoch"] == 14
        assert len(exposures) == 2
        assert attributes.get("moda.conversation_id", "c_1") == "c_1"

    # The model call made inside the chosen option carries the same decisions,
    # and the option's span names the option.
    (option_span,) = by_name["moda.experiment.option"]
    assert option_span["moda.experiment_key"] == "support-agent"
    assert option_span["moda.experiment_option"] == json.loads(option_span["moda.exposures"])[1]["option"]
    # The typed value chosen by the experiment is what the last call used.
    assert by_name["openai.chat"][-1]["gen_ai.request.model"] == "model-b"

    with capsys.disabled():
        if os.environ.get("MODA_SHOW_EXPORT"):
            print("\nSpans received at POST /v1/traces (OTLP/HTTP protobuf), decoded:")
            for name, attributes in spans:
                print(f"\n  span {name}")
                for key in sorted(attributes):
                    if key.startswith("moda."):
                        print(f"    {key} = {attributes[key]}")


IDENTITY_AGENT = '''
import asyncio
import socket
import moda
from traceloop.sdk.decorators import workflow
from opentelemetry import trace
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()
moda.init("test-key", endpoint=BASE, disable_batch=True, instruments=set(),
          experiments=True, rules_url=f"http://127.0.0.1:{port}/v1/rules", wait_for_rules=0.1)
if RULES is not None:
    moda.set_rules(RULES)
calls = []
@moda.option("support-agent", "v1")
async def control():
    await asyncio.sleep(0)
    calls.append("v1")
    return "v1"
@moda.option("support-agent", "v2")
async def candidate():
    await asyncio.sleep(0)
    calls.append("v2")
    return "v2"
@workflow(name="identity")
async def run(user, conversation):
    explicit = dict(user=user, conversation=conversation) if FORM == "context" else {}
    return await moda.experiment("support-agent", default=control,
        options=[control, candidate], **explicit).arun()
async def request(user, conversation):
    if FORM == "context":
        with moda.set_user_id(user), moda.set_conversation_id(conversation):
            result = await run(user, conversation)
        assert moda.user_id is None and moda.conversation_id is None
    else:
        moda.user_id = user
        moda.conversation_id = conversation
        result = await run(user, conversation)
        moda.user_id = None
        moda.conversation_id = None
    return result
async def main():
    if FORM == "context":
        results = await asyncio.gather(request("u1", "c1"), request("u2", "c2"))
    else:
        results = [await request("u1", "c1"), await request("u2", "c2")]
    assert results == calls == [EXPECTED, EXPECTED], (results, calls)
    assert moda.user_id is None and moda.conversation_id is None
    tracer = trace.get_tracer("identity-check")
    with tracer.start_as_current_span("after-request"):
        pass
    with moda.set_user_id("ambient-user"), moda.set_conversation_id("ambient-conversation"):
        with tracer.start_as_current_span("owned", attributes={
            "moda.user_id": "own-user", "moda.conversation_id": "own-conversation"
        }):
            pass
asyncio.run(main())
moda.flush()
'''


def test_workflow_option_identity_over_otlp(stub, example_rules):
    """Both setter forms, cold fallback and both arms, isolated across requests.

    Multiple exposure carriers are intentional: assert identity at the wire,
    not a guessed Health delta. Ingest owns decision deduplication.
    """
    for form in ("module", "context"):
        for arm in (None, "v1", "v2"):
            stub.posts.clear()
            rules = None
            if arm:
                rules = example_rules
                rules["experiments"]["support-agent"]["policy"]["split"] = [{"option": arm, "size": 10000}]
            code = (f"BASE={stub.base!r}\nFORM={form!r}\nRULES={rules!r}\nEXPECTED={arm or 'v1'!r}\n"
                    + IDENTITY_AGENT)
            done = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                env={**os.environ, "TRACELOOP_METRICS_ENABLED": "false", "TRACELOOP_LOGGING_ENABLED": "false"},
            )
            assert done.returncode == 0, (form, arm, done.stdout, done.stderr)
            spans = []
            for post in stub.posts:
                if post["path"] == "/v1/traces":
                    request = ExportTraceServiceRequest()
                    request.ParseFromString(post["body"])
                    spans.extend((s, {a.key: value_of(a.value) for a in s.attributes})
                                 for r in request.resource_spans for sc in r.scope_spans for s in sc.spans)
            roots = [(s, a) for s, a in spans if s.name == "identity.workflow"]
            options = [(s, a) for s, a in spans if s.name == "moda.experiment.option"]
            assert len(roots) == len(options) == 2
            assert {a["moda.conversation_id"] for _, a in roots} == {"c1", "c2"}
            for root, attrs in roots:
                conversation = attrs["moda.conversation_id"]
                assert attrs["moda.user_id"] == "u" + conversation[1:]
                [(option, child)] = [(s, a) for s, a in options if s.parent_span_id == root.span_id]
                assert option.trace_id == root.trace_id
                assert child["moda.conversation_id"] == conversation
                assert child["moda.user_id"] == attrs["moda.user_id"]
                exposures = json.loads(attrs["moda.exposures"])
                assert exposures == json.loads(child["moda.exposures"])
                assert len(exposures) == 1
                assert exposures[0]["option"] == (arm or "v1")
                assert exposures[0]["reason"] == ("experiment" if arm else "no_rules")
                if arm:
                    assert exposures[0]["unit_id"] == conversation
            [after] = [a for s, a in spans if s.name == "after-request"]
            assert not {"moda.conversation_id", "moda.user_id", "moda.exposures"} & after.keys()
            [owned] = [a for s, a in spans if s.name == "owned"]
            assert owned["moda.conversation_id"] == "own-conversation"
            assert owned["moda.user_id"] == "own-user"
