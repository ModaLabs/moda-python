"""Experiments, end to end, with nothing to set up.

Runs offline: the rules come from a document in this file instead of Moda,
and the spans are printed instead of sent. With a real API key, drop `rules`,
`exporter` and `experiments=False` from `moda.init` and pass
`experiments=True`.

    cd packages/moda
    uv run python examples/experiments.py
"""

import json
from dataclasses import dataclass

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import moda
from traceloop.sdk.decorators import task

# What Moda would publish: who gets which option. Here, written by hand.
RULES = {
    "schemaVersion": 1,
    "version": 7,
    "experiments": {
        # 1. Name only: half of all users get "concise".
        "reply-style": {
            "status": "running", "unit": "user", "salt": "rs01", "decision": "local", "traffic": 10000,
            "options": [{"name": "detailed"}, {"name": "concise"}],
            "policy": {"kind": "weights", "epoch": 1, "split": [
                {"option": "detailed", "size": 5000}, {"option": "concise", "size": 5000}]},
        },
        # 2. Typed values: pro users only, split evenly.
        "support-agent.config": {
            "status": "running", "unit": "user", "salt": "cfg1", "decision": "local", "traffic": 10000,
            "targeting": [{"attribute": "plan", "op": "in", "values": ["pro"]}],
            "options": [{"name": "control"}, {"name": "candidate"}],
            "policy": {"kind": "weights", "epoch": 1, "split": [
                {"option": "control", "size": 5000}, {"option": "candidate", "size": 5000}]},
        },
        # 3. Wrapped functions: a 20% rollout of the new agent, by conversation.
        "support-agent": {
            "status": "running", "unit": "conversation", "salt": "agt1", "decision": "local", "traffic": 10000,
            "options": [{"name": "v1"}, {"name": "v2"}],
            "policy": {"kind": "weights", "epoch": 3, "split": [
                {"option": "v1", "size": 8000}, {"option": "v2", "size": 2000}]},
        },
    },
}

exporter = InMemorySpanExporter()
moda.init(app_name="experiments-example", exporter=exporter, disable_batch=True, experiments=False, rules=RULES)


@task(name="call_model")
def call_model(prompt: str) -> str:
    """Stands in for a model call. Any span the SDK creates would do."""
    return f"(model answer to: {prompt})"


# 2. Typed values, defined in code.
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


# 3. Wrapped functions.
@moda.option("support-agent", "v1")
def agent_v1(message: str) -> str:
    return call_model(f"[v1] {message}")


@moda.option("support-agent", "v2", description="Planner plus executor")
def agent_v2(message: str) -> str:
    plan = call_model(f"[v2 plan] {message}")
    return call_model(f"[v2 execute] {plan}")


def handle(user_id: str, conversation_id: str, plan: str, message: str) -> str:
    moda.user_id = user_id
    moda.conversation_id = conversation_id

    # 1. Name only: branch on the option's name.
    style = moda.decide("reply-style", default="detailed")

    # 2. Typed values: `.value` is an AgentConfig.
    config = support_config.decide(attributes={"plan": plan})

    # 3. Wrapped functions: only the chosen one runs.
    reply = moda.experiment("support-agent", default=agent_v1).run(message)

    print(f"{user_id} / {conversation_id} ({plan})")
    print(f"  reply-style          -> {style.option:9} ({style.reason})")
    print(f"  support-agent.config -> {config.value.model:9} ({config.reason})")
    print(f"  support-agent        -> {reply}")
    return reply


if __name__ == "__main__":
    handle("user-1", "conversation-1", "pro", "Where is my order?")
    handle("user-6", "conversation-2", "free", "Cancel my plan")
    handle("user-8", "conversation-6", "pro", "I was charged twice")
    moda.flush()

    print("\nWhat was sent to Moda (one line per span):")
    for span in exporter.get_finished_spans():
        exposures = json.loads(span.attributes["moda.exposures"])
        summary = ", ".join(f"{e['key']}={e.get('option')} ({e['reason']})" for e in exposures)
        print(f"  {span.name:24} moda.exposures: {summary}")

    print("\nThe attribute itself, on the last span:")
    print(" ", exporter.get_finished_spans()[-1].attributes["moda.exposures"])
