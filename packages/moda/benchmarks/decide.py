"""How long a decision takes.

    cd packages/moda
    uv run python benchmarks/decide.py

Every call uses a different unit ID, so nothing is flattered by a warm cache:
each decision hashes twice, checks targeting, builds the exposure and records
it. The rules are the wire contract's example document. No network is
involved; a decision never makes a request.
"""

import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import moda
from moda.experiments import _contract
from moda.experiments._runtime import runtime

RULES = json.loads(
    (Path(__file__).parent.parent / "tests" / "moda_experiments" / "vectors" / "rules.example.json").read_text()
)
N = 100_000
ROUNDS = 5
USERS = [f"user-{number}" for number in range(N)]
PRO = {"plan": "pro"}
FALLBACK = {"model": "model-a"}


@dataclass(frozen=True)
class AgentConfig:
    model: str
    temperature: float


def measure(label, call):
    """Median over ROUNDS of the mean time per call, in microseconds."""
    per_call = []
    for _ in range(ROUNDS):
        started = time.perf_counter()
        for user in USERS:
            call(user)
        per_call.append((time.perf_counter() - started) / N * 1e6)
    median = statistics.median(per_call)
    print(f"  {label:58} {median:6.2f} µs   {1e6 / median:>9,.0f} /s")
    return median


def main():
    runtime.configure(experiments=False, rules=RULES)
    config = moda.define_experiment(
        "support-agent.config",
        options={"control": AgentConfig("model-a", 0.2), "candidate": AgentConfig("model-b", 0.2)},
        default="control",
    )
    print(f"Python {platform.python_version()} on {platform.machine()}, {N:,} decisions x {ROUNDS} rounds, one thread")
    measure(
        "contract only: evaluate() with targeting",
        lambda user: _contract.evaluate(RULES, "support-agent.config", {"user": user, "attributes": PRO}),
    )
    measure("moda.decide, name only (no targeting)", lambda user: moda.decide("support-agent", conversation=user))
    headline = measure(
        "moda.decide, typed value, targeting, exposure logged",
        lambda user: moda.decide(
            "support-agent.config", user=user, attributes=PRO, default="control", default_value=FALLBACK
        ),
    )
    measure("define_experiment(...).decide, dataclass value", lambda user: config.decide(user=user, attributes=PRO))
    measure("moda.decide, experiment not in the rules", lambda user: moda.decide("not-there", user=user, default="a"))
    runtime.configure(experiments=False)
    measure("moda.decide, no rules at all (Moda unreachable)", lambda user: moda.decide("any", user=user, default="a"))
    print(f"\nA full decision takes about {headline:.0f} µs: {1e6 / headline:,.0f} decisions a second on one core.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
