"""`moda.decide`, typed definitions, wrapped functions and the prompt form."""

import asyncio
import json
import copy
from dataclasses import dataclass
from typing import TypedDict

import pytest
from opentelemetry.trace import StatusCode

import moda
from moda.experiments import Decision, PromptDecision, registered_experiments
from moda.experiments._runtime import runtime


@pytest.fixture(autouse=True)
def rules(clean_experiments, example_rules):
    """Decide from the contract's example document, with no network."""
    runtime.configure(experiments=False, rules=example_rules)
    return example_rules


# In the example document, from the contract's vectors:
#   support-agent.config  user-1 (plan pro) -> candidate; user-3 is outside the 20% traffic
#   support-agent         split by conversation over v1, v2, v3, everyone in
#   support.triage        prompt versions v6 (90%) and v7 (10%)
#   checkout.tooling      paused


def conversation_for(option):
    """A conversation ID that the support-agent experiment gives `option`."""
    for number in range(1000):
        conversation = f"conversation-{number}"
        if moda.decide("support-agent", conversation=conversation).option == option:
            return conversation
    raise AssertionError(f"no conversation gets {option}")


# ------------------------------------------------------------ 1. name only


def test_name_only_returns_the_option_to_branch_on():
    decision = moda.decide("support-agent", conversation=conversation_for("v2"), default="v1")
    assert isinstance(decision, Decision)
    assert decision.option == "v2"
    assert decision.value is None  # an option that is only a name has no value
    assert decision.reason == "experiment"
    assert decision.probability == 0.25
    assert decision.rules_version == 412
    assert decision.epoch == 14
    assert decision.unit == "conversation"
    assert decision.option_version == "0be2d615"


def test_the_ids_default_to_what_the_sdk_already_carries():
    moda.user_id = "user-1"
    moda.conversation_id = conversation_for("v3")
    assert moda.decide("support-agent").option == "v3"
    by_user = moda.decide("support-agent.config", attributes={"plan": "pro"})
    assert (by_user.unit, by_user.unit_id, by_user.option) == ("user", "user-1", "candidate")

    # An ID passed to the call wins over the one in context.
    assert moda.decide("support-agent.config", user="user-3", attributes={"plan": "pro"}).reason == "traffic_miss"


def test_the_same_inputs_always_give_the_same_answer():
    first = moda.decide("support-agent", conversation="c-77", default="v1")
    assert all(moda.decide("support-agent", conversation="c-77", default="v1") == first for _ in range(20))


@pytest.mark.parametrize(
    "key, arguments, reason",
    [
        ("support-agent.config", {"user": "user-1", "attributes": {"plan": "free"}}, "targeting_miss"),
        ("support-agent.config", {"user": "user-3", "attributes": {"plan": "pro"}}, "traffic_miss"),
        ("support-agent.config", {"attributes": {"plan": "pro"}}, "missing_unit"),
        ("support-agent.config", {"conversation": "c-1", "attributes": {"plan": "pro"}}, "missing_unit"),
        ("checkout.tooling", {"organization": "org-1"}, "disabled"),
        ("no-such-experiment", {"user": "user-1"}, "default"),
    ],
)
def test_outside_the_experiment_the_default_in_code_applies(key, arguments, reason):
    fallback = {"model": "model-a"}
    decision = moda.decide(key, default="control", default_value=fallback, **arguments)
    assert decision.reason == reason
    assert decision.option == "control"
    assert decision.value is fallback
    assert decision.probability is None

    name_only = moda.decide(key, default="control", **arguments)
    assert (name_only.option, name_only.value, name_only.reason) == ("control", None, reason)


def test_with_no_rules_the_default_in_code_applies():
    runtime.configure(experiments=False)
    decision = moda.decide("support-agent", conversation="c-1", default="v1", default_value=0)
    assert (decision.reason, decision.option, decision.value) == ("no_rules", "v1", 0)
    assert decision.rules_version is None

    nothing = moda.decide("support-agent", conversation="c-1")
    assert (nothing.reason, nothing.option, nothing.value) == ("no_rules", None, None)


def test_the_default_name_and_the_default_value_are_separate():
    """`default` is always a name and `default_value` always a value: a string
    value that looks like a name is still a value, and is not reported as the option."""
    outside = {"user": "user-1", "attributes": {"plan": "free"}}
    value_only = moda.decide("support-agent.config", default_value="control", **outside)
    assert (value_only.option, value_only.value) == (None, "control")

    both = moda.decide("support-agent.config", default="legacy", default_value=None, **outside)
    assert (both.option, both.value) == ("legacy", None)  # the name need not be an option Moda knows


def test_a_default_that_is_not_an_option_name_is_ignored_with_one_warning(caplog):
    with caplog.at_level("WARNING", logger="moda.experiments"):
        first = moda.decide("checkout.tooling", organization="org-1", default="You are a helpful assistant.")
        moda.decide("checkout.tooling", organization="org-1", default="You are a helpful assistant.")
    assert (first.option, first.value, first.reason) == (None, None, "disabled")
    warnings = [record for record in caplog.records if "is not an option name" in record.getMessage()]
    assert len(warnings) == 1
    assert "default_value" in warnings[0].getMessage()


def test_an_override_forces_an_option_for_one_unit(rules):
    rules["experiments"]["support-agent"]["overrides"] = {"qa-conversation": "v3"}
    decision = moda.decide("support-agent", conversation="qa-conversation", default="v1")
    assert (decision.option, decision.reason, decision.probability) == ("v3", "override", None)


@pytest.mark.parametrize(
    "arguments",
    [
        {"user": object()},
        {"user": ["a"]},
        {"user": float("nan")},
        {"attributes": "not a mapping"},
        {"attributes": {1: 2, "plan": object()}},
        {"attributes": {"plan": float("inf")}},
        {"wait_for_rules": "soon"},
        {"default_value": object()},
    ],
)
def test_decide_never_raises(arguments):
    decision = moda.decide("support-agent.config", **{"default": "control", "default_value": 1, **arguments})
    assert decision.option == "control"
    assert decision.value is arguments.get("default_value", 1)
    assert decision.reason in ("missing_unit", "targeting_miss", "error")


def test_decide_does_not_raise_when_the_rules_are_garbage():
    runtime._static.document = {"schemaVersion": 1, "version": "x", "experiments": {"support-agent": "nonsense"}}
    assert moda.decide("support-agent", conversation="c-1", default="v1").reason == "error"
    runtime._static.document = {"schemaVersion": 1, "experiments": []}
    assert moda.decide("support-agent", conversation="c-1", default="v1").reason == "no_rules"
    runtime._static.document = "not a document"
    assert moda.decide("support-agent", conversation="c-1", default="v1").reason == "no_rules"


# ----------------------------------------------------------- 2. typed values


@dataclass(frozen=True)
class AgentConfig:
    model: str
    temperature: float


class AgentSettings(TypedDict):
    model: str
    temperature: float


def test_typed_values_defined_in_code_come_back_with_their_type():
    config = moda.define_experiment(
        "support-agent.config",
        options={"control": AgentConfig("model-a", 0.2), "candidate": AgentConfig("model-b", 0.2)},
        default="control",
    )

    inside = config.decide(user="user-1", attributes={"plan": "pro"})
    assert inside.value == AgentConfig("model-b", 0.2)
    assert (inside.option, inside.reason) == ("candidate", "experiment")

    outside = config.decide(user="user-1", attributes={"plan": "free"})
    assert outside.value == AgentConfig("model-a", 0.2)
    assert (outside.option, outside.reason) == ("control", "targeting_miss")


def test_typed_dicts_work_as_values_too():
    settings = moda.define_experiment(
        "support-agent.config",
        options={
            "control": AgentSettings(model="model-a", temperature=0.2),
            "candidate": AgentSettings(model="model-b", temperature=0.2),
        },
        default="control",
    )
    assert settings.decide(user="user-1", attributes={"plan": "pro"}).value["model"] == "model-b"


def test_an_option_the_code_does_not_have_gives_the_default_and_says_so():
    """A rolling deploy: the rules already name `candidate`, this process only has `control`."""
    old_deploy = moda.define_experiment(
        "support-agent.config", options={"control": AgentConfig("model-a", 0.2)}, default="control"
    )
    decision = old_deploy.decide(user="user-1", attributes={"plan": "pro"})
    assert decision.reason == "unknown_option"
    assert decision.option == "control"
    assert decision.value == AgentConfig("model-a", 0.2)
    assert decision.probability is None

    # `moda.decide` on the same key agrees: one answer wherever it is called.
    assert moda.decide("support-agent.config", user="user-1", attributes={"plan": "pro"}).reason == "unknown_option"


def test_a_definition_that_cannot_work_fails_where_it_is_written():
    with pytest.raises(ValueError, match="not one of the options"):
        moda.define_experiment("support-agent.config", options={"control": 1}, default="candidate")
    with pytest.raises(ValueError, match="not a valid option name"):
        moda.define_experiment("support-agent.config", options={"has space": 1}, default="has space")
    with pytest.raises(ValueError, match="not a valid experiment key"):
        moda.define_experiment("Support Agent", options={"control": 1}, default="control")


PRO_USER = {"user": "user-1", "attributes": {"plan": "pro"}}  # gets `candidate`


def test_values_edited_in_moda_take_the_shape_of_the_default_value():
    fallback = AgentConfig("model-a", 0.2)
    inside = moda.decide("support-agent.config", default="control", default_value=fallback, **PRO_USER)
    assert inside.value == AgentConfig("model-b", 0.2)
    assert inside.option == "candidate"

    outside = moda.decide(
        "support-agent.config", user="user-3", attributes={"plan": "pro"}, default="control", default_value=fallback
    )
    assert outside.value is fallback
    assert outside.option == "control"


def test_a_value_from_the_rules_with_extra_properties_still_fits(rules):
    options = rules["experiments"]["support-agent.config"]["options"]
    options[1]["value"]["added_later"] = True
    decision = moda.decide("support-agent.config", default_value=AgentConfig("model-a", 0.2), **PRO_USER)
    assert decision.value == AgentConfig("model-b", 0.2)


@pytest.mark.parametrize("bad_value", [{"model": "model-b"}, "model-b", None, 7])
def test_a_value_that_cannot_become_the_dataclass_is_not_served(rules, bad_value):
    rules["experiments"]["support-agent.config"]["options"][1]["value"] = bad_value
    fallback = AgentConfig("model-a", 0.2)
    decision = moda.decide("support-agent.config", default="control", default_value=fallback, **PRO_USER)
    assert decision.value is fallback
    assert decision.reason == "invalid_value"
    assert decision.option == "control" and decision.probability is None


@pytest.mark.parametrize(
    "fallback, in_rules, fits",
    [
        ({"model": "a"}, {"model": "b"}, True),
        ({"model": "a"}, ["b"], False),
        ([1, 2], [3], True),
        (0.2, 0.7, True),
        (3, 0.7, True),  # a number is a number
        (3, "0.7", False),
        (3, True, False),  # and a boolean is not
        (False, True, True),
        (False, 1, False),
        ("at length", "in one sentence", True),
        ("at length", {"style": "brief"}, False),
        ("at length", None, False),
        (None, {"anything": "goes"}, True),  # None asks for no particular kind
    ],
)
def test_the_value_has_the_kind_of_the_default_value(rules, fallback, in_rules, fits):
    rules["experiments"]["support-agent.config"]["options"][1]["value"] = in_rules
    decision = moda.decide("support-agent.config", default_value=fallback, **PRO_USER)
    if fits:
        assert (decision.value, decision.reason, decision.option) == (in_rules, "experiment", "candidate")
    else:
        assert (decision.value, decision.reason, decision.option) == (fallback, "invalid_value", None)
        assert decision.probability is None


def test_with_no_default_value_the_value_is_whatever_the_option_has():
    decision = moda.decide("support-agent.config", **PRO_USER)
    assert decision.value == {"model": "model-b", "temperature": 0.2}
    assert moda.decide("support-agent", conversation="c-1").value is None


def test_a_name_only_option_cannot_stand_in_for_a_value():
    decision = moda.decide("support-agent", conversation="c-1", default="v1", default_value={"model": "model-a"})
    assert decision.value == {"model": "model-a"}
    assert (decision.reason, decision.option) == ("invalid_value", "v1")


def test_changing_a_returned_value_does_not_change_the_rules(rules):
    before = copy.deepcopy(rules)
    value = moda.decide("support-agent.config", default_value={}, **PRO_USER).value
    value["model"] = "tampered"
    assert rules == before
    assert moda.decide("support-agent.config", default_value={}, **PRO_USER).value == {
        "model": "model-b",
        "temperature": 0.2,
    }


# ------------------------------------------------------ 3. wrapped functions


@pytest.fixture
def agents():
    calls = []

    @moda.option("support-agent", "v1")
    def agent_v1(message: str) -> str:
        calls.append("v1")
        return f"v1 says {message}"

    @moda.option("support-agent", "v2", description="Planner plus executor")
    def agent_v2(message: str) -> str:
        calls.append("v2")
        return f"v2 says {message}"

    @moda.option("support-agent", "v3")
    def agent_v3(message: str) -> str:
        calls.append("v3")
        raise RuntimeError("v3 is broken")

    return {"v1": agent_v1, "v2": agent_v2, "v3": agent_v3, "calls": calls}


def option_spans(exporter):
    return [span for span in exporter.get_finished_spans() if span.name == "moda.experiment.option"]


def test_only_the_chosen_function_runs_inside_a_span(agents, exporter):
    moda.conversation_id = conversation_for("v2")
    moda.user_id = "user-9"

    reply = moda.experiment("support-agent", default=agents["v1"]).run("hello")

    assert reply == "v2 says hello"
    assert agents["calls"] == ["v2"]
    (span,) = option_spans(exporter)
    assert span.attributes["moda.experiment_key"] == "support-agent"
    assert span.attributes["moda.experiment_option"] == "v2"
    assert span.attributes["moda.experiment_reason"] == "experiment"
    assert span.attributes["moda.conversation_id"] == moda.conversation_id
    assert span.attributes["moda.user_id"] == "user-9"
    assert "moda.experiment_fallback" not in span.attributes
    assert span.status.status_code == StatusCode.UNSET
    assert span.end_time >= span.start_time


def test_the_decorated_function_is_still_an_ordinary_function(agents, exporter):
    assert agents["v2"]("direct") == "v2 says direct"
    assert option_spans(exporter) == []


def test_the_default_runs_for_a_user_outside_the_experiment(rules, agents, exporter):
    rules["experiments"]["support-agent"]["traffic"] = 0
    assert moda.experiment("support-agent", default=agents["v1"], conversation="c-1").run("hi") == "v1 says hi"
    assert agents["calls"] == ["v1"]
    assert option_spans(exporter)[0].attributes["moda.experiment_reason"] == "traffic_miss"


def test_the_default_runs_when_there_are_no_rules(agents, exporter):
    runtime.configure(experiments=False)
    assert moda.experiment("support-agent", default="v1", conversation="c-1").run("hi") == "v1 says hi"
    span = option_spans(exporter)[0]
    assert span.attributes["moda.experiment_option"] == "v1"
    assert span.attributes["moda.experiment_reason"] == "no_rules"


def test_an_option_this_process_does_not_have_runs_the_default_as_unknown_option(agents, exporter):
    """The rules give this conversation v2, and this deploy was told only about v1."""
    runner = moda.experiment(
        "support-agent", default=agents["v1"], options=[agents["v1"]], conversation=conversation_for("v2")
    )
    assert runner.decide().reason == "unknown_option"
    assert runner.run("hi") == "v1 says hi"
    assert agents["calls"] == ["v1"]
    span = option_spans(exporter)[0]
    assert span.attributes["moda.experiment_option"] == "v1"
    assert span.attributes["moda.experiment_reason"] == "unknown_option"


def test_an_error_belongs_to_the_option_and_nothing_else_is_tried(agents, exporter):
    runner = moda.experiment("support-agent", default=agents["v1"], conversation=conversation_for("v3"))
    with pytest.raises(RuntimeError, match="v3 is broken"):
        runner.run("hi")

    assert agents["calls"] == ["v3"]  # no retry on another option
    (span,) = option_spans(exporter)
    assert span.attributes["moda.experiment_option"] == "v3"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert span.events[0].name == "exception"


def test_falling_back_to_the_default_on_error_is_opt_in(agents, exporter):
    runner = moda.experiment(
        "support-agent", default=agents["v1"], conversation=conversation_for("v3"), fallback_on_error=True
    )
    assert runner.run("hi") == "v1 says hi"
    assert agents["calls"] == ["v3", "v1"]

    failed, fallback = option_spans(exporter)
    assert failed.attributes["moda.experiment_option"] == "v3"
    assert failed.status.status_code == StatusCode.ERROR
    assert fallback.attributes["moda.experiment_option"] == "v1"
    assert fallback.attributes["moda.experiment_fallback"] is True
    assert fallback.status.status_code == StatusCode.UNSET


def test_an_error_in_the_default_is_never_retried(rules, agents):
    rules["experiments"]["support-agent"]["traffic"] = 0
    runner = moda.experiment("support-agent", default=agents["v3"], conversation="c-1", fallback_on_error=True)
    with pytest.raises(RuntimeError):
        runner.run("hi")
    assert agents["calls"] == ["v3"]


def test_a_default_that_was_never_registered_is_a_clear_error(agents):
    with pytest.raises(LookupError, match='@moda.option\\("support-agent", "v9"\\)'):
        moda.experiment("support-agent", default="v9", conversation="c-1").run("hi")

    def undecorated(message):
        return message

    with pytest.raises(LookupError, match="is not an option of 'support-agent'"):
        moda.experiment("support-agent", default="v1", options=[undecorated], conversation="c-1").run("hi")


def test_an_undecorated_default_function_works_and_has_no_name(rules, agents, exporter):
    rules["experiments"]["support-agent"]["traffic"] = 0

    def plain(message: str) -> str:
        return f"plain says {message}"

    runner = moda.experiment("support-agent", default=plain, conversation="c-1")
    assert runner.run("hi") == "plain says hi"
    assert runner.decide().option is None
    assert "moda.experiment_option" not in option_spans(exporter)[0].attributes


def test_spans_inside_the_option_are_children_of_its_span(agents, exporter):
    from traceloop.sdk.decorators import task

    @moda.option("support-agent", "v1")
    def agent_v1(message):
        @task(name="lookup")
        def lookup():
            return message

        return lookup()

    runtime.configure(experiments=False)
    moda.experiment("support-agent", default=agent_v1, conversation="c-1").run("hi")
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert spans["lookup.task"].parent.span_id == spans["moda.experiment.option"].context.span_id


@pytest.mark.asyncio
async def test_async_functions_are_awaited_inside_the_span(exporter):
    order = []

    @moda.option("support-agent", "v1")
    async def agent_v1(message: str) -> str:
        await asyncio.sleep(0.01)
        order.append("v1 finished")
        return f"v1 says {message}"

    @moda.option("support-agent", "v2")
    async def agent_v2(message: str) -> str:
        await asyncio.sleep(0.01)
        order.append("v2 finished")
        return f"v2 says {message}"

    @moda.option("support-agent", "v3")
    async def agent_v3(message: str) -> str:
        raise RuntimeError("v3 is broken")

    runner = moda.experiment("support-agent", default=agent_v1, conversation=conversation_for("v2"))
    assert await runner.arun("hello") == "v2 says hello"
    assert await runner.run("again") == "v2 says again"  # run returns the awaitable
    assert order == ["v2 finished", "v2 finished"]
    for span in option_spans(exporter):
        assert span.end_time - span.start_time >= 10_000_000  # the span covers the awaited work

    broken = moda.experiment("support-agent", default=agent_v1, conversation=conversation_for("v3"))
    with pytest.raises(RuntimeError):
        await broken.arun("hi")
    assert option_spans(exporter)[-1].status.status_code == StatusCode.ERROR

    rescued = moda.experiment(
        "support-agent", default=agent_v1, conversation=conversation_for("v3"), fallback_on_error=True
    )
    assert await rescued.arun("hi") == "v1 says hi"


@pytest.mark.asyncio
async def test_arun_waits_for_rules_without_blocking_the_loop(stub, exporter):
    @moda.option("support-agent", "v1")
    async def agent_v1() -> str:
        return "v1"

    @moda.option("support-agent", "v2")
    async def agent_v2() -> str:
        return "v2"

    @moda.option("support-agent", "v3")
    async def agent_v3() -> str:
        return "v3"

    stub.delay = 0.2
    runtime.configure(api_key="k", endpoint=stub.base, experiments=True)
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    ticker = asyncio.ensure_future(tick())
    runner = moda.experiment("support-agent", default=agent_v1, conversation="c-1", wait_for_rules=5)
    await runner.arun()
    ticker.cancel()
    assert ticks >= 5
    assert option_spans(exporter)[0].attributes["moda.experiment_reason"] == "experiment"


def test_code_definitions_are_listed_for_tooling(agents):
    moda.define_experiment("support-agent.config", options={"control": 1, "candidate": 2}, default="control")
    listed = registered_experiments()
    assert [(option.name, option.kind) for option in listed["support-agent"]] == [
        ("v1", "function"),
        ("v2", "function"),
        ("v3", "function"),
    ]
    assert listed["support-agent"][1].description == "Planner plus executor"
    assert [(option.name, option.value, option.is_default) for option in listed["support-agent.config"]] == [
        ("control", 1, True),
        ("candidate", 2, False),
    ]


# ------------------------------------------------------------ prompt versions

TRIAGE = {"pv_6f1d2c": "You triage support tickets.", "pv_a90b37": "You triage support tickets. Be brief."}


def user_for_prompt(option):
    for number in range(1000):
        user = f"user-{number}"
        if moda.prompt("support.triage", user=user).option == option:
            return user
    raise AssertionError(f"no user gets {option}")


def test_the_prompt_form_returns_the_version_to_use():
    chosen = moda.prompt("support.triage", user=user_for_prompt("v7"), default_value="pv_6f1d2c", versions=TRIAGE)
    assert isinstance(chosen, PromptDecision)
    assert chosen.version_id == "pv_a90b37"
    assert chosen.prompt_key == "support.triage"
    assert chosen.value == "You triage support tickets. Be brief."
    assert (chosen.option, chosen.reason, chosen.probability) == ("v7", "experiment", 0.1)


def test_the_prompt_form_falls_back_to_the_default_version(rules):
    rules["experiments"]["support.triage"]["status"] = "paused"
    chosen = moda.prompt("support.triage", user="user-1", default="v6", default_value="pv_6f1d2c", versions=TRIAGE)
    assert (chosen.version_id, chosen.reason, chosen.option) == ("pv_6f1d2c", "disabled", "v6")
    assert chosen.value == "You triage support tickets."

    bare = moda.prompt("support.triage", user="user-1")
    assert (bare.version_id, bare.value, bare.option) == (None, None, None)


def test_a_prompt_version_this_process_does_not_have_gives_the_default():
    only_v6 = {"pv_6f1d2c": TRIAGE["pv_6f1d2c"]}
    chosen = moda.prompt("support.triage", user=user_for_prompt("v7"), default_value="pv_6f1d2c", versions=only_v6)
    assert (chosen.version_id, chosen.reason) == ("pv_6f1d2c", "unknown_option")
    assert chosen.value == TRIAGE["pv_6f1d2c"]


def test_the_experiment_can_have_another_key_than_the_prompt(rules):
    rules["experiments"]["triage-rollout"] = rules["experiments"].pop("support.triage")
    chosen = moda.prompt("support.triage", experiment="triage-rollout", user=user_for_prompt_in("triage-rollout", "v7"))
    assert (chosen.key, chosen.prompt_key, chosen.version_id) == ("triage-rollout", "support.triage", "pv_a90b37")


def user_for_prompt_in(experiment, option):
    for number in range(1000):
        user = f"user-{number}"
        if moda.prompt("support.triage", experiment=experiment, user=user, stamp=False).option == option:
            return user
    raise AssertionError(f"no user gets {option}")


def test_an_option_that_is_not_a_prompt_version_is_not_served():
    chosen = moda.prompt("support-agent", conversation="c-1", default_value="pv_6f1d2c")
    assert (chosen.version_id, chosen.reason, chosen.option) == ("pv_6f1d2c", "invalid_value", None)


def test_a_default_the_split_chose_is_never_run_twice(rules, agents):
    """The reason is `experiment`, and the function is still the default:
    running it again would repeat whatever it did before it raised."""
    rules["experiments"]["support-agent"]["policy"]["split"] = [{"option": "v3", "size": 10000}]
    runtime.set_rules(rules)
    for default in (agents["v3"], "v3"):
        agents["calls"].clear()
        runner = moda.experiment("support-agent", default=default, conversation="c-1", fallback_on_error=True)
        assert runner.decide().reason == "experiment"
        with pytest.raises(RuntimeError):
            runner.run("hi")
        assert agents["calls"] == ["v3"]


@pytest.mark.asyncio
async def test_an_async_default_the_split_chose_is_never_run_twice(rules):
    calls = []

    @moda.option("support-agent", "v1")
    async def agent_v1() -> str:
        calls.append("v1")
        raise RuntimeError("v1 is broken")

    rules["experiments"]["support-agent"]["policy"]["split"] = [{"option": "v1", "size": 10000}]
    runtime.set_rules(rules)
    runner = moda.experiment("support-agent", default=agent_v1, conversation="c-1", fallback_on_error=True)
    with pytest.raises(RuntimeError):
        await runner.arun()
    assert calls == ["v1"]


def test_ids_given_to_the_runner_are_the_scope_of_the_run(agents, exporter):
    """With nothing set in context and no span open, the IDs passed to
    `experiment` still reach the option's span and the spans inside it."""
    from traceloop.sdk.decorators import task

    seen = {}

    @moda.option("support-agent", "v1")
    def agent_v1(message):
        @task(name="lookup")
        def lookup():
            seen["ids"] = (moda.conversation_id, moda.user_id)
            return message

        return lookup()

    runtime.configure(experiments=False)
    reply = moda.experiment("support-agent", default=agent_v1, conversation="c-9", user="u-9").run("hi")

    assert reply == "hi"
    assert seen["ids"] == ("c-9", "u-9")
    assert (moda.conversation_id, moda.user_id) == (None, None)  # restored afterwards
    spans = {span.name: span for span in exporter.get_finished_spans()}
    for name in ("moda.experiment.option", "lookup.task"):
        exposures = json.loads(spans[name].attributes["moda.exposures"])
        assert [exposure["key"] for exposure in exposures] == ["support-agent"], name
    assert spans["moda.experiment.option"].attributes["moda.conversation_id"] == "c-9"
    assert spans["moda.experiment.option"].attributes["moda.user_id"] == "u-9"


@pytest.mark.asyncio
async def test_ids_given_to_the_runner_are_the_scope_of_an_async_run(exporter):
    seen = []

    @moda.option("support-agent", "v1")
    async def agent_v1() -> str:
        await asyncio.sleep(0)
        seen.append((moda.conversation_id, moda.user_id))
        return "v1"

    runtime.configure(experiments=False)
    moda.conversation_id = "ambient"
    runner = moda.experiment("support-agent", default=agent_v1, conversation="c-9", user="u-9")
    assert await runner.arun() == "v1"
    assert await runner.run() == "v1"  # the awaitable `run` returns carries the scope too
    assert seen == [("c-9", "u-9"), ("c-9", "u-9")]
    assert (moda.conversation_id, moda.user_id) == ("ambient", None)
    for span in option_spans(exporter):
        assert span.attributes["moda.conversation_id"] == "c-9"
        assert json.loads(span.attributes["moda.exposures"])[0]["key"] == "support-agent"



def test_ids_given_to_the_runner_do_not_claim_a_span_that_is_already_open(exporter):
    """A handler for one conversation runs an experiment for another. The
    handler's span keeps its own identity and gets none of that decision."""
    from traceloop.sdk.decorators import workflow

    @moda.option("support-agent", "v1")
    def agent_v1() -> str:
        return "v1"

    runtime.configure(experiments=False)
    moda.conversation_id = "c_1"
    moda.user_id = "u_1"

    @workflow(name="handler")
    def handler():
        return moda.experiment("support-agent", default=agent_v1, conversation="c_2", user="u_2").run()

    assert handler() == "v1"
    assert (moda.conversation_id, moda.user_id) == ("c_1", "u_1")
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert "moda.exposures" not in spans["handler.workflow"].attributes
    option = spans["moda.experiment.option"]
    assert option.attributes["moda.conversation_id"] == "c_2"
    assert json.loads(option.attributes["moda.exposures"])[0]["key"] == "support-agent"


@pytest.mark.asyncio
async def test_async_runner_ids_do_not_claim_a_span_that_is_already_open(exporter):
    from traceloop.sdk.decorators import workflow

    @moda.option("support-agent", "v1")
    async def agent_v1() -> str:
        return "v1"

    runtime.configure(experiments=False)
    moda.conversation_id = "c_1"

    @workflow(name="handler")
    async def handler():
        return await moda.experiment("support-agent", default=agent_v1, conversation="c_2").arun()

    assert await handler() == "v1"
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert "moda.exposures" not in spans["handler.workflow"].attributes
    assert spans["moda.experiment.option"].attributes["moda.conversation_id"] == "c_2"


class _AsyncCallable:
    """An option that is an object with an async `__call__`."""

    def __init__(self, name, seen, fail=False):
        self.name, self.seen, self.fail = name, seen, fail

    async def __call__(self, message):
        await asyncio.sleep(0.01)
        self.seen.append((self.name, moda.conversation_id))
        if self.fail:
            raise RuntimeError(f"{self.name} is broken")
        return f"{self.name} says {message}"


def _returning_a_coroutine(name, seen, fail=False):
    """An option that is a plain function handing back a coroutine."""
    inner = _AsyncCallable(name, seen, fail)

    def wrapper(message):
        return inner(message)

    return wrapper


@pytest.mark.asyncio
@pytest.mark.parametrize("make", [_AsyncCallable, _returning_a_coroutine], ids=["callable instance", "wrapper"])
async def test_an_awaitable_an_option_returns_is_awaited_inside_its_scope_and_span(rules, exporter, make):
    seen = []
    v1 = moda.option("support-agent", "v1")(make("v1", seen))
    v2 = moda.option("support-agent", "v2")(make("v2", seen, fail=True))
    rules["experiments"]["support-agent"]["policy"]["split"] = [{"option": "v2", "size": 10000}]
    runtime.set_rules(rules)
    moda.conversation_id = "ambient"

    # The error is the option's: recorded on its span, which covers the awaited work.
    runner = moda.experiment("support-agent", default="v1", options=[v1, v2], conversation="c-9")
    with pytest.raises(RuntimeError, match="v2 is broken"):
        await runner.arun("hi")
    assert seen == [("v2", "c-9")]  # the runner's conversation, not the ambient one
    (span,) = option_spans(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert span.end_time - span.start_time >= 10_000_000
    assert moda.conversation_id == "ambient"

    # And fallback_on_error applies to it like to any other option.
    seen.clear()
    exporter.clear()
    rescued = moda.experiment(
        "support-agent", default="v1", options=[v1, v2], conversation="c-9", fallback_on_error=True
    )
    assert await rescued.arun("hi") == "v1 says hi"
    assert await rescued.run("again") == "v1 says again"
    assert seen == [("v2", "c-9"), ("v1", "c-9"), ("v2", "c-9"), ("v1", "c-9")]
    failed, fallback = option_spans(exporter)[:2]
    assert failed.status.status_code == StatusCode.ERROR
    assert fallback.attributes["moda.experiment_fallback"] is True
    assert fallback.attributes["moda.experiment_option"] == "v1"
    assert fallback.status.status_code == StatusCode.UNSET
    assert fallback.end_time - fallback.start_time >= 10_000_000


@pytest.mark.asyncio
async def test_spans_started_while_awaiting_a_returned_coroutine_are_children_of_the_option_span(exporter):
    from traceloop.sdk.decorators import task

    @task(name="lookup")
    async def lookup():
        return "found"

    def wrapper():
        return lookup()

    agent = moda.option("support-agent", "v1")(wrapper)
    runtime.configure(experiments=False)
    assert await moda.experiment("support-agent", default=agent, conversation="c-1").arun() == "found"
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert spans["lookup.task"].parent.span_id == spans["moda.experiment.option"].context.span_id
