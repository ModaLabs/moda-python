"""The conversation and user set in code are on every AI span Moda exports, and on nobody else's."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import boto3
import moda
import pytest
from botocore.stub import Stubber
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from opentelemetry import trace
from opentelemetry.context import Context, attach
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from traceloop.sdk.tracing.tracing import get_default_span_processor

USERS = ("alice", "bob", "carol")
CHAT = {"llm.request.type": "chat"}


@pytest.fixture(autouse=True)
def no_ids():
    moda.conversation_id = moda.user_id = None
    yield
    moda.conversation_id = moda.user_id = None
    attach(Context())


def become(user: Optional[str]) -> None:
    moda.conversation_id = f"conv-{user}" if user else None
    moda.user_id = user


def ids(span: Any) -> tuple:
    return span.attributes.get("moda.conversation_id"), span.attributes.get("moda.user_id")


def record(name: str = "call", attributes: Dict[str, Any] = CHAT) -> None:
    with trace.get_tracer("some.provider").start_as_current_span(name) as span:
        span.set_attributes(attributes)


# Which spans


@pytest.mark.parametrize(
    "attributes", [CHAT, {"gen_ai.system": "AWS"}, {"traceloop.span.kind": "tool"}, {"tool.name": "lookup"}]
)
def test_ai_spans_of_any_provider_carry_the_ids(exporter, attributes):
    become("alice")
    record(attributes=attributes)
    assert ids(exporter.get_finished_spans()[0]) == ("conv-alice", "alice")


@pytest.mark.parametrize(
    "attributes",
    [{}, {"http.method": "GET"}, {"db.system": "redis"}, {"llm.request.type": "embedding"},
     {"gen_ai.operation.name": "embeddings"}],
)
def test_other_spans_stay_out_of_the_conversation(exporter, attributes):
    become("alice")
    record(attributes=attributes)
    assert ids(exporter.get_finished_spans()[0]) == (None, None)


def test_no_ids_are_made_up(exporter):
    record()
    assert ids(exporter.get_finished_spans()[0]) == (None, None)


def test_the_ids_are_those_at_the_start_of_the_call(exporter):
    become("alice")
    span = trace.get_tracer("some.provider").start_span("stream")
    become("bob")
    span.set_attributes(CHAT)
    span.end()
    assert ids(exporter.get_finished_spans()[0]) == ("conv-alice", "alice")


@pytest.mark.parametrize(
    "own, expected",
    [
        ({"moda.conversation_id": "conv-alice"}, ("conv-alice", "alice")),
        ({"moda.user_id": "alice"}, ("conv-alice", "alice")),
        # Somebody else's call, such as a background response that this request collects.
        ({"moda.conversation_id": "conv-bob"}, ("conv-bob", None)),
        ({"moda.user_id": "bob"}, (None, "bob")),
        ({"moda.conversation_id": "conv-bob", "moda.user_id": "bob"}, ("conv-bob", "bob")),
    ],
)
def test_ids_on_the_span_win(exporter, own, expected):
    become("alice")
    record(attributes={**CHAT, **own})
    assert ids(exporter.get_finished_spans()[0]) == expected


def test_ids_survive_the_limit_on_attributes(exporter):
    """OpenTelemetry keeps the last 128 attributes, and a long conversation has more."""
    become("alice")
    record(attributes={**{f"gen_ai.prompt.{i}.content": "hi" for i in range(200)}, **CHAT})
    assert ids(exporter.get_finished_spans()[0]) == ("conv-alice", "alice")


def test_a_postprocess_callback_can_redact_the_ids():
    def redact(span: Any) -> None:
        span._attributes["moda.user_id"] = "REDACTED"

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=exporter, before_end=redact))
    become("alice")
    with provider.get_tracer("some.provider").start_as_current_span("call") as span:
        span.set_attributes(CHAT)
    assert ids(exporter.get_finished_spans()[0]) == ("conv-alice", "REDACTED")


def test_custom_processors_get_the_ids(exporter_with_custom_span_processor):
    become("alice")
    record()
    assert ids(exporter_with_custom_span_processor.get_finished_spans()[0]) == ("conv-alice", "alice")


def test_bedrock_calls_carry_the_ids(exporter):
    client = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
    answer = {"output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}}, "stopReason": "end_turn",
              "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
    question = [{"role": "user", "content": [{"text": "hello"}]}]
    with Stubber(client) as stub:
        for user in USERS:
            stub.add_response("converse", answer)
            become(user)
            client.converse(modelId="anthropic.claude-3-haiku-20240307-v1:0", messages=question)
    assert [ids(s) for s in exporter.get_finished_spans()] == [(f"conv-{u}", u) for u in USERS]


def test_a_vapi_call_keeps_its_own_ids(exporter):
    become("alice")  # whoever handles the webhook
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
    ]
    call = {"id": "call_1", "customer": {"number": "+1"}, "artifact": {"messages": messages}}
    moda.process_vapi_end_of_call_report({"type": "end-of-call-report", "call": call})
    spans = exporter.get_finished_spans()
    assert {"vapi.call", "vapi.turn.0", "vapi.tool.lookup"} <= {s.name for s in spans}
    assert {ids(s) for s in spans} == {("call_1", "+1")}


# Threads and tasks


def test_concurrent_threads_do_not_share_ids(exporter):
    barrier = threading.Barrier(len(USERS))

    def request(user: str) -> None:
        become(user)
        barrier.wait(timeout=5)  # every thread has set its IDs by now
        record(user)

    with ThreadPoolExecutor(len(USERS)) as pool:
        list(pool.map(request, USERS))
    assert {s.name: ids(s) for s in exporter.get_finished_spans()} == {u: (f"conv-{u}", u) for u in USERS}
    assert (moda.conversation_id, moda.user_id) == (None, None)


def test_concurrent_tasks_do_not_share_ids(exporter):
    async def request(user: str) -> None:
        become(user)
        await asyncio.sleep(0.01)
        record(user)
        await asyncio.to_thread(record, f"{user}-thread")

    async def main() -> None:
        await asyncio.gather(*map(request, USERS))

    asyncio.run(main())
    found = {s.name: ids(s) for s in exporter.get_finished_spans()}
    assert found == {name: (f"conv-{u}", u) for u in USERS for name in (u, f"{u}-thread")}


def test_a_new_thread_needs_propagate_context(exporter):
    become("alice")
    for target in (lambda: record("bare"), moda.propagate_context(lambda: record("wrapped"))):
        thread = threading.Thread(target=target)
        thread.start()
        thread.join()
    bare, wrapped = exporter.get_finished_spans()
    assert ids(bare) == (None, None)
    assert ids(wrapped) == ("conv-alice", "alice")


def test_propagate_context_in_a_pool(exporter):
    barrier = threading.Barrier(2)

    def work(name: str) -> str:
        barrier.wait(timeout=5)  # both run at once
        record(name)
        become("somebody else")  # stays in this call
        return name

    become("alice")
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(moda.propagate_context(work), ["1", "2", "3", "4"])) == ["1", "2", "3", "4"]
        assert pool.submit(moda.get_user_id).result() is None
    assert [ids(s) for s in exporter.get_finished_spans()] == [("conv-alice", "alice")] * 4
    assert moda.user_id == "alice"


# LangChain, with its real instrumentation


class FakeModel(BaseChatModel):
    """Calls the weather tool once if it has tools. Can trace its request as Anthropic's SDK does."""

    tools: List[Any] = []
    native: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.model_copy(update={"tools": list(tools)})

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self.native:
            with trace.get_tracer("com.anthropic.sdk.python").start_as_current_span("anthropic.messages.create") as s:
                s.set_attributes({"gen_ai.usage.input_tokens": 11, "gen_ai.usage.output_tokens": 7})
        usage = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
        calls = []
        if self.tools and messages[-1].type != "tool":
            calls = [{"name": "weather", "args": {"city": "Oslo"}, "id": "call_1"}]
        message = AIMessage(content="answer", tool_calls=calls, usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=message)])


@tool
def weather(city: str) -> str:
    """Weather for a city."""
    return f"sunny in {city}"


def model_spans(exporter: Any) -> List[Any]:
    return [s for s in exporter.get_finished_spans() if "llm.request.type" in s.attributes]


def test_langchain_users_in_a_row_have_their_own_conversations(exporter):
    for user in USERS:
        with moda.set_conversation_id(f"conv-{user}"), moda.set_user_id(user):
            FakeModel().invoke(f"question of {user}")
    spans = exporter.get_finished_spans()
    assert [ids(s) for s in spans] == [(f"conv-{u}", u) for u in USERS]
    assert len({s.context.trace_id for s in spans}) == 3


def ways_to_call() -> Dict[str, Any]:
    chain = ChatPromptTemplate.from_messages([("user", "{q}")]) | FakeModel()

    async def drain(stream: Any) -> None:
        async for _ in stream:
            pass

    return {
        "invoke": lambda q: FakeModel().invoke(q),
        "chain": lambda q: chain.invoke({"q": q}),
        "stream": lambda q: list(chain.stream({"q": q})),
        "generate": lambda q: FakeModel().generate([[HumanMessage(q)], [HumanMessage(q)]]),
        "ainvoke": lambda q: FakeModel().ainvoke(q),
        "chain.ainvoke": lambda q: chain.ainvoke({"q": q}),
        "astream": lambda q: drain(FakeModel().astream(q)),
        "agent": lambda q: create_agent(FakeModel(), tools=[weather]).ainvoke({"messages": [HumanMessage(q)]}),
    }


@pytest.mark.parametrize("way", ways_to_call())
def test_langchain_runs_without_ids_are_not_merged(exporter, way):
    """Without IDs a run's trace is its conversation, so the next run must not join it."""

    async def main() -> None:
        for user in USERS:
            result = ways_to_call()[way](user)
            if asyncio.iscoroutine(result):
                await result
        # A graph starts its own span, outside LangChain's callbacks.
        await create_agent(FakeModel(), tools=[weather]).ainvoke({"messages": [HumanMessage("last")]})

    asyncio.run(main())
    prompts: Dict[int, set] = {}
    for span in model_spans(exporter):
        asked = next(v for k, v in span.attributes.items() if k.endswith(".content") and v in (*USERS, "last"))
        prompts.setdefault(span.context.trace_id, set()).add(asked)
    assert sorted(map(sorted, prompts.values())) == [["alice"], ["bob"], ["carol"], ["last"]]


def test_langchain_metadata_ends_with_its_run(exporter):
    chain = ChatPromptTemplate.from_messages([("user", "{q}")]) | FakeModel()
    for run in (lambda c: FakeModel().invoke("q", c), lambda c: chain.invoke({"q": "q"}, c)):
        exporter.clear()
        run({"metadata": {"session_id": "session-alice"}})
        run({})
        sessions = [s.attributes.get("traceloop.association.properties.session_id") for s in model_spans(exporter)]
        assert sessions == ["session-alice", None]


def test_a_langchain_run_leaves_the_apps_own_span_current(exporter):
    with trace.get_tracer("app").start_as_current_span("request") as request:
        FakeModel().invoke("one")
        assert trace.get_current_span() is request
        FakeModel().invoke("two")
    assert [s.parent.span_id for s in model_spans(exporter)] == [request.get_span_context().span_id] * 2


def test_an_agent_with_tools_is_one_conversation(exporter):
    become("alice")
    create_agent(FakeModel(), tools=[weather]).invoke({"messages": [HumanMessage("weather in Oslo?")]})
    spans = exporter.get_finished_spans()
    assert {ids(s) for s in spans} == {("conv-alice", "alice")}
    assert "execute_tool weather" in [s.name for s in spans]
    # Two model calls, each with its tokens once.
    assert [s.attributes["gen_ai.usage.input_tokens"] for s in spans if "gen_ai.usage.input_tokens" in s.attributes] \
        == [11, 11]


def test_langchain_batch_keeps_the_ids(exporter):
    become("alice")
    chain = ChatPromptTemplate.from_messages([("user", "{q}")]) | FakeModel()
    chain.batch([{"q": "1"}, {"q": "2"}])
    asyncio.run(chain.abatch([{"q": "3"}, {"q": "4"}]))
    assert [ids(s) for s in model_spans(exporter)] == [("conv-alice", "alice")] * 4


def test_a_native_span_inside_a_langchain_call_is_not_sent(exporter):
    FakeModel(native=True).invoke("hi")
    assert [s.name for s in exporter.get_finished_spans()] == ["FakeModel.chat"]


def test_a_native_span_outside_a_model_call_is_sent(exporter):
    become("alice")
    with trace.get_tracer("com.anthropic.sdk.python").start_as_current_span("anthropic.messages.create") as span:
        span.set_attribute("gen_ai.operation.name", "chat")
    assert [ids(s) for s in exporter.get_finished_spans()] == [("conv-alice", "alice")]
