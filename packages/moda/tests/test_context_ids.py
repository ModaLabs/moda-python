"""The conversation and user set in code are on every AI span Moda exports, and on nobody else's."""

import asyncio
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from queue import Queue
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import boto3
import moda
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry import trace
from opentelemetry.context import Context, attach, detach, get_current, get_value, set_value
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
from traceloop.sdk.decorators import agent as moda_agent
from traceloop.sdk.tracing.context_ids import add_context_ids
from traceloop.sdk.tracing.langchain_context import restore_context_after_runs
from traceloop.sdk.tracing.native_spans import RECORDED_CALL_KEY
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
        # The other names ingest reads a conversation from.
        ({"gen_ai.conversation.id": "remote"}, (None, None)),
        ({"gen_ai.conversation_id": "remote"}, (None, None)),
        ({"ai.telemetry.metadata.moda.conversation_id": "remote"}, (None, None)),
        ({"openclaw.sessionId": "remote"}, (None, None)),
        ({"openclaw.sessionKey": "remote"}, (None, None)),
        ({"gen_ai.conversation.id": "conv-alice"}, ("conv-alice", "alice")),
        # The OpenAI and Anthropic spans of the same context are in the conversation set in code too.
        ({"traceloop.association.properties.session_id": "session"}, ("conv-alice", "alice")),
    ],
)
def test_ids_on_the_span_win(exporter, own, expected):
    become("alice")
    record(attributes={**CHAT, **own})
    assert ids(exporter.get_finished_spans()[0]) == expected


@pytest.mark.parametrize("key", ["moda.conversation_id", "gen_ai.conversation.id", "openclaw.sessionId"])
def test_a_user_without_a_conversation_does_not_join_another_one(exporter, key):
    moda.user_id = "alice"
    record(attributes={**CHAT, key: "conv-bob"})
    record()
    assert [ids(s)[1] for s in exporter.get_finished_spans()] == [None, "alice"]


def test_http_and_sql_spans_inside_an_agent_stay_out_of_the_conversation(exporter):
    become("alice")

    @moda_agent(name="support")
    def agent() -> None:
        record("POST", {"http.method": "POST"})
        record("SELECT", {"db.system": "postgresql"})
        record("model")

    agent()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["POST"].attributes["gen_ai.agent.name"] == "support"
    assert {name: ids(s) for name, s in spans.items()} == {
        "POST": (None, None), "SELECT": (None, None), "model": ("conv-alice", "alice"),
        "support.agent": ("conv-alice", "alice")}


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


def two_backends(scope: str = "some.provider", **moda_options: Any) -> tuple:
    """Moda's processor, and then one of the app."""
    ours, theirs = InMemorySpanExporter(), InMemorySpanExporter()
    provider = TracerProvider(span_limits=moda_options.pop("span_limits", None))
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=ours, **moda_options))
    provider.add_span_processor(SimpleSpanProcessor(theirs))
    return provider.get_tracer(scope), ours, theirs


def test_another_backend_does_not_get_the_ids():
    tracer, ours, theirs = two_backends()
    become("alice")
    tracer.start_span("call", attributes=CHAT).end()
    assert ids(ours.get_finished_spans()[0]) == ("conv-alice", "alice")
    assert dict(theirs.get_finished_spans()[0].attributes) == CHAT


@pytest.mark.parametrize("replaces", [False, True])
def test_what_a_callback_redacts_is_redacted_for_another_backend_too(replaces):
    def redact(span: Any) -> None:
        if replaces:
            span._attributes = dict(span._attributes)
        span._attributes["prompt"] = "REDACTED"
        del span._attributes["secret"]
        span._attributes["redacted"] = True
        span._name = "redacted"

    tracer, ours, theirs = two_backends(before_end=redact)
    become("alice")
    tracer.start_span("call", attributes={**CHAT, "prompt": "hi", "secret": "x"}).end()
    expected = {**CHAT, "prompt": "REDACTED", "redacted": True}
    (our_span,), (their_span,) = ours.get_finished_spans(), theirs.get_finished_spans()
    assert (their_span.name, dict(their_span.attributes)) == ("redacted", expected)
    assert (our_span.name, ids(our_span)) == ("redacted", ("conv-alice", "alice"))


def test_a_callback_sees_every_attribute_of_a_full_span():
    def redact(span: Any) -> None:
        if "customer.email" in span._attributes:
            span._attributes["customer.email"] = "REDACTED"

    tracer, ours, theirs = two_backends(before_end=redact, span_limits=SpanLimits(max_span_attributes=3))
    become("alice")
    tracer.start_span("call", attributes={"customer.email": "a@example.com", "a": 1, **CHAT}).end()
    (our_span,), (their_span,) = ours.get_finished_spans(), theirs.get_finished_spans()
    assert dict(their_span.attributes) == {"customer.email": "REDACTED", "a": 1, **CHAT}
    assert (len(our_span.attributes), our_span.dropped_attributes, ids(our_span)) == (3, 2, ("conv-alice", "alice"))
    assert "a@example.com" not in our_span.attributes.values()


def test_the_limits_on_attributes_hold():
    limits = SpanLimits(max_span_attributes=2, max_span_attribute_length=4)
    tracer, ours, theirs = two_backends(span_limits=limits)
    become("alice")
    with tracer.start_as_current_span("call") as span:
        span.set_attributes({"a": "1", "b": "2", **CHAT})
    (our_span,), (their_span,) = ours.get_finished_spans(), theirs.get_finished_spans()
    assert dict(our_span.attributes) == {"moda.conversation_id": "conv", "moda.user_id": "alic"}
    assert (our_span.dropped_attributes, their_span.dropped_attributes) == (3, 1)


def test_a_processor_of_the_app_gets_spans_within_the_limits():
    """It may export while it handles the span."""
    seen = []

    class Snapshots(InMemorySpanExporter):
        def export(self, spans: Any) -> Any:
            seen.extend((dict(s.attributes), s.dropped_attributes) for s in spans)
            return super().export(spans)

    provider = TracerProvider(span_limits=SpanLimits(max_span_attributes=3))
    processor = SimpleSpanProcessor(Snapshots())
    add_context_ids(processor)
    provider.add_span_processor(processor)
    become("alice")
    provider.get_tracer("some.provider").start_span("call", attributes={"a": 1, "b": 2, **CHAT}).end()
    assert seen == [({**CHAT, "moda.conversation_id": "conv-alice", "moda.user_id": "alice"}, 2)]


def test_a_collected_response_does_not_get_the_collectors_ids(exporter):
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        TracedData, _capture_conversation_ids, set_data_attributes)

    moda.conversation_id = "conv"
    request = _capture_conversation_ids()  # no user
    moda.user_id = "collector"
    with trace.get_tracer("opentelemetry.instrumentation.openai.v1").start_as_current_span("openai.response") as span:
        set_data_attributes(TracedData.model_construct(
            start_time=0, response_id="resp", tools=None, instructions=None, usage=None, input="Hi",
            output_blocks={}, output_text="Hello.", response_model=None, request_model=None,
            request_reasoning_summary=None, request_reasoning_effort=None, response_reasoning_effort=None,
            request_service_tier=None, response_service_tier=None, conversation_ids=request,
        ), span)
    assert ids(exporter.get_finished_spans()[0]) == ("conv", None)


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


def test_bedrock_spans_without_attributes_carry_the_ids(exporter):
    """Bedrock's instrumentation fails before it sets any when metrics are off."""
    become("alice")
    trace.get_tracer("opentelemetry.instrumentation.bedrock").start_span("bedrock.converse").end()
    assert ids(exporter.get_finished_spans()[0]) == ("conv-alice", "alice")


def test_bedrock_embeddings_stay_out_of_the_conversation(exporter):
    client = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
    answer = json.dumps({"embedding": [0.1], "inputTextTokenCount": 1}).encode()
    become("alice")
    with Stubber(client) as stub:
        stub.add_response("invoke_model", {
            "body": StreamingBody(io.BytesIO(answer), len(answer)), "contentType": "application/json"})
        client.invoke_model(modelId="amazon.titan-embed-text-v2:0", body=json.dumps({"inputText": "hi"}))
    (span,) = exporter.get_finished_spans()
    assert (span.name, ids(span)) == ("bedrock.completion", (None, None))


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


def test_propagate_context_keeps_the_span_the_work_was_submitted_in(exporter):
    become("alice")
    work = moda.propagate_context(record)
    with ThreadPoolExecutor() as pool, trace.get_tracer("app").start_as_current_span("request") as request:
        pool.submit(work).result()
    call = exporter.get_finished_spans()[0]
    assert call.parent.span_id == request.get_span_context().span_id
    assert ids(call) == ("conv-alice", "alice")


def test_propagate_context_does_not_bring_back_a_finished_span(exporter):
    become("alice")
    with trace.get_tracer("app").start_as_current_span("request"):
        work = moda.propagate_context(record)
    with ThreadPoolExecutor() as pool:
        pool.submit(work).result()
    call = exporter.get_finished_spans()[-1]
    assert (call.parent, ids(call)) == (None, ("conv-alice", "alice"))


def test_work_that_waited_in_a_pool_stays_in_the_trace_it_was_submitted_in(exporter):
    """Also when the request has ended before the work starts."""
    become("alice")
    ended = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with trace.get_tracer("app").start_as_current_span("request") as request:
            pool.submit(ended.wait, 5)
            work = pool.submit(moda.propagate_context(record))
        ended.set()
        work.result()
    call = exporter.get_finished_spans()[-1]
    assert (call.name, call.parent.span_id) == ("call", request.get_span_context().span_id)


def test_propagate_context_in_a_thread_that_already_ran(exporter):
    """Such as the consumer of a queue. OpenTelemetry carried nothing about this request to it."""
    become("alice")
    work: Queue = Queue()
    consumer = threading.Thread(target=lambda: work.get(timeout=5)())
    consumer.start()
    with trace.get_tracer("app").start_as_current_span("request") as request:
        token = attach(set_value("tenant", "acme"))
        work.put(moda.propagate_context(lambda: record(str(get_value("tenant")))))
        consumer.join()
        detach(token)
    call = exporter.get_finished_spans()[0]
    assert (call.name, ids(call)) == ("acme", ("conv-alice", "alice"))
    assert call.parent.span_id == request.get_span_context().span_id


def test_propagate_context_carries_experiment_decisions():
    decisions = ContextVar("decisions", default=None)
    decisions.set("variant-b")
    with ThreadPoolExecutor() as pool:
        assert pool.submit(moda.propagate_context(decisions.get)).result() == "variant-b"


# LangChain, with its real instrumentation


class FakeModel(BaseChatModel):
    """Calls the weather tool once if it has tools. Can trace its request as Anthropic's SDK does."""

    tools: List[Any] = []
    native: List[str] = []  # the response ID of each request it sends
    returns: Optional[str] = None  # the response ID it reports
    fails: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.model_copy(update={"tools": list(tools)})

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        for response_id in self.native:
            with trace.get_tracer("com.anthropic.sdk.python").start_as_current_span("anthropic.messages.create") as s:
                s.set_attributes({"gen_ai.response.id": response_id, "gen_ai.usage.input_tokens": 11})
                record("POST", {"http.method": "POST"})
        if self.fails:
            raise RuntimeError("busy")
        usage = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
        calls = []
        if self.tools and messages[-1].type != "tool":
            calls = [{"name": "weather", "args": {"city": "Oslo"}, "id": "call_1"}]
        message = AIMessage(content="answer", tool_calls=calls, usage_metadata=usage)
        output = {"id": self.returns} if self.returns else None
        return ChatResult(generations=[ChatGeneration(message=message)], llm_output=output)

    def _combine_llm_outputs(self, llm_outputs: Any) -> Any:
        return {}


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


@pytest.mark.parametrize("way", ways_to_call())
def test_nothing_of_a_langchain_run_is_left_after_an_await(exporter, way):
    async def main() -> None:
        result = ways_to_call()[way]("q")
        if asyncio.iscoroutine(result):
            await result
        assert not any(get_current().values())  # the suppression flag of a chain stays, turned off
        exporter.clear()
        record("unrelated")

    asyncio.run(main())
    assert exporter.get_finished_spans()[0].parent is None


def test_nothing_of_a_failed_or_tagged_async_run_is_left(exporter):
    async def main() -> None:
        with pytest.raises(RuntimeError):
            await FakeModel(fails=True).ainvoke("q")
        assert not get_current()
        await FakeModel().ainvoke("q", {"metadata": {"session_id": "alice"}})
        await FakeModel().agenerate([[HumanMessage("1")], [HumanMessage("2")]])
        await weather.ainvoke({"city": "Oslo"})
        assert not get_current()

    asyncio.run(main())


def test_the_context_is_restored_once_however_often_it_is_set_up():
    from opentelemetry.instrumentation.langchain.callback_handler import TraceloopCallbackHandler

    patched = TraceloopCallbackHandler._create_span
    restore_context_after_runs()
    assert TraceloopCallbackHandler._create_span is patched


def test_a_langgraph_thread_does_not_split_a_run(exporter):
    """LangChain's instrumentation puts `thread_id` on the outer spans of a run only."""
    become("alice")
    agent = create_agent(FakeModel(), tools=[weather], checkpointer=InMemorySaver())
    agent.invoke({"messages": [HumanMessage("weather?")]}, {"configurable": {"thread_id": "thread-9"}})
    spans = exporter.get_finished_spans()
    assert "thread-9" in [s.attributes.get("gen_ai.conversation.id") for s in spans]
    assert {ids(s) for s in spans} == {("conv-alice", "alice")}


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


@pytest.mark.parametrize("returns", [None, "msg_1"])
def test_a_native_span_inside_a_langchain_call_is_not_sent(exporter, returns):
    FakeModel(native=["msg_1"], returns=returns).invoke("hi")
    post, call = exporter.get_finished_spans()
    assert (post.name, call.name) == ("POST", "FakeModel.chat")
    assert post.parent.span_id == call.context.span_id


@pytest.mark.parametrize("returns, sent", [("msg_2", ["msg_1"]), (None, ["msg_1", "msg_2"])])
def test_other_requests_of_a_langchain_model_are_sent(exporter, returns, sent):
    """A custom model can draft with one request and answer with another. LangChain records only what it returns."""
    become("alice")
    FakeModel(native=["msg_1", "msg_2"], returns=returns).invoke("hi")
    spans = exporter.get_finished_spans()
    native = [s for s in spans if s.name == "anthropic.messages.create"]
    assert [s.attributes["gen_ai.response.id"] for s in native] == sent
    assert {ids(s) for s in native} == {("conv-alice", "alice")}
    exported = {s.context.span_id for s in spans}
    assert all(s.parent.span_id in exported for s in spans if s.name == "POST")


def test_a_response_that_a_failed_langchain_call_got_is_sent(exporter):
    with pytest.raises(RuntimeError):
        FakeModel(native=["msg_1"], fails=True).invoke("hi")
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"POST", "anthropic.messages.create", "FakeModel.chat"}
    assert spans["POST"].parent.span_id == spans["anthropic.messages.create"].context.span_id


@pytest.mark.parametrize("action", ["force_flush", "shutdown"])
def test_a_flush_sends_the_native_spans_that_wait(action):
    """The framework's span may never end. If it does, the tokens still count once."""
    exporter = InMemorySpanExporter()
    exporter.shutdown = lambda: None  # so that it can still be read
    provider = TracerProvider()
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=exporter))
    usage = {"gen_ai.response.id": "msg_1", "gen_ai.usage.input_tokens": 11}
    tracer = provider.get_tracer("com.anthropic.sdk.python")
    with tracer.start_as_current_span("model", attributes=CHAT) as model:
        token = attach(set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
        with tracer.start_as_current_span("anthropic.messages.create", attributes=usage):
            tracer.start_span("POST").end()
            provider.force_flush()
            assert exporter.get_finished_spans() == ()  # its parent may still turn out to be a duplicate
        getattr(provider, action)()
        assert [s.name for s in exporter.get_finished_spans()] == ["POST", "anthropic.messages.create"]
        detach(token)
        model.set_attributes({**usage, "gen_ai.completion.0.content": "answer"})
    if action == "force_flush":
        last = exporter.get_finished_spans()[-1]
        assert dict(last.attributes) == {
            **CHAT, "gen_ai.response.id": "msg_1", "gen_ai.completion.0.content": "answer"}
        assert len(exporter.get_finished_spans()) == 3


@pytest.fixture
def anthropic_in_a_framework():
    """Starts a framework's model span and the native span inside it."""
    exporter = InMemorySpanExporter()
    exporter.shutdown = lambda: None  # so that it can still be read
    provider = TracerProvider()
    provider.add_span_processor(get_default_span_processor(disable_batch=True, exporter=exporter))
    tracer = provider.get_tracer("com.anthropic.sdk.python")
    with tracer.start_as_current_span("model", attributes=CHAT, end_on_exit=False) as model:
        token = attach(set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
        native = tracer.start_span("anthropic.messages.create")
        detach(token)
    return provider, exporter, model, native


def counts(exporter: Any) -> Dict[str, Dict[str, int]]:
    return {s.name: {k: v for k, v in s.attributes.items() if "usage" in k} for s in exporter.get_finished_spans()}


NATIVE_USAGE = {"gen_ai.usage.input_tokens": 11, "gen_ai.usage.reasoning.output_tokens": 3}


@pytest.mark.parametrize("order, expected", [
    ("native first", {"model": {
        "llm.usage.prompt_tokens": 11, "gen_ai.usage.output_tokens": 7, "llm.usage.total_tokens": 18,
        "gen_ai.usage.reasoning.output_tokens": 3}}),
    ("flushed", {"anthropic.messages.create": NATIVE_USAGE, "model": {"gen_ai.usage.output_tokens": 7}}),
    ("native last", {
        "model": {"llm.usage.prompt_tokens": 11, "gen_ai.usage.output_tokens": 7, "llm.usage.total_tokens": 18},
        "anthropic.messages.create": {"gen_ai.usage.reasoning.output_tokens": 3}}),
])
def test_every_token_count_is_sent_once(anthropic_in_a_framework, order, expected):
    provider, exporter, model, native = anthropic_in_a_framework
    native.set_attributes({"gen_ai.response.id": "msg_1", **NATIVE_USAGE})
    model.set_attributes({"gen_ai.response.id": "msg_1", "llm.usage.prompt_tokens": 11,
                          "gen_ai.usage.output_tokens": 7, "llm.usage.total_tokens": 18})
    if order == "native last":
        model.end()
        native.end()
    else:
        native.end()
        if order == "flushed":
            provider.force_flush()
        model.end()
    assert counts(exporter) == expected


def test_a_native_span_that_ends_last_and_adds_nothing_is_not_sent(anthropic_in_a_framework):
    _, exporter, model, native = anthropic_in_a_framework
    for span in (model, native):
        span.set_attributes({"gen_ai.response.id": "msg_1", "gen_ai.usage.input_tokens": 11})
        span.end()
    assert list(counts(exporter)) == ["model"]


def test_a_shutdown_sends_what_ended_inside_a_request_that_still_runs(anthropic_in_a_framework):
    provider, exporter, _, native = anthropic_in_a_framework
    with trace.use_span(native):
        provider.get_tracer("http").start_span("POST").end()
    provider.shutdown()
    (post,) = exporter.get_finished_spans()
    assert (post.name, post.parent.span_id) == ("POST", native.get_span_context().span_id)


def test_what_a_callback_redacts_inside_a_native_span_stays_redacted():
    """Moda's copy of such a span is copied once more, to get another parent."""
    def redact(span: Any) -> None:
        span._name = "redacted"

    tracer, ours, theirs = two_backends("com.anthropic.sdk.python", before_end=redact)
    become("alice")
    with tracer.start_as_current_span("model", attributes=CHAT) as model:
        call = SimpleNamespace(active=True, native_span=None, span=model)
        token = attach(set_value(RECORDED_CALL_KEY, call))
        with tracer.start_as_current_span("anthropic.messages.create"):
            tracer.start_span("inner", attributes=CHAT).end()
        detach(token)
    assert {s.name for s in ours.get_finished_spans()} == {"redacted"}
    assert theirs.get_finished_spans()[0].name == "redacted"


def test_a_native_span_outside_a_model_call_is_sent(exporter):
    become("alice")
    with trace.get_tracer("com.anthropic.sdk.python").start_as_current_span("anthropic.messages.create") as span:
        span.set_attribute("gen_ai.operation.name", "chat")
    assert [ids(s) for s in exporter.get_finished_spans()] == [("conv-alice", "alice")]
