"""Downloading and refreshing the rules, against a stub rules server.

What is being protected: Moda being unreachable, slow or wrong must never
change what the customer's code does beyond serving the last good rules, and
then the default written in code.
"""

import asyncio
import copy
import json
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from unittest.mock import MagicMock

import pytest

import moda
from moda.experiments import get_rules, refresh_rules, set_rules, wait_for_rules, wait_for_rules_async
from moda.experiments._rules import RulesClient, load_document, rules_url_for
from moda.experiments._runtime import runtime

from .conftest import wait_until

KEY = "support-agent"  # split by conversation, everyone in traffic


def newer(document, version):
    """The same rules, republished: `v1` now gets everything."""
    document = copy.deepcopy(document)
    document["version"] = version
    experiment = document["experiments"][KEY]
    experiment["policy"] = {"kind": "weights", "epoch": 15, "split": [{"option": "v1", "size": 10000}]}
    return document


@pytest.fixture
def quick_retries(monkeypatch):
    """Retry after a failure at once, so a test does not sit out the backoff.
    The backoff itself is checked in `test_failures_back_off`."""
    monkeypatch.setattr(RulesClient, "_delay", lambda self, *, skipped=False: 0.03)
    monkeypatch.setattr(RulesClient, "_backoff", lambda self, ok: 0.03)


def client_for(stub, **options):
    options.setdefault("refresh_interval", 0.03)
    return RulesClient(stub.url, {"Authorization": "Bearer test-key"}, **options)


# ------------------------------------------------------------ the first fetch


def test_downloads_the_rules_with_the_api_key_and_the_schema_it_reads(stub, example_rules):
    client = client_for(stub)
    client.start()
    assert client.wait(5) is True
    assert client.document == example_rules

    request = stub.requests[0]
    assert request["path"] == "/v1/rules?environment=production&schemaVersion=1"
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert request["headers"]["Accept"] == "application/json"
    # Moda's ingest sits behind Cloudflare, which refuses Python's default
    # "Python-urllib" agent with a 403 before the endpoint sees the request.
    assert request["headers"]["User-Agent"].startswith("moda-ai-python")
    assert "If-None-Match" not in request["headers"]
    client.stop()


def test_start_does_not_wait_for_a_slow_server(stub):
    stub.delay = 0.5
    client = client_for(stub)

    started = time.monotonic()
    client.start()
    assert client.document is None
    assert client.wait(0.05) is False
    assert time.monotonic() - started < 0.3

    assert client.wait(5) is True  # and the rules arrive when the server answers
    client.stop()


def test_the_rules_url_comes_from_the_traces_endpoint():
    assert rules_url_for("https://moda-ingest.modas.workers.dev/v1/traces") == "https://moda-ingest.modas.workers.dev/v1/rules"
    assert rules_url_for("https://ingest.example.com/") == "https://ingest.example.com/v1/rules"
    assert rules_url_for("http://localhost:8787/prefix/v1/traces") == "http://localhost:8787/prefix/v1/rules"
    assert rules_url_for("grpc://collector:4317") is None
    assert rules_url_for("collector:4317") is None
    assert rules_url_for(None) is None


# ------------------------------------------------------------------- refresh


def test_refreshes_with_a_conditional_request_and_swaps_in_a_new_version(stub, example_rules):
    client = client_for(stub)
    client.start()
    assert client.wait(5)
    first = client.document

    # Unchanged: the server answers 304 and the very same document stays.
    wait_until(lambda: len(stub.requests) >= 3)
    assert stub.requests[1]["headers"]["If-None-Match"] == '"v412"'
    assert client.document is first

    # Republished: the next refresh swaps it in.
    stub.document = newer(example_rules, 413)
    wait_until(lambda: client.document["version"] == 413)
    wait_until(lambda: stub.requests[-1]["headers"].get("If-None-Match") == '"v413"')
    client.stop()


def test_without_an_etag_every_refresh_downloads_the_document_again(stub, example_rules):
    stub.send_etag = False
    client = client_for(stub)
    client.start()
    assert client.wait(5)
    stub.document = newer(example_rules, 413)
    wait_until(lambda: client.document["version"] == 413)
    assert all("If-None-Match" not in request["headers"] for request in stub.requests)
    client.stop()


def test_fetch_once_never_refreshes(stub):
    client = client_for(stub, refresh_interval=None)
    client.start()
    assert client.wait(5)
    time.sleep(0.15)
    assert len(stub.requests) == 1
    client.stop()


def test_stop_ends_the_refreshing_and_keeps_the_document(stub, example_rules):
    client = client_for(stub)
    client.start()
    assert client.wait(5)
    client.stop()
    time.sleep(0.1)
    seen = len(stub.requests)
    time.sleep(0.15)
    assert len(stub.requests) == seen
    assert client.document == example_rules


# ------------------------------------------------------------------- failure


@pytest.mark.parametrize(
    "break_it",
    [
        pytest.param(lambda stub: setattr(stub, "status", 500), id="server error"),
        pytest.param(lambda stub: setattr(stub, "status", 401), id="key rejected"),
        pytest.param(lambda stub: setattr(stub, "status", 404), id="no such route"),
        pytest.param(lambda stub: setattr(stub, "status", 429), id="rate limited"),
        pytest.param(lambda stub: setattr(stub, "status", 503), id="unavailable"),
        pytest.param(lambda stub: setattr(stub, "body", b"<html>bad gateway</html>"), id="not JSON"),
        pytest.param(lambda stub: setattr(stub, "body", b'["not", "a", "document"]'), id="not an object"),
        pytest.param(lambda stub: setattr(stub, "body", b'{"schemaVersion": 1, "version": 9}'), id="no experiments"),
        pytest.param(
            lambda stub: setattr(stub, "body", b'{"schemaVersion": 2, "version": 9, "experiments": {}}'),
            id="a schema this SDK does not read",
        ),
        pytest.param(lambda stub: setattr(stub, "body", b""), id="empty body"),
        pytest.param(lambda stub: setattr(stub, "redirect_to", "http://127.0.0.1:9/elsewhere"), id="redirect"),
    ],
)
def test_a_bad_answer_keeps_the_last_good_rules(stub, example_rules, break_it, quick_retries):
    client = client_for(stub)
    client.start()
    assert client.wait(5)

    break_it(stub)
    seen = len(stub.requests)
    wait_until(lambda: len(stub.requests) >= seen + 2)
    assert client.document == example_rules

    # And when Moda is well again, the next version is picked up.
    stub.status, stub.body, stub.redirect_to = 200, None, None
    stub.document = newer(example_rules, 413)
    wait_until(lambda: client.document["version"] == 413)
    client.stop()


@pytest.mark.parametrize("status", [500, 401])
def test_a_bad_first_answer_means_no_rules_and_nothing_raised(stub, status):
    stub.status = status
    client = client_for(stub)
    client.start()
    assert client.wait(5) is False
    assert client.document is None
    client.stop()


def test_offline_means_no_rules_and_nothing_raised(caplog):
    client = RulesClient("http://127.0.0.1:9/v1/rules", {"Authorization": "Bearer k"}, refresh_interval=0.03)
    with caplog.at_level(logging.DEBUG, logger="moda.experiments"):
        client.start()
        assert client.wait(5) is False
    assert client.document is None
    assert client.refresh() is False
    # Said once at warning level, not on every attempt.
    assert len([record for record in caplog.records if record.levelno == logging.WARNING]) == 1
    client.stop()


def test_offline_with_a_snapshot_uses_the_snapshot(example_rules):
    client = RulesClient("http://127.0.0.1:9/v1/rules", {}, refresh_interval=0.03, initial=example_rules)
    client.start()
    assert client.wait(0.01) is True  # no waiting when there is something to decide with
    assert client.document == example_rules
    client.stop()


def test_a_redirect_is_not_followed_with_the_api_key(stub):
    elsewhere = type(stub)()
    try:
        stub.redirect_to = elsewhere.url
        client = client_for(stub)
        client.start()
        assert client.wait(5) is False
        assert elsewhere.requests == []
        client.stop()
    finally:
        elsewhere.close()


def test_a_rules_url_that_is_not_http_is_not_fetched(tmp_path):
    secret = tmp_path / "rules.json"
    secret.write_text("{}")
    client = RulesClient(secret.as_uri(), {})
    client.start()
    assert client.url is None
    assert client.wait(0.05) is False


def test_failures_back_off(stub):
    client = client_for(stub, refresh_interval=30)
    delays = []
    for failures in (1, 2, 3, 4, 20):
        client._failures = failures
        delays.append(client._delay())
    assert 30 <= delays[0] <= 33  # at least the last interval
    assert 60 <= delays[1] <= 66
    assert 120 <= delays[2] <= 132
    assert 300 <= delays[4] <= 330  # capped at five minutes
    client._failures = 0
    assert 30 <= client._delay() <= 33  # never earlier than the interval


@pytest.mark.parametrize(
    "status, retry_after, at_least",
    [
        (503, "30", 30),
        (429, "120", 120),
        (503, None, 10),  # the last interval, here max-age=10
        (401, None, 300),
        (404, None, 300),  # this deployment has no rules endpoint yet
        (500, "soon", 10),
        (429, "999999", 3600),
    ],
)
def test_after_an_error_the_sdk_waits_as_the_endpoint_asks(
    stub, example_rules, status, retry_after, at_least, monkeypatch
):
    from moda.experiments import _rules
    now = [100.0]
    monkeypatch.setattr(_rules.time, "monotonic", lambda: now[0])
    stub.cache_control = "max-age=10"
    client = client_for(stub)
    assert client.refresh() is True

    stub.status, stub.retry_after = status, retry_after
    assert client.refresh() is False
    assert at_least <= client._delay() <= at_least * 1.1
    assert client.document == example_rules  # and the rules held stay in use throughout

    stub.status = 200
    assert client.refresh() is False  # explicit refresh also respects the deadline
    now[0] += at_least
    assert client.refresh() is True
    assert 10 <= client._delay() <= 11


# ------------------------------------------------------ rules passed in directly


def test_rules_can_be_a_dict_a_json_string_or_a_file(example_rules, tmp_path):
    assert load_document(example_rules) == example_rules
    assert load_document(json.dumps(example_rules)) == example_rules
    path = tmp_path / "moda-rules.json"
    path.write_text(json.dumps(example_rules), encoding="utf-8")
    assert load_document(path) == example_rules
    assert load_document(str(path)) == example_rules


@pytest.mark.parametrize(
    "garbage", ["/no/such/file.json", "{not json", {"schemaVersion": 2, "experiments": {}}, 42, []]
)
def test_rules_that_cannot_be_read_are_ignored_not_raised(garbage, caplog):
    with caplog.at_level(logging.WARNING, logger="moda.experiments"):
        assert load_document(garbage) is None
    assert "ignoring" in caplog.text


def test_set_rules_is_what_decide_uses(example_rules):
    runtime.configure(experiments=False)
    assert moda.decide(KEY, conversation="c-1", default="v1").reason == "no_rules"
    set_rules(example_rules)
    assert moda.decide(KEY, conversation="c-1", default="v1").reason == "experiment"
    assert get_rules() == example_rules
    set_rules(None)
    assert moda.decide(KEY, conversation="c-1", default="v1").reason == "no_rules"


# ----------------------------------------------- how moda.init starts the client


def configure(stub, **options):
    options.setdefault("rules_refresh_interval", 0.03)
    runtime.configure(api_key="test-key", endpoint=f"{stub.base}/v1/traces", **options)


def test_nothing_is_downloaded_until_experiments_are_used(stub):
    """Additive: a process that never touches experiments makes no request."""
    configure(stub)
    time.sleep(0.15)
    assert stub.requests == []

    # The first decision starts the download and, not waiting, uses the default.
    first = moda.decide(KEY, conversation="c-1", default="v1")
    assert first.reason in ("no_rules", "experiment")
    wait_until(lambda: moda.decide(KEY, conversation="c-1", default="v1").reason == "experiment")
    assert stub.requests[0]["headers"]["Authorization"] == "Bearer test-key"


def test_experiments_true_downloads_at_init_without_blocking(stub):
    stub.delay = 0.3
    started = time.monotonic()
    configure(stub, experiments=True)
    assert time.monotonic() - started < 0.2
    wait_until(lambda: len(stub.requests) == 1)
    assert wait_for_rules(5) is True


def test_defining_an_experiment_in_code_starts_the_download(stub):
    moda.define_experiment("support-agent", options={"v1": 1, "v2": 2, "v3": 3}, default="v1")  # before init
    configure(stub)
    wait_until(lambda: len(stub.requests) >= 1)

    runtime.reset()
    stub.requests.clear()
    configure(stub)
    time.sleep(0.05)
    assert stub.requests == []

    @moda.option("support-agent", "v2")  # after init
    def agent_v2():
        return "v2"

    wait_until(lambda: len(stub.requests) >= 1)


def test_experiments_false_never_downloads(stub, example_rules):
    configure(stub, experiments=False, rules=example_rules)
    assert moda.decide(KEY, conversation="c-1", default="v1", wait_for_rules=0.1).reason == "experiment"
    assert wait_for_rules(0.1) is True
    assert refresh_rules() is False
    time.sleep(0.1)
    assert stub.requests == []


def test_init_blocks_only_when_asked(stub):
    stub.delay = 0.2
    started = time.monotonic()
    configure(stub, wait_for_rules=5)
    assert time.monotonic() - started >= 0.2
    assert moda.decide(KEY, conversation="c-1", default="v1").reason == "experiment"


def test_init_gives_up_waiting_after_the_time_asked(stub):
    stub.delay = 1.0
    started = time.monotonic()
    configure(stub, wait_for_rules=0.1)
    assert time.monotonic() - started < 0.6
    assert moda.decide(KEY, conversation="c-1", default="v1").reason == "no_rules"


def test_a_snapshot_is_used_until_the_download_arrives(stub, example_rules):
    stub.delay = 0.2
    stub.document = newer(example_rules, 500)
    configure(stub, experiments=True, rules=example_rules)
    assert moda.decide(KEY, conversation="c-1", default="v1").rules_version == 412
    wait_until(lambda: moda.decide(KEY, conversation="c-1", default="v1").rules_version == 500)


def test_no_api_key_means_no_download_and_the_defaults(stub):
    runtime.configure(api_key=None, endpoint=f"{stub.base}/v1/traces", experiments=True)
    assert moda.decide(KEY, conversation="c-1", default="v1", wait_for_rules=0.1).reason == "no_rules"
    assert stub.requests == []


def test_custom_headers_and_a_custom_rules_url_are_used(stub):
    runtime.configure(headers={"X-Tenant": "acme"}, rules_url=f"{stub.base}/custom/rules?env=staging", experiments=True)
    assert wait_for_rules(5)
    assert stub.requests[0]["path"] == "/custom/rules?env=staging&environment=production&schemaVersion=1"
    assert stub.requests[0]["headers"]["X-Tenant"] == "acme"


def test_the_rules_url_can_come_from_the_environment(stub, monkeypatch):
    monkeypatch.setenv("MODA_RULES_URL", f"{stub.base}/from-env")
    runtime.configure(api_key="test-key", endpoint="grpc://collector:4317", experiments=True)
    assert wait_for_rules(5)
    assert stub.requests[0]["path"] == "/from-env?environment=production&schemaVersion=1"


# ------------------------------------------------- short-lived processes


def test_a_call_can_wait_for_the_first_rules_or_take_the_default(stub):
    stub.delay = 0.2
    configure(stub, experiments=True, rules_refresh_interval=None)

    quick = moda.decide(KEY, conversation="c-1", default="v1")
    assert quick.reason == "no_rules" and quick.option == "v1"

    patient = moda.decide(KEY, conversation="c-1", default="v1", wait_for_rules=5)
    assert patient.reason == "experiment"

    time.sleep(0.1)
    assert len(stub.requests) == 1  # fetched once, never refreshed


def test_waiting_gives_up_and_uses_the_default_when_moda_is_slow(stub):
    stub.delay = 1.0
    configure(stub, experiments=True)
    started = time.monotonic()
    decision = moda.decide(KEY, conversation="c-1", default="v1", wait_for_rules=0.1)
    assert time.monotonic() - started < 0.6
    assert decision.reason == "no_rules" and decision.option == "v1"


def test_refresh_rules_waits_for_a_fresh_download(stub, example_rules):
    configure(stub, experiments=True, rules_refresh_interval=None)
    assert wait_for_rules(5)
    stub.document = newer(example_rules, 413)
    assert refresh_rules() is True
    assert get_rules()["version"] == 413


# --------------------------------------------------- threads, asyncio, forks


def test_many_threads_decide_while_the_rules_change(stub, example_rules):
    configure(stub, experiments=True, rules_refresh_interval=0.01)
    assert wait_for_rules(5)
    versions = {412: example_rules, 413: newer(example_rules, 413)}
    errors, seen = [], set()
    stop = threading.Event()

    def decide_forever(number):
        try:
            while not stop.is_set():
                decision = moda.decide(KEY, conversation=f"conversation-{number}", default="v1")
                seen.add(decision.rules_version)
                if decision.reason != "experiment":
                    errors.append(f"unexpected reason {decision.reason}")
                elif decision.rules_version == 413 and decision.option != "v1":
                    errors.append("a decision mixed two versions of the rules")
        except Exception as error:  # pragma: no cover
            errors.append(repr(error))

    threads = [threading.Thread(target=decide_forever, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for flip in range(20):
        stub.document = versions[412 + flip % 2]
        time.sleep(0.02)
    stub.document = versions[413]
    wait_until(lambda: get_rules()["version"] == 413)
    time.sleep(0.02)
    stop.set()
    for thread in threads:
        thread.join(5)

    assert errors == []
    assert seen == {412, 413}


@pytest.mark.asyncio
async def test_asyncio_waiting_for_rules_does_not_block_the_event_loop(stub):
    stub.delay = 0.3
    configure(stub, experiments=True)
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    ticker = asyncio.ensure_future(tick())
    assert await wait_for_rules_async(5) is True
    ticker.cancel()
    assert ticks >= 10  # the loop kept running during the 0.3 s wait
    assert moda.decide(KEY, conversation="c-1", default="v1").reason == "experiment"


@pytest.mark.asyncio
async def test_asyncio_waiting_gives_up_after_the_timeout(stub):
    stub.delay = 1.0
    configure(stub, experiments=True)
    started = time.monotonic()
    assert await wait_for_rules_async(0.1) is False
    assert time.monotonic() - started < 0.6


@pytest.mark.asyncio
async def test_many_asyncio_tasks_decide_at_once(stub):
    configure(stub, experiments=True)
    assert await wait_for_rules_async(5)

    async def one(number):
        await asyncio.sleep(0)
        return moda.decide(KEY, conversation=f"conversation-{number}", default="v1")

    decisions = await asyncio.gather(*(one(number) for number in range(200)))
    assert {decision.reason for decision in decisions} == {"experiment"}
    assert {decision.option for decision in decisions} == {"v1", "v2", "v3"}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_worker_keeps_the_rules_and_refreshes_on_its_own(stub, example_rules):
    """gunicorn and celery fork after init. Threads do not survive a fork."""
    configure(stub, experiments=True)
    assert wait_for_rules(5)

    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # the worker
        result = {}
        try:
            os.close(read_end)
            result["inherited"] = moda.decide(KEY, conversation="c-1", default="v1").rules_version
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and get_rules()["version"] != 413:
                time.sleep(0.01)
            result["refreshed"] = get_rules()["version"]
        except BaseException as error:  # pragma: no cover
            result["error"] = repr(error)
        finally:
            os.write(write_end, json.dumps(result).encode())
            os._exit(0)

    os.close(write_end)
    time.sleep(0.1)
    stub.document = newer(example_rules, 413)  # published after the fork
    with os.fdopen(read_end) as pipe:
        result = json.loads(pipe.read())
    os.waitpid(pid, 0)
    assert result == {"inherited": 412, "refreshed": 413}


# ------------------------------------------------------- interpreter shutdown


def run_script(source, **env):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "TRACELOOP_METRICS_ENABLED": "false", "TRACELOOP_LOGGING_ENABLED": "false", **env},
    )


def test_exiting_while_a_download_is_in_flight_is_quick_and_quiet(stub):
    """A script that ends while Moda is still answering must not hang or print a traceback."""
    stub.delay = 5
    started = time.monotonic()
    done = run_script(
        """
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        moda.init("test-key", endpoint=RULES_BASE, exporter=InMemorySpanExporter(), experiments=True)
        import time; time.sleep(0.5)  # the request is now waiting on the server
        print(moda.decide("support-agent", conversation="c-1", default="v1").reason)
        """.replace("RULES_BASE", repr(stub.base)),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "no_rules"
    assert "Traceback" not in done.stderr and "Exception" not in done.stderr
    assert time.monotonic() - started < 4.5  # did not wait out the 5 s answer
    assert len(stub.requests) == 1


def test_moda_init_downloads_with_the_key_and_endpoint_it_was_given(stub):
    """End to end through `moda.init`, in a fresh interpreter: the key passed
    to init wins over the environment, and the decision lands on the span."""
    done = run_script(
        """
        import json
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk.decorators import workflow

        exporter = InMemorySpanExporter()
        moda.init("key-from-init", endpoint=RULES_BASE, exporter=exporter, disable_batch=True, wait_for_rules=10)
        moda.conversation_id = "c-1"

        @workflow(name="turn")
        def turn():
            return moda.decide("support-agent", default="v1").option

        option = turn()
        moda.flush()
        span = exporter.get_finished_spans()[0]
        print(json.dumps({"option": option, "exposures": json.loads(span.attributes["moda.exposures"])}))
        """.replace("RULES_BASE", repr(stub.base)),
        MODA_API_KEY="key-from-environment",
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert stub.requests[0]["headers"]["Authorization"] == "Bearer key-from-init"
    assert stub.requests[0]["path"] == "/v1/rules?environment=production&schemaVersion=1"
    assert result["exposures"] == [
        {
            "key": "support-agent",
            "option": result["option"],
            "unit": "conversation",
            "unit_id": "c-1",
            "probability": result["exposures"][0]["probability"],
            "rules_version": 412,
            "epoch": 14,
            "reason": "experiment",
            "option_version": result["exposures"][0]["option_version"],
        }
    ]


def test_moda_init_alone_makes_no_rules_request(stub):
    """Additive: initialising the SDK without using experiments calls nothing new."""
    done = run_script(
        """
        import time
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        moda.init("test-key", endpoint=RULES_BASE, exporter=InMemorySpanExporter())
        time.sleep(0.3)
        """.replace("RULES_BASE", repr(stub.base)),
    )
    assert done.returncode == 0, done.stderr
    assert stub.requests == []


# ------------------------------------------------ the endpoint as specified
#
# `GET /v1/rules?environment=<env>&schemaVersion=1` on the ingest origin, with
# the ingest API key (wire contract, section 6).


def test_polls_as_often_as_the_answer_says(stub):
    """`Cache-Control: max-age` sets the wait, on a 200 and on a 304; the
    configured interval is only for an answer that does not say."""
    stub.cache_control = "public, max-age=300"
    client = client_for(stub, refresh_interval=0.03)
    assert client.refresh() is True
    assert 300 <= client._delay() <= 330

    stub.cache_control = "max-age=30"
    assert client.refresh() is True  # a 304
    assert stub.requests[-1]["headers"]["If-None-Match"] == '"v412"'
    assert 30 <= client._delay() <= 33

    stub.cache_control = None  # the answer does not say: the configured interval
    assert client.refresh() is True
    assert client._delay() < 1


@pytest.mark.parametrize(
    "header, seconds",
    [
        ("max-age=0", 10),  # never less than ten seconds
        ("max-age=3", 10),
        ("max-age=999999", 3600),
        ("max-age=soon", None),
        ("no-store", None),
        ("", None),
    ],
)
def test_a_strange_max_age_cannot_make_the_sdk_spin_or_stall(stub, header, seconds):
    stub.cache_control = header or None
    client = client_for(stub, refresh_interval=30)
    assert client.refresh() is True
    low, high = (seconds, seconds * 1.1) if seconds else (30, 33)
    assert low <= client._delay() <= high


def test_a_good_answer_replaces_the_rules_even_with_a_lower_version(stub, example_rules):
    """The server decides what is current: versions are not compared."""
    stub.document = newer(example_rules, 500)
    client = client_for(stub)
    assert client.refresh() is True
    stub.document = newer(example_rules, 7)  # a rollback, or another store
    assert client.refresh() is True
    assert client.document["version"] == 7


def test_a_tenant_with_no_experiments_gets_an_empty_document_not_an_error(stub):
    stub.document = {"schemaVersion": 1, "version": 0, "experiments": {}}
    configure(stub, experiments=True)
    assert wait_for_rules(5) is True
    decision = moda.decide(KEY, conversation="c-1", default="v1")
    assert (decision.reason, decision.option, decision.rules_version) == ("default", "v1", 0)


def test_the_environment_sent_is_the_one_the_traces_carry(stub):
    runtime.configure(api_key="k", endpoint=stub.base, experiments=True, environment="staging")
    assert wait_for_rules(5)
    assert stub.requests[0]["path"] == "/v1/rules?environment=staging&schemaVersion=1"


def test_moda_init_takes_the_environment_from_where_the_traces_get_it(stub):
    script = """
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk.decorators import workflow

        exporter = InMemorySpanExporter()
        moda.init("test-key", endpoint=RULES_BASE, exporter=exporter, disable_batch=True, wait_for_rules=10, ARGUMENT)

        @workflow(name="turn")
        def turn():
            pass

        turn()
        print(exporter.get_finished_spans()[0].resource.attributes.get("deployment.environment"))
        """.replace("RULES_BASE", repr(stub.base))

    def run(argument, **env):
        stub.requests.clear()
        done = run_script(script.replace("ARGUMENT", argument), **env)
        assert done.returncode == 0, done.stderr
        return stub.requests[0]["path"], done.stdout.strip().splitlines()[-1]

    assert run('environment="staging"') == ("/v1/rules?environment=staging&schemaVersion=1", "staging")
    assert run('resource_attributes={"deployment.environment": "canary"}') == (
        "/v1/rules?environment=canary&schemaVersion=1",
        "canary",
    )
    assert run("experiments=True", OTEL_RESOURCE_ATTRIBUTES="team=a,deployment.environment=qa") == (
        "/v1/rules?environment=qa&schemaVersion=1",
        "qa",
    )
    # Nothing said: the rules are production's, and the traces are as before.
    assert run("experiments=True") == ("/v1/rules?environment=production&schemaVersion=1", "None")


def test_moda_init_called_directly_takes_the_environment_from_the_traces_too(stub):
    """`Moda.init` (the class, not `moda.init`) is a supported way in. The
    rules it downloads are those of the environment its traces carry."""
    script = """
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk import Moda
        from traceloop.sdk.decorators import workflow

        exporter = InMemorySpanExporter()
        Moda.init(api_key="test-key", api_endpoint=RULES_BASE, exporter=exporter, disable_batch=True ARGUMENT)

        @workflow(name="turn")
        def turn():
            return moda.decide("support-agent", conversation="c-1", default="v1", wait_for_rules=10).reason

        print(turn())
        print(exporter.get_finished_spans()[0].resource.attributes.get("deployment.environment"))
        """.replace("RULES_BASE", repr(stub.base))

    def run(argument, **env):
        stub.requests.clear()
        done = run_script(script.replace("ARGUMENT", argument), **env)
        assert done.returncode == 0, done.stderr
        reason, environment = done.stdout.strip().splitlines()[-2:]
        assert reason == "experiment"
        return stub.requests[0]["path"], environment

    assert run(', resource_attributes={"deployment.environment": "staging"}') == (
        "/v1/rules?environment=staging&schemaVersion=1",
        "staging",
    )
    assert run("", OTEL_RESOURCE_ATTRIBUTES="team=a,deployment.environment=qa") == (
        "/v1/rules?environment=qa&schemaVersion=1",
        "qa",
    )
    assert run("") == ("/v1/rules?environment=production&schemaVersion=1", "None")



@pytest.mark.parametrize("entry", ["moda.init", "Moda.init"])
def test_a_percent_encoded_environment_is_decoded_once_like_the_spans(stub, entry):
    """OTEL_RESOURCE_ATTRIBUTES values are percent-encoded. OpenTelemetry
    decodes them for the span resource, so the rules request names the same
    environment, not the encoded text encoded again."""
    call = (
        'moda.init("test-key", endpoint=RULES_BASE, exporter=exporter, disable_batch=True)'
        if entry == "moda.init"
        else 'Moda.init(api_key="test-key", api_endpoint=RULES_BASE, exporter=exporter, disable_batch=True)'
    )
    script = """
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk import Moda
        from traceloop.sdk.decorators import workflow

        exporter = InMemorySpanExporter()
        CALL

        @workflow(name="turn")
        def turn():
            moda.decide("support-agent", conversation="c-1", default="v1", wait_for_rules=10)

        turn()
        print(exporter.get_finished_spans()[0].resource.attributes.get("deployment.environment"))
        """.replace("CALL", call).replace("RULES_BASE", repr(stub.base))

    def run(value):
        stub.requests.clear()
        done = run_script(script, OTEL_RESOURCE_ATTRIBUTES=f"team=a,deployment.environment={value}")
        assert done.returncode == 0, done.stderr
        return stub.requests[0]["path"], done.stdout.strip().splitlines()[-1]

    assert run("staging%2Dblue") == ("/v1/rules?environment=staging-blue&schemaVersion=1", "staging-blue")
    assert run("blue%20green") == ("/v1/rules?environment=blue+green&schemaVersion=1", "blue green")


DIRECT = "Moda.init(api_key=KEY, api_endpoint=BASE, {}, **exporting)"
MODULE = "moda.init(KEY, endpoint=BASE, {}, **exporting)"
STAGING = 'resource_attributes={"deployment.environment": "staging"}'
PRODUCTION = 'resource_attributes={"deployment.environment": "production"}'


@pytest.mark.parametrize("decide_between", [False, True], ids=["decides after", "decides before and after"])
@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param(DIRECT.format(STAGING), DIRECT.format(PRODUCTION), id="Moda.init twice"),
        pytest.param(DIRECT.format(STAGING), MODULE.format("debug=False"), id="Moda.init then moda.init"),
        pytest.param(MODULE.format(STAGING), MODULE.format(PRODUCTION), id="moda.init twice"),
        pytest.param(MODULE.format(STAGING), MODULE.format('environment="production"'), id="another environment"),
    ],
)
def test_a_second_init_cannot_move_the_rules_away_from_the_spans(stub, first, second, decide_between):
    """The tracer's resource is built at the first init, so spans keep that
    environment whatever a later init says. The rules follow the spans:
    every request, before and after the second init, is for their environment."""
    script = """
        import moda
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk import Moda
        from traceloop.sdk.decorators import workflow

        exporter = InMemorySpanExporter()
        exporting = dict(exporter=exporter, disable_batch=True)

        @workflow(name="turn")
        def turn():
            return moda.decide("support-agent", conversation="c-1", default="v1", wait_for_rules=10).reason

        FIRST
        BETWEEN
        SECOND
        spans = exporter.get_finished_spans()
        environments = {span.resource.attributes.get("deployment.environment") for span in spans}
        print("RESULT", turn(), sorted(environments))
        """
    for name, text in (
        ("FIRST", first),
        ("BETWEEN", "turn()" if decide_between else "pass"),
        ("SECOND", second),
        ("KEY", '"test-key"'),
        ("BASE", repr(stub.base)),
    ):
        script = script.replace(name, text)

    done = run_script(script)
    assert done.returncode == 0, done.stderr
    expected = "RESULT experiment ['staging']" if decide_between else "RESULT experiment []"
    assert expected in done.stdout.splitlines()
    assert stub.requests
    assert {request["path"] for request in stub.requests} == {"/v1/rules?environment=staging&schemaVersion=1"}


@pytest.mark.parametrize("entry", ["moda.init", "Moda.init"])
@pytest.mark.parametrize("host_environment", ["staging", None])
def test_rules_follow_a_preexisting_tracer_provider(stub, entry, host_environment):
    call = (
        'moda.init("test-key", endpoint=RULES_BASE, environment="production", **exporting)'
        if entry == "moda.init"
        else 'Moda.init(api_key="test-key", api_endpoint=RULES_BASE, '
        'resource_attributes={"deployment.environment": "production"}, **exporting)'
    )
    script = """
        import moda
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from traceloop.sdk import Moda
        from traceloop.sdk.decorators import workflow

        attributes = HOST_ATTRIBUTES
        trace.set_tracer_provider(TracerProvider(resource=Resource(attributes)))
        exporter = InMemorySpanExporter()
        exporting = dict(exporter=exporter, disable_batch=True)
        CALL

        @workflow(name="turn")
        def turn():
            return moda.decide("support-agent", conversation="c-1", default="v1", wait_for_rules=10).reason

        print(turn())
        print(exporter.get_finished_spans()[0].resource.attributes.get("deployment.environment"))
        """.replace("CALL", call).replace("RULES_BASE", repr(stub.base)).replace(
            "HOST_ATTRIBUTES", repr({"deployment.environment": host_environment} if host_environment else {})
        )
    done = run_script(script)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-2:] == ["experiment", str(host_environment)]
    expected = host_environment or "production"
    assert stub.requests
    assert {request["path"] for request in stub.requests} == {
        f"/v1/rules?environment={expected}&schemaVersion=1"
    }


# Deterministic overlapping requests; no live API or timing-dependent sleeps.
@pytest.mark.parametrize("answer", [200, 304, "http304"])
def test_a_late_answer_cannot_change_a_replaced_entry(monkeypatch, answer):
    from email.message import Message
    from urllib.error import HTTPError
    from moda.experiments import _rules

    client = RulesClient("https://rules.example/v1/rules")
    entered, release = threading.Event(), threading.Event()

    class Response:
        status = 304 if answer in (304, "http304") else 200
        headers = {"ETag": '"v11"', "Cache-Control": "max-age=300"}

        def __enter__(self):
            entered.set()
            assert release.wait(5)
            if answer == "http304":
                headers = Message()
                headers["Cache-Control"] = "max-age=300"
                raise HTTPError(client.url, 304, "unchanged", headers, None)
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            return b'{"schemaVersion":1,"version":11,"experiments":{}}'

    class Opener:
        def open(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(_rules, "_opener", lambda transport: Opener())
    thread = threading.Thread(target=client.refresh)
    thread.start()
    try:
        assert entered.wait(5)
        client.set_document({"schemaVersion": 1, "version": 12, "experiments": {}})
        client._max_age = 30
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert client.document["version"] == 12
    assert client._max_age == 30


def test_the_entry_check_and_install_are_atomic(monkeypatch):
    from moda.experiments import _rules

    client = RulesClient("https://rules.example/v1/rules")
    constructing, release, replacing = threading.Event(), threading.Event(), threading.Event()
    real_loaded = _rules.Loaded

    def paused_loaded(document, etag=None):
        if etag == '"v11"':
            constructing.set()
            assert release.wait(5)
        return real_loaded(document, etag)

    class Response:
        status = 200
        def __init__(self, version):
            self.version = version
            self.headers = {"ETag": f'"v{version}"', "Cache-Control": "max-age=300"}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self, limit):
            return json.dumps({"schemaVersion": 1, "version": self.version, "experiments": {}}).encode()

    class Opener:
        def open(self, *args, **kwargs):
            return Response(11)

    monkeypatch.setattr(_rules, "Loaded", paused_loaded)
    monkeypatch.setattr(_rules, "_opener", lambda transport: Opener())
    fetch = threading.Thread(target=client.refresh)

    def replace():
        replacing.set()
        client.set_document({"schemaVersion": 1, "version": 12, "experiments": {}})

    setter = threading.Thread(target=replace)
    fetch.start()
    try:
        assert constructing.wait(5)
        setter.start()
        assert replacing.wait(5)
        setter.join(0.1)  # blocked by the atomic install
    finally:
        release.set()
        fetch.join(5)
        setter.join(5)
    assert not fetch.is_alive() and not setter.is_alive()
    assert client.document["version"] == 12


@pytest.fixture
def rules_transport(monkeypatch):
    """Provide a controllable first response and a clock for retry tests."""
    from email.message import Message
    from urllib.error import HTTPError
    from moda.experiments import _rules

    entered, release = threading.Event(), threading.Event()
    answers = []
    sent = []
    now = [100.0]
    monkeypatch.setattr(_rules.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(_rules.random, "uniform", lambda *args: 1.0)

    class Response:
        def __init__(self, status, interval, version):
            self.status = status
            self.version = version
            self.headers = Message()
            self.headers["Cache-Control"] = f"max-age={interval}"
            self.headers["Retry-After"] = str(interval)
            self.headers["ETag"] = f'"v{version}"'
        def __enter__(self):
            if self is sent[0]:
                entered.set()
                assert release.wait(5)
            if self.status >= 400:
                raise HTTPError("https://rules.example", self.status, "error", self.headers, None)
            return self
        def __exit__(self, *args):
            pass
        def read(self, limit):
            return json.dumps({"schemaVersion": 1, "version": self.version, "experiments": {}}).encode()

    class Opener:
        def open(self, *args, **kwargs):
            response = Response(*answers.pop(0))
            sent.append(response)
            return response

    monkeypatch.setattr(_rules, "_opener", lambda transport: Opener())
    client = RulesClient("https://rules.example/v1/rules")
    yield client, answers, sent, now, entered, release
    release.set()


def test_rules_logging_allows_a_handler_to_install_rules(caplog, rules_transport):
    from moda.experiments import _rules

    client, answers, _, now, _, release = rules_transport
    answers.extend([(429, 120, 0), (200, 30, 12)])
    release.set()
    logged = []

    class Handler(logging.Handler):
        def emit(self, record):
            client.set_document({"schemaVersion": 1, "version": 23, "experiments": {}})
            logged.append(record.levelno)

    handler = Handler()
    caplog.set_level(logging.INFO, logger=_rules.logger.name)
    _rules.logger.addHandler(handler)

    def refresh_twice():
        client._fetch()
        now[0] += 120
        client._fetch()

    worker = threading.Thread(target=refresh_twice, daemon=True)
    try:
        worker.start()
        worker.join(5)
        assert not worker.is_alive()
        assert logged == [logging.WARNING, logging.INFO]
        assert client.document["version"] == 23
    finally:
        _rules.logger.removeHandler(handler)


def test_a_skipped_poll_only_finishes_the_existing_retry_wait(rules_transport):
    client, answers, sent, now, _, release = rules_transport
    client._interval = 3600
    answers.append((429, 120, 0))
    release.set()
    assert not client._fetch()
    now[0] += 3599
    skipped = client._fetch()
    assert skipped is None
    assert client._delay(skipped=True) == 1
    assert len(sent) == 1


@pytest.mark.parametrize("status", [200, 304, 429])
def test_waiting_refreshes_take_the_lock_and_recheck_retry(monkeypatch, rules_transport, status):
    client, answers, sent, now, entered, release = rules_transport
    held = {"schemaVersion": 1, "version": 10, "experiments": {}}
    client.set_document(held)
    answers.extend([(status, 120, 11), (200, 30, 12), (200, 30, 13), (200, 30, 14)])
    request_lock = client._request_lock
    lock = MagicMock(wraps=request_lock)
    waiting = threading.Barrier(4)

    def acquire(timeout):
        if timeout > 0:
            waiting.wait(5)
        return request_lock.acquire(timeout=timeout)

    lock.acquire.side_effect = acquire
    lock.__enter__.side_effect = request_lock.__enter__
    lock.__exit__.side_effect = request_lock.__exit__
    monkeypatch.setattr(client, "_request_lock", lock)
    client.start()
    assert entered.wait(5)
    results = []
    refreshes = [threading.Thread(target=lambda: results.append(client.refresh())) for _ in range(3)]
    for refresh in refreshes:
        refresh.start()
    try:
        waiting.wait(5)
        assert len(sent) == 1
        release.set()
        for refresh in refreshes:
            refresh.join(5)
        lock.acquire.side_effect = None
        if status == 429:
            assert results == [False] * 3
            assert not client.refresh()
            assert client.document is held
            assert len(sent) == 1
            now[0] += 120
            assert client.refresh()
            assert client.document["version"] == 12
        else:
            assert results == [True] * 3
            assert len(sent) == 4
            assert client.document["version"] == 14
    finally:
        release.set()
        client.stop()
        for refresh in refreshes:
            refresh.join(5)
        client._thread.join(5)


def test_refresh_times_out_waiting_for_the_request_lock(monkeypatch, rules_transport):
    from moda.experiments import _rules

    client, _, sent, _, _, _ = rules_transport
    monkeypatch.setattr(_rules, "RULES_REQUEST_DEADLINE", 0.01)
    with client._request_lock:
        assert not client.refresh()
    assert sent == []


def test_a_logging_callback_can_refresh_without_blocking(rules_transport):
    from moda.experiments import _rules

    client, answers, sent, now, entered, release = rules_transport
    answers.append((429, 120, 0))
    release.set()
    callbacks = []

    class Handler(logging.Handler):
        def emit(self, record):
            callbacks.append(client.refresh())

    handler = Handler()
    _rules.logger.addHandler(handler)
    try:
        assert not client.refresh()
    finally:
        _rules.logger.removeHandler(handler)
    assert callbacks == [False]
    assert len(sent) == 1



def test_blocking_logger_does_not_hold_the_request_lock(rules_transport):
    from moda.experiments import _rules

    client, answers, sent, _, _, release = rules_transport
    answers.append((429, 120, 0))
    release.set()
    logging_started, finish_logging = threading.Event(), threading.Event()
    results = []

    class Handler(logging.Handler):
        def emit(self, record):
            logging_started.set()
            assert finish_logging.wait(5)

    handler = Handler()
    _rules.logger.addHandler(handler)
    refresh = threading.Thread(target=lambda: results.append(client.refresh()))
    try:
        client.start()
        assert logging_started.wait(5)
        assert client._attempted.is_set()
        refresh.start()
        refresh.join(1)
        assert results == [False]
        assert len(sent) == 1
    finally:
        finish_logging.set()
        client.stop()
        client._thread.join(5)
        if refresh.ident is not None:
            refresh.join(5)
        _rules.logger.removeHandler(handler)


@pytest.mark.parametrize("phase", ["headers", "body"])
def test_rules_request_deadline_interrupts_a_trickling_response(monkeypatch, stub, example_rules, phase):
    from moda.experiments import _rules

    client = RulesClient(stub.url, initial=example_rules, timeout=1)
    finished = threading.Event()

    def trickle(handler):
        try:
            if phase == "headers":
                handler.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
            else:
                handler.send_response(200)
                handler.end_headers()
            for _ in range(200):
                handler.wfile.write(b" ")
                time.sleep(0.01)
        finally:
            finished.set()

    respond = stub.respond
    stub.respond = trickle
    monkeypatch.setattr(_rules, "RULES_REQUEST_DEADLINE", 0.15)
    started = time.monotonic()
    assert not client.refresh()
    assert time.monotonic() - started < 1
    assert finished.wait(1)
    assert client.document is example_rules
    assert not client.refresh()
    assert len(stub.requests) == 1

    stub.respond = respond
    stub.document = newer(example_rules, 413)
    monkeypatch.setattr(_rules.time, "monotonic", lambda: client._retry_deadline)
    assert client.refresh()
    assert client.document["version"] == 413


def test_expired_dns_lookup_cannot_dispatch_a_rules_request(monkeypatch, stub):
    from moda.experiments import _rules

    getaddrinfo = _rules.socket.getaddrinfo
    release = threading.Event()
    resolvers = []

    def hold_dns(host, port, **kwargs):
        if host == "127.0.0.1" and threading.current_thread().name == "moda-rules-download":
            resolvers.append(threading.current_thread())
            assert release.wait(5)
        return getaddrinfo(host, port, **kwargs)

    monkeypatch.setattr(_rules.socket, "getaddrinfo", hold_dns)
    monkeypatch.setattr(_rules, "RULES_REQUEST_DEADLINE", 0.2)
    client = RulesClient(stub.url)
    try:
        assert not client.refresh()
        assert client._attempted.is_set()
        assert len(resolvers) == 1
    finally:
        release.set()
        for resolver in resolvers:
            resolver.join(5)
    assert stub.requests == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_forked_child_can_refresh_while_the_parent_request_is_pending(rules_transport):
    client, answers, _, _, entered, release = rules_transport
    answers.extend([(200, 30, 11), (200, 30, 12)])
    client.start()
    try:
        assert entered.wait(5)
        pid = os.fork()
        if pid == 0:
            try:
                ok = client.refresh() and client._loaded.document["version"] == 12
            except BaseException:
                ok = False
            os._exit(0 if ok else 1)
        assert os.waitpid(pid, 0) == (pid, 0)
    finally:
        client.stop()
        release.set()
        client._thread.join(5)
    assert client.document["version"] == 11


def test_waiting_refresh_cannot_dispatch_after_reconfiguration(monkeypatch, rules_transport):
    from moda.experiments._runtime import _Runtime

    _, answers, sent, _, entered, release = rules_transport
    answers.extend([(200, 30, 11), (200, 30, 12), (200, 30, 13)])
    state = _Runtime()
    state.configure(api_key="test-key", rules_url="https://rules.example/v1/rules", experiments=True)
    old = state._client
    request_lock = old._request_lock
    waiting = threading.Event()
    results = []
    refresh = threading.Thread(target=lambda: results.append(state.refresh()))

    def acquire(timeout):
        if timeout > 0:
            waiting.set()
        return request_lock.acquire(timeout=timeout)

    try:
        assert entered.wait(5)
        # The active poll must release the same lock that the waiting refresh acquires.
        lock = MagicMock(wraps=request_lock)
        lock.acquire.side_effect = acquire
        lock.__enter__.side_effect = request_lock.__enter__
        lock.__exit__.side_effect = request_lock.__exit__
        monkeypatch.setattr(old, "_request_lock", lock)
        refresh.start()
        assert waiting.wait(5)
        state.configure(api_key="test-key", rules_url="https://other.example/v1/rules", experiments=True)
        assert state.wait(1)
        assert state.document()["version"] == 12
        release.set()
        refresh.join(5)
        assert results == [False]
        assert len(sent) == 2
    finally:
        state.shutdown()
        release.set()
        old._thread.join(5)
        if refresh.ident is not None:
            refresh.join(5)
    assert state.document()["version"] == 12
