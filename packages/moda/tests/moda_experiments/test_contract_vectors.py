"""The wire contract's shared test vectors.

The Node SDK runs the same files. Passing them is what "both SDKs give
identical answers" means. See vectors/README.md for where they come from.
"""

import json
from pathlib import Path

import pytest

import moda
from moda.experiments import _contract as contract
from moda.experiments._runtime import runtime

VECTORS = Path(__file__).parent / "vectors"


def read(name):
    return json.loads((VECTORS / name).read_text(encoding="utf-8"))


HASH = read("hash.json")
BUCKETING = read("bucketing.json")
DECISIONS = read("decisions.json")
SPELLINGS = read("spellings.json")


def test_the_vector_files_are_the_full_set():
    assert len(HASH["murmur3_32"]) > 20
    assert len(HASH["utf8"]) > 10
    assert len(BUCKETING["buckets"]) > 100
    assert len(BUCKETING["units"]) > 20
    assert len(DECISIONS["cases"]) > 100
    assert len(SPELLINGS["cases"]) > 10
    reasons = {case["expect"]["reason"] for case in DECISIONS["cases"]}
    # `fallback` is reserved for cloud decisions; no local decision returns it.
    assert reasons == set(contract.REASONS) - {"fallback"}


@pytest.mark.parametrize("case", HASH["murmur3_32"], ids=lambda case: f"{case['hex'][:24]}-seed{case['seed']}")
def test_murmur3_matches_the_published_answers(case):
    assert contract.murmur3_32(bytes.fromhex(case["hex"]), case["seed"]) == case["hash"]
    if "text" in case:
        assert contract.utf8(case["text"]).hex() == case["hex"]


@pytest.mark.parametrize("case", HASH["utf8"], ids=lambda case: ascii(case["text"])[:32])
def test_strings_are_encoded_to_the_same_bytes(case):
    assert contract.utf8(case["text"]).hex() == case["hex"]


@pytest.mark.parametrize(
    "case", BUCKETING["buckets"], ids=lambda case: f"{case['salt']}:{ascii(case['unitId'])[:32]}"
)
def test_every_unit_gets_the_same_two_buckets(case):
    assert contract.bucket(case["salt"], "traffic", case["unitId"]) == case["traffic"]
    assert contract.bucket(case["salt"], "option", case["unitId"]) == case["option"]


@pytest.mark.parametrize("case", BUCKETING["units"], ids=lambda case: ascii(case["input"])[:32])
def test_unit_ids_are_accepted_and_rejected_alike(case):
    assert contract.normalize_unit_id(case["input"]) == case["unitId"]


def test_a_split_gives_the_same_option_at_every_edge():
    for case in BUCKETING["splits"]:
        for pick in case["picks"]:
            assert contract.pick_option(case["split"], pick["bucket"]) == pick["option"]


def document_of(case):
    return None if case["document"] is None else DECISIONS["documents"][case["document"]]


@pytest.mark.parametrize("case", DECISIONS["cases"], ids=lambda case: case["name"])
def test_every_decision_matches(case):
    assert contract.evaluate(document_of(case), case["key"], case["context"], case.get("settings")) == case["expect"]


@pytest.mark.parametrize("case", SPELLINGS["cases"], ids=lambda case: case["name"])
def test_every_way_of_writing_a_number_reads_the_same(case):
    """The document and the context are JSON text here, parsed with the
    parser the SDK itself uses for a downloaded document: `json.loads`."""
    document, context = json.loads(case["document"]), json.loads(case["context"])
    assert contract.evaluate(document, case["key"], context) == case["expect"]
    # And through the store of per-experiment checks, filled then read.
    prepared = {}
    for _ in range(2):
        assert contract.evaluate_option(document, case["key"], context, None, prepared)[0] == case["expect"]


def test_keeping_the_per_experiment_checks_never_changes_a_decision():
    """The SDK keeps the checks that depend only on the experiment next to
    each rules document. Run every case twice against one shared store: the
    first fills it, the second reads from it."""
    prepared = {name: {} for name in DECISIONS["documents"]}
    for _ in range(2):
        for case in DECISIONS["cases"]:
            if case["document"] is None or (case.get("settings") or {}).get("features"):
                continue  # the store is per document and per feature set
            decided, _option = contract.evaluate_option(
                document_of(case), case["key"], case["context"], case.get("settings"), prepared[case["document"]]
            )
            assert decided == case["expect"], case["name"]
    # A document with a schema this SDK does not read never gets that far.
    assert prepared["example"] and prepared["edge"] and not prepared["future-schema"]


def _plain_ids(context):
    return all(context.get(unit) is None or isinstance(context.get(unit), (str, int, float)) for unit in contract.UNITS)


def with_settings(*names):
    """The decision cases whose settings are exactly these."""
    return [case for case in DECISIONS["cases"] if sorted(case.get("settings") or {}) == sorted(names)]


def load_as_downloaded(case):
    runtime.configure(experiments=False, rules=None)
    runtime._static.document = document_of(case)  # as loaded, without the shape check a download gets


def ids_of(case):
    context = case["context"] or {}
    return {
        "user": context.get("user"),
        "conversation": context.get("conversation"),
        "organization": context.get("organization"),
        "attributes": context.get("attributes"),
    }


def assert_same(decision, expect):
    assert decision.key == expect["key"]
    assert decision.reason == expect["reason"]
    assert decision.probability == expect["probability"]
    assert decision.rules_version == expect["rulesVersion"]
    assert decision.epoch == expect["epoch"]
    assert decision.unit == expect["unit"]
    assert decision.unit_id == expect["unitId"]


@pytest.mark.parametrize("case", with_settings(), ids=lambda case: case["name"])
def test_the_public_decide_gives_the_contract_answer(case):
    """`moda.decide` is the vectors' `decide` with Python names: the same
    option, reason, probability, versions and unit for every case."""
    load_as_downloaded(case)
    expect = case["expect"]

    decision = moda.decide(case["key"], **ids_of(case))

    assert_same(decision, expect)
    assert decision.option == expect["option"]
    assert decision.value == expect.get("value", expect["option"])


#: A default in code that asks for each JSON kind of value.
DEFAULT_OF_KIND = {
    "object": {"from": "code"},
    "array": ["from", "code"],
    "string": "the default, written in code",
    "number": 42,
    "boolean": True,
}


@pytest.mark.parametrize("case", with_settings("valueKind"), ids=lambda case: case["name"])
def test_a_typed_decide_gives_the_contract_answer(case):
    """`settings.valueKind` is what `moda.decide` derives from its `default`."""
    load_as_downloaded(case)
    expect = case["expect"]
    default = DEFAULT_OF_KIND[case["settings"]["valueKind"]]

    decision = moda.decide(case["key"], default=default, **ids_of(case))

    assert_same(decision, expect)
    assert decision.option == expect["option"]
    assert decision.value == (expect["value"] if expect["option"] is not None else default)


@pytest.mark.parametrize("case", with_settings("knownPromptVersions"), ids=lambda case: case["name"])
def test_the_prompt_form_gives_the_contract_answer(case):
    """`settings.knownPromptVersions` is the `versions` given to `moda.prompt`."""
    load_as_downloaded(case)
    expect = case["expect"]
    versions = {version_id: f"template of {version_id}" for version_id in case["settings"]["knownPromptVersions"]}
    if expect["option"] is not None and "value" in expect:
        pytest.skip("not a prompt option: moda.prompt is the wrong call for it")

    decision = moda.prompt(case["key"], versions=versions, **ids_of(case))

    assert_same(decision, expect)
    assert decision.option == expect["option"]
    if expect["option"] is not None:
        assert decision.value == f"template of {decision.version_id}"


def test_the_example_document_is_the_one_in_the_decision_vectors():
    assert read("rules.example.json") == DECISIONS["documents"]["example"]
