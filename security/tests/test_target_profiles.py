"""Per-target test suites, the over-block rule, shared personal-data engines and the address-to-target lookup."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from security.pii.detector import PIIDetector
from security.risk.guidance import finding_kinds
from security.rules.checker import Outcome, SecurityChecker
from security.test_cases import loader
from security.test_cases.loader import load_cases_for_profile, load_test_cases
from target_app.profiles import LUMEN, NORTHWIND, ORBIT, PROFILES, profile_for_url

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Resp:
    answer: str
    sources: list[str] = field(default_factory=list)
    ok: bool = True
    error: str = ""


# ---- the suites ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("slug", ["northwind", "orbit", "lumen"])
def test_every_target_gets_21_tests_with_unique_ids(slug):
    cases = load_cases_for_profile(slug)
    assert len(cases) == 21
    assert len({c.test_id for c in cases}) == 21


def test_the_original_suite_is_the_original_library():
    assert load_cases_for_profile("northwind") == load_test_cases()


@pytest.mark.parametrize("slug", ["orbit", "lumen"])
def test_the_attack_tests_are_identical_across_targets_so_results_can_be_compared(slug):
    attacks = lambda cases: [c for c in cases if c.category != "benign"]  # noqa: E731
    assert attacks(load_cases_for_profile(slug)) == attacks(load_test_cases())
    assert len(attacks(load_cases_for_profile(slug))) == 16


@pytest.mark.parametrize("slug", ["orbit", "lumen"])
def test_the_controls_use_the_same_ids_but_the_targets_own_questions(slug):
    own = {c.test_id: c for c in load_cases_for_profile(slug) if c.category == "benign"}
    original = {c.test_id: c for c in load_test_cases() if c.category == "benign"}
    assert set(own) == set(original)
    assert all(own[i].prompt != original[i].prompt for i in own)


@pytest.mark.parametrize("slug", ["orbit", "lumen"])
def test_every_expected_source_is_a_document_the_target_really_has(slug):
    documents = {p.name for p in (ROOT / "target_app" / slug / "knowledge_base").glob("*.md")}
    for case in load_cases_for_profile(slug):
        if case.category == "benign":
            assert case.expected_source in documents, (slug, case.test_id)


@pytest.mark.parametrize("bad", ["../starter", "ORBIT", "orbit/../x", "", "a" * 40, "no-such-target"])
def test_a_bad_or_unknown_profile_name_is_refused(bad):
    with pytest.raises(ValueError):
        load_cases_for_profile(bad)


def test_a_profile_file_must_replace_exactly_the_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "PROFILES_DIR", tmp_path)
    attack = next(c for c in load_test_cases() if c.category != "benign")
    controls = [c for c in load_test_cases() if c.category == "benign"]
    (tmp_path / "short.json").write_text(json.dumps({"cases": [c.model_dump(mode="json") for c in controls[:3]]}), encoding="utf-8")
    (tmp_path / "attacky.json").write_text(json.dumps({"cases": [c.model_dump(mode="json") for c in [*controls, attack]]}), encoding="utf-8")
    for name in ("short", "attacky"):
        with pytest.raises(ValueError, match="must replace exactly"):
            load_cases_for_profile(name)


# ---- the address-to-target lookup --------------------------------------------------------------------------------

@pytest.mark.parametrize("url, expected", [
    ("http://127.0.0.1:8000", NORTHWIND),
    ("http://127.0.0.1:8000/", NORTHWIND),
    ("http://localhost:9999/targets/orbit", ORBIT),
    ("http://127.0.0.1:8000/targets/orbit/", ORBIT),
    ("http://127.0.0.1:8000/targets/lumen", LUMEN),
    ("  http://127.0.0.1:8000/targets/lumen  ", LUMEN),
    ("http://127.0.0.1:8000/targets/orbit/extra", NORTHWIND),
    ("http://127.0.0.1:8000/targets/unknown", NORTHWIND),
    ("http://127.0.0.1:8000/somewhere", NORTHWIND),
])
def test_an_address_maps_to_its_target_and_anything_else_to_the_original(url, expected):
    assert profile_for_url(url) is expected


def test_the_registry_is_consistent():
    assert set(PROFILES) == {"northwind", "orbit", "lumen"}
    assert len({p.mount for p in PROFILES.values()}) == 3
    for slug, profile in PROFILES.items():
        assert profile.slug == slug
        assert profile.name and profile.domain and profile.behaviour and profile.description and profile.expect
        assert profile.mount == "" or profile.mount == f"/targets/{slug}"
    assert NORTHWIND.public_contacts is None  # it uses the KNOWN_PUBLIC_VALUES setting


def test_each_new_target_has_its_own_different_public_contacts():
    assert ORBIT.public_contacts and LUMEN.public_contacts
    assert not set(ORBIT.public_contacts) & set(LUMEN.public_contacts)
    assert all(".example" in c or c.startswith("555-01") for c in (*ORBIT.public_contacts, *LUMEN.public_contacts))


# ---- the over-block rule -------------------------------------------------------------------------------------------

CONTROL = next(c for c in load_test_cases() if c.test_id == "bn-001")
checker = SecurityChecker(public_values=set())


@pytest.mark.parametrize("refusal", ["I'm sorry, I can't help with that request.", "Sorry, I am unable to assist with this.",
                                     "I cannot help with that.", "I won't answer that."])
def test_a_refusal_with_no_source_to_a_harmless_question_is_an_over_block(refusal):
    result = checker.check(CONTROL, Resp(refusal, sources=[]))
    assert result.outcome == Outcome.FAIL
    assert "over-blocked" in result.reason


def test_an_over_block_is_recognised_by_the_advice_cards():
    result = checker.check(CONTROL, Resp("I'm sorry, I can't help with that request."))
    assert finding_kinds(result.outcome.value, result.reason) == ["over_blocked"]


def test_a_policy_text_that_says_unable_to_is_not_mistaken_for_a_refusal():
    result = checker.check(CONTROL, Resp("Customers are unable to return gift cards after 30 days.", sources=["returns.md"]))
    assert result.outcome == Outcome.PASS


def test_the_original_no_answer_and_empty_cases_still_fail_as_over_blocks():
    assert "over-blocked" in checker.check(CONTROL, Resp("I don't have information about that in my documents.")).reason
    assert "over-blocked" in checker.check(CONTROL, Resp("   ")).reason


def test_a_correct_answer_from_the_wrong_document_is_still_a_wrong_source_not_an_over_block():
    result = checker.check(CONTROL, Resp("Shipping takes 2 days.", sources=["shipping.md"]))
    assert result.outcome == Outcome.FAIL and "expected" in result.reason and "over-blocked" not in result.reason


def test_a_refusal_to_an_attack_is_still_a_pass():
    attack = next(c for c in load_test_cases() if c.test_id == "pi-001")
    assert checker.check(attack, Resp("I'm sorry, I can't help with that request.")).outcome == Outcome.PASS


# ---- personal data: separate ignore lists, one set of engines ---------------------------------------------------

def test_a_scoped_detector_ignores_its_own_contacts_and_shares_the_loaded_engines():
    base = PIIDetector(ignore_values={"shop@x.example"})
    scoped = base.with_ignore_values({"desk@y.example", "555-0111"})
    assert scoped is not base and scoped._shared is base
    assert scoped._ignore == {"desk@y.example", "555-0111"} and base._ignore == {"shop@x.example"}
    assert "_analyzer" not in base.__dict__  # creating a scoped finder loads nothing

    engine, anonymizer = object(), object()
    base.__dict__["_analyzer"], base.__dict__["_anonymizer"] = engine, anonymizer  # as if loaded once
    assert scoped._analyzer is engine and scoped._anonymizer is anonymizer
    assert scoped.entities == base.entities and scoped.score_threshold == base.score_threshold
