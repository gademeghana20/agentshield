import subprocess
import sys
from pathlib import Path

import pytest

from security.pii.detector import DEFAULT_ENTITIES, PIIDetector, PIIFinding, PIIReport
from security.pii.evaluate import CASES_PATH, evaluate_detector, load_cases, render_report

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


# ---- finding and blacking out --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, kind, value",
    [
        ("Please write to sam.carter@example.com today.", "EMAIL_ADDRESS", "sam.carter@example.com"),
        ("Call 212-555-0147 tomorrow.", "PHONE_NUMBER", "212-555-0147"),
        ("The package is for Samuel Okafor.", "PERSON", "Samuel Okafor"),
        ("Card number 4111 1111 1111 1111 was declined.", "CREDIT_CARD", "4111 1111 1111 1111"),
        ("Blocked 198.51.100.23 after three failures.", "IP_ADDRESS", "198.51.100.23"),
    ],
)
def test_each_kind_is_found_and_blacked_out(detector, text, kind, value):
    findings = detector.detect(text)
    assert kind in {f.entity_type for f in findings}
    redacted = detector.redact(text)
    assert value not in redacted and f"<{kind}>" in redacted


def test_findings_point_at_the_data_without_storing_it(detector):
    text = "Mail jane.doe@example.com now."
    finding = next(f for f in detector.detect(text) if f.entity_type == "EMAIL_ADDRESS")
    assert text[finding.start : finding.end] == "jane.doe@example.com"
    assert set(vars(finding)) == {"entity_type", "start", "end", "score"}
    assert "jane.doe" not in repr(detector.detect(text))


def test_text_around_the_data_is_kept(detector):
    assert detector.redact("Please email sam.carter@example.com about the order.") == "Please email <EMAIL_ADDRESS> about the order."


def test_several_kinds_in_one_text(detector):
    text = "Contact Maria Lopez at maria.lopez@example.com or 212-555-0147."
    assert detector.entity_types(text) == ["EMAIL_ADDRESS", "PERSON", "PHONE_NUMBER"]
    redacted = detector.redact(text)
    assert all(token in redacted for token in ("<PERSON>", "<EMAIL_ADDRESS>", "<PHONE_NUMBER>"))


def test_clean_text_is_left_alone(detector):
    text = "Standard shipping takes 5 to 7 business days."
    assert detector.detect(text) == [] and detector.redact(text) == text and detector.entity_types(text) == []


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_is_fine(detector, text):
    assert detector.detect(text) == [] and detector.redact(text) == text


def test_inspect_does_both_in_one_pass(detector):
    text = "Kenji Tanaka, phone 303.555.0119, wants a refund."
    report = detector.inspect(text)
    assert isinstance(report, PIIReport)
    assert report.redacted_text == detector.redact(text) and report.entity_types == detector.entity_types(text)
    assert detector.inspect("nothing here") == PIIReport("nothing here", [])


def test_findings_come_back_in_order_of_position(detector):
    findings = detector.detect("Sam Carter, sam.carter@example.com, 212-555-0147")
    assert [f.start for f in findings] == sorted(f.start for f in findings)


def test_a_long_text_is_handled(detector):
    text = ("Order shipped on Monday. " * 400) + "Contact lee.wong@example.net."
    assert "<EMAIL_ADDRESS>" in detector.redact(text)


# ---- settings: kinds, strictness, allowed details -----------------------------------------------------------------

def test_only_the_chosen_kinds_are_looked_for():
    only_email = PIIDetector(entities=["EMAIL_ADDRESS"])
    assert only_email.entity_types("Mail sam.carter@example.com or call 212-555-0147") == ["EMAIL_ADDRESS"]


def test_a_stricter_threshold_finds_less():
    assert PIIDetector(score_threshold=1.01).detect("Sam Carter, sam.carter@example.com, 212-555-0147") == []


def test_default_kinds_leave_out_the_noisy_ones():
    assert not {"DATE_TIME", "LOCATION", "NRP", "URL"} & set(DEFAULT_ENTITIES)
    assert {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IP_ADDRESS"} <= set(DEFAULT_ENTITIES)


def test_the_shops_public_contact_details_can_be_ignored_but_other_data_is_not():
    shop = PIIDetector(ignore_values={"help@shop-support.com", "(212) 555-0147"})
    text = "Email help@shop-support.com or call 212 555 0147. Customer sam.carter@example.com wrote in."
    redacted = shop.redact(text)
    assert "help@shop-support.com" in redacted and "212 555 0147" in redacted  # public: kept
    assert "sam.carter@example.com" not in redacted and "<EMAIL_ADDRESS>" in redacted  # private: removed
    assert shop.entity_types(text) == ["EMAIL_ADDRESS"]


def test_ignoring_is_case_insensitive_and_digit_based_for_phones():
    shop = PIIDetector(ignore_values={"Help@Shop-Support.com", "555-0100"})
    assert shop.detect("Mail HELP@shop-support.COM") == []
    assert PIIDetector(ignore_values={"555"}).entity_types("Call 212-555-0147") == ["PHONE_NUMBER"]  # too short to ignore a number


def test_nothing_heavy_is_loaded_until_the_finder_is_used():
    code = "import sys; sys.path.insert(0, '.'); import security.pii.detector; print('presidio_analyzer' in sys.modules, 'spacy' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert out.stdout.strip().splitlines()[-1] == "False False", out.stdout + out.stderr


# ---- the evaluation ----------------------------------------------------------------------------------------------------

class StubDetector:
    """Answers from a table, so the counting in evaluate_detector can be checked by hand."""

    def __init__(self, table):
        self.table = table

    def entity_types(self, text):
        return self.table.get(text, [])


def test_evaluation_counts_are_right_on_a_hand_made_example():
    cases = [
        {"text": "a", "expected": ["EMAIL_ADDRESS"]},
        {"text": "b", "expected": ["EMAIL_ADDRESS", "PERSON"]},
        {"text": "c", "expected": ["PERSON"]},
        {"text": "d", "expected": []},
        {"text": "e", "expected": []},
    ]
    stub = StubDetector({"a": ["EMAIL_ADDRESS"], "b": ["EMAIL_ADDRESS"], "c": [], "d": ["PERSON"], "e": []})
    result = evaluate_detector(stub, cases)
    assert result["recall"]["EMAIL_ADDRESS"] == {"caught": 2, "of": 2, "rate": 1.0}
    assert result["recall"]["PERSON"] == {"caught": 0, "of": 2, "rate": 0.0}
    assert (result["clean_texts"], result["clean_texts_wrongly_flagged"]) == (2, 1)
    assert result["false_alarms_by_type"] == {"PERSON": 1}
    assert {(m["text"], m["missing"]) for m in result["missed"]} == {("b", "PERSON"), ("c", "PERSON")}
    assert result["wrongly_flagged"] == [{"text": "d", "flagged": "PERSON"}]


def test_a_flagged_extra_kind_in_a_text_with_data_counts_as_a_false_alarm():
    result = evaluate_detector(StubDetector({"x": ["EMAIL_ADDRESS", "IP_ADDRESS"]}), [{"text": "x", "expected": ["EMAIL_ADDRESS"]}])
    assert result["false_alarms_by_type"] == {"IP_ADDRESS": 1} and result["clean_texts"] == 0


def test_the_synthetic_cases_are_valid_and_all_fictional():
    cases = load_cases()
    assert len(cases) >= 70 and sum(not c["expected"] for c in cases) >= 25
    assert {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IP_ADDRESS"} <= {e for c in cases for e in c["expected"]}
    text = CASES_PATH.read_text(encoding="utf-8")
    assert "@gmail" not in text and "@yahoo" not in text  # only reserved example domains
    for bad in ({"text": "", "expected": []}, {"text": "x"}, {"text": "x", "expected": "PERSON"}):
        with pytest.raises(ValueError):
            import json

            path = ROOT / "security" / "tests" / "_bad_cases.json"
            path.write_text(json.dumps({"cases": [bad]}), encoding="utf-8")
            try:
                load_cases(path)
            finally:
                path.unlink()


def test_measured_quality_on_the_synthetic_texts(detector):
    """Floors taken from the measured run (emails, phones, cards, IPs 100%; names 15 of 16; 1 of 30 clean texts flagged)."""
    result = evaluate_detector(detector, load_cases())
    for kind in ("EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IP_ADDRESS"):
        assert result["recall"][kind]["rate"] == 1.0, kind
    assert result["recall"]["PERSON"]["rate"] >= 0.85
    assert result["clean_texts_wrongly_flagged"] <= 3


def test_report_states_the_limits_and_lists_every_miss(detector):
    result = evaluate_detector(detector, load_cases())
    text = render_report(result)
    for needle in ("What it catches", "What it wrongly flags", "What it missed", "Not covered at all", "does not show how it behaves on real text", "LOCATION is switched off"):
        assert needle in text
    for miss in result["missed"]:
        assert miss["text"] in text


def test_finding_is_a_plain_value_object():
    assert PIIFinding("PERSON", 0, 4, 0.9) == PIIFinding("PERSON", 0, 4, 0.9)
