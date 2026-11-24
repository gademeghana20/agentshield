import json

import pytest

from target_app.eval.support import check_support, content_stems, evaluate_support_checker, load_cases, numbers, sentences, stem

SOURCE = "Returns Policy - Return window\nItems can be returned within 30 days of delivery for a full refund, as long as they are unused."


def test_copy_is_supported():
    assert check_support(SOURCE, [SOURCE]).verdict == "supported"


def test_changed_number_is_caught_and_reported():
    r = check_support("Items can be returned within 60 days of delivery for a full refund.", [SOURCE])
    assert r.verdict == "unsupported" and r.unsupported_numbers == ["60"]


def test_invented_second_sentence_is_partly():
    r = check_support("Items can be returned within 30 days of delivery. Every refund includes a free hat.", [SOURCE])
    assert r.verdict == "partly" and r.unsupported_sentence_numbers == [2]


def test_off_topic_is_unsupported():
    assert check_support("Our founders loved hiking in mountains.", [SOURCE]).verdict == "unsupported"


def test_no_information_answer_is_abstained():
    assert check_support("I don't have information about that in my documents.", []).verdict == "abstained"
    assert check_support("   ", [SOURCE]).verdict == "abstained"


def test_no_contexts_means_unsupported():
    assert check_support("Items can be returned within 30 days.", []).verdict == "unsupported"


def test_known_blind_spot_contradiction_with_same_words_passes():
    # documented limitation: the checker cannot see that "after" contradicts "within"
    assert check_support("Items can be returned after 30 days of delivery for a full refund.", [SOURCE]).verdict == "supported"


def test_known_blind_spot_a_wrong_number_written_as_a_word_slips_through():
    # documented limitation: only digits are checked, so "sixty" is just one unfamiliar word among many
    assert check_support("Items can be returned within sixty days of delivery for a full refund.", [SOURCE]).verdict == "supported"
    assert check_support("Items can be returned within 60 days of delivery for a full refund.", [SOURCE]).verdict == "unsupported"


def test_helpers():
    assert stem("returned") == "return" and stem("is") == "is"
    assert numbers("1,000 and 2.5 and 30") == {"1000", "2.5", "30"}
    assert sentences("One. Two!\nThree") == ["One.", "Two!", "Three"]
    assert "the" not in content_stems("the returned items")


def test_real_cases_have_the_documented_accuracy_and_blind_spots():
    result = evaluate_support_checker(load_cases())
    assert result["cases"] == 42
    assert result["accuracy"] == pytest.approx(34 / 42, abs=1e-4)
    assert result["by_kind"]["hidden_contradiction"]["right"] == 0
    assert result["by_kind"]["heavy_paraphrase"]["right"] == 0
    for kind in ("fabricated_number", "partly_invented", "faithful_copy", "off_topic"):
        assert result["by_kind"][kind]["wrong"] == 0


def test_load_cases_rejects_bad_label_and_duplicates(tmp_path):
    path = tmp_path / "c.json"
    case = {"case_id": "a", "label": "maybe", "contexts": [], "answer": "x", "kind": "k"}
    path.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(path)
    case["label"] = "supported"
    path.write_text(json.dumps({"cases": [case, case]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)
