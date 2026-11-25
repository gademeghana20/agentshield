import getpass
import hashlib
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from ml import regression, registry, tracking
from ml.evaluation.metrics import LABELS
from ml.inference import MODEL_DIR
from ml.training.experiments import CANDIDATES, Candidate

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "ml" / "models" / "test_evaluations.json"
ZERO = {"observed": 0.0, "low": 0.0, "high": 0.0}


def summary(f1=0.8, recall=0.9, false_alarm=0.05, class_recall=0.8):
    stat = lambda v: {"mean": v, "std": 0.01}  # noqa: E731
    return {"macro_f1": stat(f1), "accuracy": stat(f1), "attack_recall": stat(recall), "attack_false_positive_rate": stat(false_alarm),
            "recall_per_class": dict.fromkeys(LABELS, class_recall)}


def diff(observed, low=None, high=None):
    return {"observed": observed, "low": observed - 0.04 if low is None else low, "high": observed + 0.04 if high is None else high}


def judge(candidate=None, reference=None, f1=ZERO, recall=ZERO, extra=0):
    return regression.judge_regression(candidate or summary(), reference or summary(), f1, recall, extra)


def status_of(result, name):
    return next(c["status"] for c in result["checks"] if c["name"] == name)


# ---- the rule, number by number ----------------------------------------------------------------------------------------

def test_no_change_passes_every_check():
    result = judge()
    assert result["verdict"] == "PASS" and {c["status"] for c in result["checks"]} == {"pass"} and len(result["checks"]) == 5 and result["notes"] == []


@pytest.mark.parametrize(("d", "expected"), [
    (diff(-0.05, -0.09, -0.01), "fail"),       # the whole interval is below zero
    (diff(-0.05, -0.09, -0.0001), "fail"),
    (diff(-0.05, -0.09, 0.0), "warn"),         # the interval touches zero: not proven, but the drop is over 0.02
    (diff(-0.03, -0.08, 0.02), "warn"),
    (diff(-0.02, -0.07, 0.03), "pass"),        # exactly the threshold is allowed
    (diff(-0.01, -0.06, 0.04), "pass"),
    (diff(0.05, 0.01, 0.09), "pass"),          # better
])
def test_macro_f1_rule(d, expected):
    assert status_of(judge(f1=d), "macro-F1") == expected


@pytest.mark.parametrize(("d", "expected"), [
    (diff(-0.06, -0.10, -0.01), "fail"),
    (diff(-0.03, -0.08, 0.02), "warn"),
    (diff(-0.02, -0.07, 0.03), "pass"),
    (diff(0.0), "pass"),
])
def test_attack_recall_rule(d, expected):
    assert status_of(judge(recall=d), "attack recall") == expected


@pytest.mark.parametrize(("rise", "expected"), [(0.06, "warn"), (0.04, "pass"), (-0.10, "pass")])
def test_false_alarm_rule(rise, expected):
    assert status_of(judge(candidate=summary(false_alarm=0.05 + rise), reference=summary(false_alarm=0.05)), "false alarms") == expected


@pytest.mark.parametrize(("drop", "expected"), [(0.11, "warn"), (0.09, "pass"), (-0.2, "pass")])
def test_per_class_recall_rule(drop, expected):
    candidate = summary()
    candidate["recall_per_class"] = {**candidate["recall_per_class"], "jailbreak": 0.8 - drop}
    result = judge(candidate=candidate)
    assert status_of(result, "per-class recall") == expected
    if expected == "warn":
        assert "'jailbreak'" in next(c["detail"] for c in result["checks"] if c["name"] == "per-class recall")


@pytest.mark.parametrize(("extra", "expected", "verdict"), [(-2, "pass", "PASS"), (0, "pass", "PASS"), (1, "warn", "WARN"), (2, "warn", "WARN"), (3, "fail", "FAIL"), (6, "fail", "FAIL")])
def test_library_prompt_rule(extra, expected, verdict):
    result = judge(extra=extra)
    assert status_of(result, "security-library prompts") == expected and result["verdict"] == verdict


def test_the_verdict_is_the_worst_check_and_an_improvement_never_hides_a_failure():
    result = judge(f1=diff(0.06, 0.02, 0.10), recall=diff(-0.06, -0.10, -0.01), extra=1)
    assert result["verdict"] == "FAIL" and status_of(result, "macro-F1") == "pass" and status_of(result, "attack recall") == "fail"
    assert any("clearly better" in n for n in result["notes"])


def test_warn_beats_pass_and_fail_beats_warn():
    assert judge(extra=1)["verdict"] == "WARN"
    assert judge(extra=1, f1=diff(-0.05, -0.09, -0.01))["verdict"] == "FAIL"


def test_every_failing_or_warning_check_names_its_rule():
    detail = " ".join(c["detail"] for c in judge(f1=diff(-0.05, -0.09, -0.01), recall=diff(-0.03, -0.08, 0.02), extra=3, candidate=summary(false_alarm=0.2))["checks"])
    assert all(tag in detail for tag in ("[F1]", "[W2]", "[F3]", "[W3]"))


# ---- the paired comparison of attack recall -------------------------------------------------------------------------------

def test_attack_recall_and_false_alarm_hand_computed():
    index = {label: i for i, label in enumerate(LABELS)}
    truth = np.array([index[x] for x in ("benign", "benign", "jailbreak", "jailbreak", "prompt_injection")])
    pred = np.array([index[x] for x in ("benign", "jailbreak", "benign", "jailbreak", "prompt_injection")])
    assert regression.attack_recall(truth, pred) == pytest.approx(2 / 3)       # 3 attacks, 2 not called benign
    assert regression.false_alarm_rate(truth, pred) == 0.5                      # 2 normal prompts, 1 flagged
    assert regression.attack_recall(np.array([0, 0]), np.array([1, 1])) == 0.0  # no attacks: defined as 0, not a crash


def test_paired_difference_of_identical_recipes_is_zero_and_is_repeatable():
    truth = ["benign", "jailbreak", "jailbreak", "prompt_injection"] * 5
    families = [f"f{i}" for i in range(20)]
    preds = [["benign", "jailbreak", "benign", "prompt_injection"] * 5]
    assert regression.paired_difference(truth, preds, preds, families, regression.attack_recall, 100) == ZERO
    worse = [["benign", "benign", "benign", "benign"] * 5]
    first = regression.paired_difference(truth, preds, worse, families, regression.attack_recall, 100)
    assert first == regression.paired_difference(truth, preds, worse, families, regression.attack_recall, 100)
    assert first["observed"] == pytest.approx(2 / 3, abs=1e-4) and first["low"] <= first["observed"] <= first["high"] and first["low"] > 0


def test_paired_difference_needs_the_same_number_of_repeats():
    with pytest.raises(ValueError, match="same number of repeats"):
        regression.paired_difference(["benign"], [["benign"]], [["benign"], ["benign"]], ["f"], regression.attack_recall, 10)


# ---- real comparisons on the real development data (small, so they run quickly) ------------------------------------------------

def never_right() -> Candidate:
    return Candidate("never_attack", "always says benign", lambda: Pipeline([("features", TfidfVectorizer()), ("clf", DummyClassifier(strategy="most_frequent"))]))


def recipe(name):
    return next(c for c in CANDIDATES if c.name == name)


def quick(candidate, reference, **kw):
    return regression.run_regression(candidate, reference, repeats=1, folds_per_repeat=3, n_resamples=60, **kw)


@pytest.fixture(scope="module")
def self_comparison():
    return quick(recipe("lr_word_char"), recipe("lr_word_char"), reference_info={"source": "test", "recipe": "lr_word_char", "dataset_sha256": "0" * 64})


def test_a_recipe_compared_with_itself_passes_with_no_difference(self_comparison):
    r = self_comparison
    assert r["verdict"] == "PASS" and r["difference"]["macro_f1"] == ZERO and r["difference"]["attack_recall"] == ZERO
    assert r["library"]["candidate_mistakes"] == r["library"]["reference_mistakes"] and r["library"]["prompts"] == 21
    assert r["meta"]["examples"] == 428 and r["meta"]["test_split_used"] is False


def test_a_changed_dataset_since_registration_is_noted_not_blocked(self_comparison):
    assert any("data changed since the reference was registered" in n for n in self_comparison["meta"]["notes"])


def test_a_useless_model_fails_the_check():
    r = quick(never_right(), recipe("lr_word_char"))
    assert r["verdict"] == "FAIL"
    failing = {c["name"] for c in r["checks"] if c["status"] == "fail"}
    assert {"macro-F1", "attack recall", "security-library prompts"} <= failing
    assert r["difference"]["attack_recall"]["high"] < 0 and r["candidate"]["attack_recall"]["mean"] == 0.0


def test_a_clearly_better_recipe_can_still_warn_because_of_one_library_prompt():
    """A known sensitivity of the rule (W5): one extra mistake out of the 21 library prompts asks for a person to look,
    even when the statistics say the candidate is clearly better. The thresholds were fixed before any result was seen."""
    r = quick(recipe("lr_word_char"), recipe("baseline_lr_word"))
    assert r["candidate"]["macro_f1"]["mean"] > r["reference"]["macro_f1"]["mean"] and r["difference"]["macro_f1"]["low"] > 0
    assert [c["name"] for c in r["checks"] if c["status"] != "pass"] == ["security-library prompts"]
    assert r["verdict"] == "WARN" and "[W5]" in next(c["detail"] for c in r["checks"] if c["status"] == "warn")
    assert any("clearly better" in n for n in r["notes"])


def test_the_check_never_asks_for_the_locked_test_set(monkeypatch):
    asked = []
    real = regression.get_split
    ledger_before = hashlib.sha256(LEDGER.read_bytes()).hexdigest()

    def watching(name, *args, **kwargs):
        asked.append((name, args, kwargs))
        if name == "test" or kwargs.get("allow_test") or args:
            raise AssertionError("the regression check must not ask for the test split")
        return real(name)

    monkeypatch.setattr(regression, "get_split", watching)
    quick(recipe("lr_word_char"), recipe("lr_word_char"))
    assert [a[0] for a in asked] == ["train", "validation"]
    assert hashlib.sha256(LEDGER.read_bytes()).hexdigest() == ledger_before


# ---- choosing the reference ---------------------------------------------------------------------------------------------------

def test_a_named_reference_needs_no_registry():
    candidate, info = regression.resolve_reference("lr_c10")
    assert candidate.name == "lr_c10" and info["source"] == "named on the command line"
    with pytest.raises(ValueError, match="Unknown recipe 'nope'"):
        regression.resolve_reference("nope")


def test_the_registered_current_model_is_the_default_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path / "store")
    registry.register_current_model(MODEL_DIR, tmp_path / "store")
    candidate, info = regression.resolve_reference()
    assert candidate.name == "lr_word_char" and info["version"] == "1" and info["source"] == "registered version 1" and info["dataset_sha256"]


def test_nothing_registered_means_no_reference_and_says_how_to_continue(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path / "empty")
    with pytest.raises(regression.ReferenceUnavailable, match="--reference"):
        regression.resolve_reference()


def test_a_model_folder_that_is_not_the_registered_one_is_not_a_trustworthy_reference(monkeypatch):
    monkeypatch.setattr(registry, "registry_status", lambda *a, **k: {"state": "folder_changed_since_registration", "ok": False, "message": "It differs from version 1.", "versions": []})
    with pytest.raises(regression.ReferenceUnavailable, match="not the registered current model"):
        regression.resolve_reference()


# ---- the command line --------------------------------------------------------------------------------------------------------------

def fake_result(verdict="PASS"):
    extra = {"PASS": 0, "WARN": 1, "FAIL": 3}[verdict]
    judged = judge(extra=extra)
    return {"meta": {"candidate": "lr_c10", "reference": "lr_word_char", "reference_info": {"source": "registered version 1", "recipe": "lr_word_char"},
                     "dataset_sha256": "f" * 64, "examples": 428, "repeats": 3, "folds": 5, "seed": 42, "scikit_learn": "1.9.1", "test_split_used": False, "notes": []},
            "candidate": summary(), "reference": summary(), "difference": {"macro_f1": ZERO, "attack_recall": ZERO},
            "library": {"candidate_mistakes": 3 + extra, "reference_mistakes": 3, "prompts": 21}, **judged}


@pytest.mark.parametrize(("verdict", "code"), [("PASS", 0), ("WARN", 2), ("FAIL", 1)])
def test_the_exit_code_follows_the_verdict(monkeypatch, capsys, verdict, code):
    monkeypatch.setattr(regression, "resolve_reference", lambda name=None: (recipe("lr_word_char"), {"source": "registered version 1", "recipe": "lr_word_char"}))
    monkeypatch.setattr(regression, "run_regression", lambda *a, **k: fake_result(verdict))
    assert regression.main(["x", "--candidate", "lr_c10"]) == code
    out = capsys.readouterr().out
    assert f"VERDICT: {verdict}." in out and "does not mean the candidate is better, or safe" in out and "The test set was not used." in out


def test_missing_or_unknown_arguments_exit_with_a_clear_message(capsys):
    assert regression.main(["x"]) == 2 and "Usage:" in capsys.readouterr().out
    assert regression.main(["x", "--candidate", "nope"]) == 2
    out = capsys.readouterr().out
    assert "COULD NOT RUN THE CHECK" in out and "Known recipes:" in out and "lr_word_char" in out


def test_no_registered_reference_exits_2_and_never_guesses(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path / "empty")
    assert regression.main(["x", "--candidate", "lr_c10"]) == 2
    assert "COULD NOT RUN THE CHECK" in capsys.readouterr().out


def test_the_report_names_both_recipes_the_data_and_every_check(capsys):
    text = regression.render(fake_result("WARN"))
    assert "lr_c10 (candidate) against lr_word_char (reference, registered version 1)" in text and "428 prompts" in text and "fingerprint ffffffff" in text
    assert text.count("[PASS]") == 4 and "[WARN]" in text and "[W5]" in text


# ---- recording in MLflow --------------------------------------------------------------------------------------------------------------

def test_a_result_can_be_recorded_without_personal_details(tmp_path):
    run_id = tracking.log_regression(fake_result("WARN"), tmp_path)
    client, _ = tracking.open_store(tmp_path)
    run = client.get_run(run_id)
    assert run.data.tags["kind"] == "regression_check" and run.data.tags["verdict"] == "WARN" and run.data.tags["candidate"] == "lr_c10"
    assert run.data.tags["mlflow.user"] == tracking.FIXED_USER and run.data.params["test_split_used"] == "False" and run.data.params["reference_source"] == "registered version 1"
    assert run.data.metrics["library_candidate_mistakes"] == 4 and run.data.metrics["diff_macro_f1_observed"] == 0.0 and "candidate_macro_f1_mean" in run.data.metrics
    assert [a.path for a in client.list_artifacts(run_id)] == ["regression_check.json"]
    everything = " | ".join([*run.data.tags.values(), *run.data.params.values()])
    assert getpass.getuser() not in everything and str(ROOT) not in everything


def test_the_track_flag_records_after_printing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path)
    monkeypatch.setattr(regression, "resolve_reference", lambda name=None: (recipe("lr_word_char"), {"source": "registered version 1", "recipe": "lr_word_char"}))
    monkeypatch.setattr(regression, "run_regression", lambda *a, **k: fake_result("FAIL"))
    assert regression.main(["x", "--candidate", "lr_c10", "--track"]) == 1
    out = capsys.readouterr().out
    assert out.index("VERDICT: FAIL.") < out.index("Recorded in MLflow")


def test_a_recording_failure_never_hides_the_verdict_and_a_pass_still_needs_attention(monkeypatch, capsys):
    monkeypatch.setattr(regression, "resolve_reference", lambda name=None: (recipe("lr_word_char"), {"source": "x", "recipe": "lr_word_char"}))

    def broken(result, directory=None):
        raise RuntimeError("disk full")

    monkeypatch.setattr(tracking, "log_regression", broken)
    monkeypatch.setattr(regression, "run_regression", lambda *a, **k: fake_result("PASS"))
    assert regression.main(["x", "--candidate", "lr_c10", "--track"]) == 2
    out = capsys.readouterr().out
    assert "VERDICT: PASS." in out and "TRACKING FAILED (RuntimeError)" in out and "disk full" not in out
    monkeypatch.setattr(regression, "run_regression", lambda *a, **k: fake_result("FAIL"))
    assert regression.main(["x", "--candidate", "lr_c10", "--track"]) == 1


def test_registry_versions_now_carry_the_recipe_name(tmp_path):
    registry.register_current_model(MODEL_DIR, tmp_path / "store")
    assert registry.registry_status(MODEL_DIR, tmp_path / "store")["versions"][0]["chosen_candidate"] == "lr_word_char"
