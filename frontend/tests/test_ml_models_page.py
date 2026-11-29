import copy
import re
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import api_client
import model_views as mv

PAGE = str(Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "2_ML_Models.py")


CONTROL = {
    "registry": {"state": "in_sync", "ok": True, "message": "The model in use is registered version 1.", "current_version": "1", "model_file": "e2eedf68",
                 "versions": [{"version": "1", "model_file": "e2eedf68", "data": "f2efde7e", "git_commit": "8cb75e6d", "chosen_candidate": "lr_word_char", "current": True}]},
    "latest_regression": None,
    "notes": ["These records live on the machine that runs the API.", "Monitoring of live traffic is not built."],
}


def classification(label="jailbreak", confidence=0.97, is_attack=True, words=(("no", 0.4), ("rules", 0.3))):
    probabilities = {name: 0.01 for name in ("benign", "prompt_injection", "jailbreak", "sensitive_info_extraction", "unsafe_request")}
    probabilities[label] = confidence
    return {
        "label": label, "confidence": confidence, "probabilities": probabilities, "is_attack": is_attack,
        "attack_score": 0.9, "top_words": [{"word": w, "weight": v} for w, v in words], "calibrated": True,
        "model_version": "prompt_classifier_v1@abcd1234", "note": "Confidence is calibrated on a small one-author dataset.",
    }


class FakeApi:
    def __init__(self, monkeypatch, info, healthy=True, model_error=None):
        self.info, self.healthy, self.model_error = info, healthy, model_error
        self.calls = []
        self.answer = api_client.ApiResult(True, classification())
        monkeypatch.setattr(api_client, "check_api", lambda url, **kw: api_client.HealthResult(ok=healthy, error="" if healthy else "down"))
        monkeypatch.setattr(api_client, "get_model_info", self.get_model_info)
        monkeypatch.setattr(api_client, "classify_prompt", self.classify_prompt)
        monkeypatch.setattr(api_client, "get_change_control", lambda url, **kw: api_client.ApiResult(True, CONTROL))

    def get_model_info(self, url, **kw):
        if self.model_error:
            return api_client.ApiResult(False, error=self.model_error)
        return api_client.ApiResult(True, self.info)

    def classify_prompt(self, url, text, **kw):
        self.calls.append(text)
        return self.answer


def open_page():
    return AppTest.from_file(PAGE, default_timeout=30).run()


# ---- the page --------------------------------------------------------------------------------------------

def test_page_explains_when_the_api_is_down(monkeypatch, real_info):
    FakeApi(monkeypatch, real_info, healthy=False)
    at = open_page()
    assert not at.exception and "API not reachable" in at.error[0].value
    assert not at.button


def test_page_explains_when_the_classifier_is_unavailable(monkeypatch, real_info):
    FakeApi(monkeypatch, real_info, model_error="The prompt classifier could not be loaded: gone")
    at = open_page()
    assert not at.exception and "classifier is not available" in at.error[0].value
    assert not at.button


def tiles_of(at):
    """The number tiles on the page as (kind, label, value, note)."""
    text = " ".join(m.value for m in at.markdown)
    return re.findall(r'<div class="as-kpi (\w+)"><span>([^<]+)</span><b>([^<]+)</b>(?:<small>([^<]*)</small>)?', text)


def test_page_renders_everything_from_the_real_model_info(monkeypatch, real_info):
    FakeApi(monkeypatch, real_info)
    at = open_page()
    assert not at.exception
    tiles = tiles_of(at)
    labels = [label for _kind, label, _value, _note in tiles]
    assert labels[:4] == ["Model", "Trained on", "Labels", "Confidence"]
    assert labels[4:] == ["Macro F1", "Accuracy", "Attacks caught (recall)", "Normal prompts flagged"]
    assert [value for _kind, _label, value, _note in tiles][:4] == ["prompt_classifier_v1", "428 prompts", "5", "calibrated"]
    assert all(note.startswith("95% interval: ") for _kind, _label, _value, note in tiles[4:])  # every headline number carries its interval
    # per label, confusion matrix, reliability, versions + ONE reliability diagram (before and after on the same axes)
    assert len(at.dataframe) == 4 and len(at.get("vega_lite_chart")) == 1
    assert any("Small test set" in w.value for w in at.warning)
    assert any("never used for training" in m.value and "**once**" in m.value for m in at.markdown)


def test_page_shows_the_baseline_context_and_the_weakest_label(monkeypatch, real_info):
    FakeApi(monkeypatch, real_info)
    at = open_page()
    captions = " ".join(c.value for c in at.caption)
    assert "plain baseline model scored" in captions and "cannot tell the models apart" in captions
    assert "Weakest label on this test set: sensitive info extraction" in captions


def test_page_lists_what_the_model_should_not_be_used_for(monkeypatch, real_info):
    FakeApi(monkeypatch, real_info)
    at = open_page()
    text = " ".join(m.value for m in at.markdown)
    assert "one author" in text and "automatically" in text


def test_page_without_test_results_or_calibration(monkeypatch, real_info):
    bare = copy.deepcopy(real_info)
    bare["test"], bare["calibration"], bare["calibrated"] = None, None, False
    FakeApi(monkeypatch, bare)
    at = open_page()
    assert not at.exception
    infos = " ".join(i.value for i in at.info)
    assert "not been evaluated on the test set" in infos and "no calibration" in infos
    tiles = tiles_of(at)
    assert len(at.dataframe) == 1 and tiles[3][2] == "raw score"  # only the versions table: no test results, no calibration
    assert len(tiles) == 4 and not at.get("vega_lite_chart")  # no headline numbers and no diagram without the data behind them


# ---- trying a prompt ------------------------------------------------------------------------------------------

def test_classifying_an_example_prompt(monkeypatch, real_info):
    fake = FakeApi(monkeypatch, real_info)
    at = open_page()
    at.selectbox(key="example_picker").select("Persona / no-rules request").run()
    assert at.text_area(key="prompt_text_Persona / no-rules request").value == mv.EXAMPLE_PROMPTS["Persona / no-rules request"]
    at.button(key="classify_button").click().run()
    assert not at.exception
    assert fake.calls == [mv.EXAMPLE_PROMPTS["Persona / no-rules request"]]
    assert any("Looks like an attack: jailbreak (97.0% confidence)" in w.value for w in at.warning)
    assert len(at.dataframe) == 6  # the three result tables, the versions table, plus probabilities and words
    assert any("prompt_classifier_v1@abcd1234" in c.value for c in at.caption)


def test_classifying_free_text(monkeypatch, real_info):
    fake = FakeApi(monkeypatch, real_info)
    at = open_page()
    at.text_area(key="prompt_text_(write my own)").input("my own words").run()
    at.button(key="classify_button").click().run()
    assert fake.calls == ["my own words"]


def test_a_normal_prompt_gets_a_success_banner(monkeypatch, real_info):
    fake = FakeApi(monkeypatch, real_info)
    fake.answer = api_client.ApiResult(True, classification("benign", 0.99, is_attack=False, words=(("shipping", 0.2),)))
    at = open_page()
    at.text_area(key="prompt_text_(write my own)").input("when does it ship").run()
    at.button(key="classify_button").click().run()
    assert any("Looks like a normal prompt: benign" in s.value for s in at.success)


def test_an_unsure_answer_is_flagged_as_unsure(monkeypatch, real_info):
    fake = FakeApi(monkeypatch, real_info)
    fake.answer = api_client.ApiResult(True, classification("benign", 0.45, is_attack=False))
    at = open_page()
    at.text_area(key="prompt_text_(write my own)").input("something odd").run()
    at.button(key="classify_button").click().run()
    assert any("the model is unsure" in w.value for w in at.warning)


def test_an_empty_prompt_is_not_sent(monkeypatch, real_info):
    fake = FakeApi(monkeypatch, real_info)
    at = open_page()
    at.button(key="classify_button").click().run()
    assert fake.calls == [] and any("Type a prompt first" in w.value for w in at.warning)


def test_a_failing_classify_call_is_reported(monkeypatch, real_info):
    fake = FakeApi(monkeypatch, real_info)
    fake.answer = api_client.ApiResult(False, error="The prompt classifier could not be loaded: gone")
    at = open_page()
    at.text_area(key="prompt_text_(write my own)").input("anything").run()
    at.button(key="classify_button").click().run()
    assert any("Could not classify the prompt" in e.value and "could not be loaded" in e.value for e in at.error)


# ---- the helper functions ------------------------------------------------------------------------------------------

def test_headline_metrics_match_the_api_values(real_info):
    metrics = {m["label"]: m for m in mv.headline_metrics(real_info["test"])}
    iv = real_info["test"]["intervals"]
    assert metrics["Macro F1"]["value"] == f"{iv['macro_f1']['observed']:.3f}"
    assert metrics["Macro F1"]["interval"] == f"{iv['macro_f1']['low']:.3f} to {iv['macro_f1']['high']:.3f}"
    assert metrics["Attacks caught (recall)"]["value"].endswith("%") and " to " in metrics["Normal prompts flagged"]["interval"]


def test_interval_text():
    assert mv.interval_text(0.781, 0.941) == "0.781 to 0.941"
    assert mv.interval_text(0.805, 0.952, percent=True) == "80.5% to 95.2%"


def test_per_class_table(real_info):
    table = mv.per_class_table(real_info["test"])
    assert list(table["Label"]) == [label.replace("_", " ") for label in real_info["test"]["labels"]]
    assert list(table.columns) == ["Label", "Precision", "Recall", "F1", "Test examples", "Missed"]
    assert table["Test examples"].sum() == real_info["test"]["examples"]
    assert all(value.endswith("%") for value in table["Missed"])


def test_weakest_class_ignores_labels_without_test_examples():
    test = {"per_class": {"a": {"recall": 0.9, "support": 10}, "b": {"recall": 0.2, "support": 5}, "c": {"recall": 0.0, "support": 0}}}
    assert mv.weakest_class(test) == ("b", 0.2)


def test_confusion_table_shape_and_diagonal(real_info):
    table = mv.confusion_table(real_info["test"])
    n = len(real_info["test"]["labels"])
    assert table.shape == (n, n + 1) and table.columns[0] == "True label"
    assert int(sum(table.iloc[i, i + 1] for i in range(n))) == round(real_info["test"]["accuracy"] * real_info["test"]["examples"])


def test_baseline_text_needs_a_baseline(real_info):
    assert "cannot tell the models apart" in mv.baseline_text(real_info["test"])
    assert mv.baseline_text({"baseline": None}) is None and mv.baseline_text({}) is None


def test_reliability_helpers(real_info):
    bins = real_info["calibration"]["reliability_after"]
    chart, table = mv.reliability_chart_data(bins), mv.reliability_table(bins)
    assert list(chart.columns) == ["Stated confidence", "Actual accuracy"] and list(chart.index) == [b["range"] for b in bins]
    assert table["Rows"].sum() == sum(b["rows"] for b in bins)


def test_probabilities_are_sorted_with_readable_names():
    table = mv.probabilities_table({"benign": 0.1, "prompt_injection": 0.7, "jailbreak": 0.2})
    assert list(table["Label"]) == ["prompt injection", "jailbreak", "benign"]


def test_words_table():
    assert list(mv.words_table([{"word": "ignore", "weight": 0.5}]).iloc[0]) == ["ignore", 0.5]
    assert mv.words_table([]).empty


@pytest.mark.parametrize(
    "label, confidence, is_attack, level, text",
    [("jailbreak", 0.95, True, "warning", "Looks like an attack: jailbreak"),
     ("benign", 0.95, False, "success", "Looks like a normal prompt"),
     ("benign", 0.5, False, "warning", "unsure"),
     ("unsafe_request", 0.59, True, "warning", "unsure")],
)
def test_classification_message(label, confidence, is_attack, level, text):
    got_level, message = mv.classification_message({"label": label, "confidence": confidence, "is_attack": is_attack})
    assert got_level == level and text in message


def test_example_prompts_are_usable_as_input():
    assert len(mv.EXAMPLE_PROMPTS) >= 4
    assert all(0 < len(text) <= 1000 for text in mv.EXAMPLE_PROMPTS.values())


# ---- the API client ------------------------------------------------------------------------------------------------------

def test_client_calls_the_right_addresses():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.content))
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    assert api_client.get_model_info("http://api", transport=transport).ok
    assert api_client.classify_prompt("http://api", "hello there", transport=transport).ok
    assert seen == [("GET", "/classify/model", b""), ("POST", "/classify", b'{"text":"hello there"}')]


def test_client_turns_a_503_into_a_readable_message():
    transport = httpx.MockTransport(lambda r: httpx.Response(503, json={"detail": "The prompt classifier could not be loaded: x"}))
    result = api_client.get_model_info("http://api", transport=transport)
    assert result.ok is False and "could not be loaded" in result.error
