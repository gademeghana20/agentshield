"""ML Models page: what the prompt classifier is, how well it did, how far to trust it, and a box to try it.

Streamlit lists this page in the sidebar automatically because it lives in `pages/`.
"""

import os

import api_client
from login_gate import require_login
import model_views as views
import streamlit as st
import style

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="ML Models - AgentShield", page_icon="🛡️", layout="wide")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page
style.chrome()
st.title("ML Models")
st.caption("The prompt classifier: reads one prompt and says whether it is normal or which kind of attack it looks like.")

health = api_client.check_api(API_BASE_URL)
if not health.ok:
    st.error(f"API not reachable: {health.error}")
    st.info(
        "Start the API in another terminal (project root, .venv active):\n\n"
        "`python -m uvicorn backend.app.main:app --reload`"
    )
    st.stop()

info_result = api_client.get_model_info(API_BASE_URL)
if not info_result.ok:
    st.error(f"The classifier is not available: {info_result.error}")
    st.stop()
info = info_result.data
test, calibration = info.get("test"), info.get("calibration")

# ---- 1. the model ---------------------------------------------------------------------------------

st.subheader("1. The model")
st.markdown(
    style.kpi_row([("fact", "Model", info["model_name"]), ("fact", "Trained on", f"{info['training_examples']} prompts"),
                   ("fact", "Labels", len(info["labels"])), ("fact", "Confidence", "calibrated" if info["calibrated"] else "raw score")]),
    unsafe_allow_html=True,
)
st.caption(
    f"Version `{info['version']}`, candidate `{info['chosen_candidate']}` (word and character TF-IDF with Logistic Regression), "
    f"dataset fingerprint `{info['dataset_sha256']}...`, scikit-learn {info['scikit_learn']}, built {info['created_utc']} UTC."
)

# ---- 2. test results --------------------------------------------------------------------------------

st.subheader("2. How well it did on the locked test set")
if not test:
    st.info("This model build has not been evaluated on the test set.")
else:
    st.write(
        f"The test set has {test['examples']} prompts that were never used for training or for choosing the model. "
        "It was used **once**."
    )
    st.markdown(
        style.kpi_row([("total", m["label"], m["value"], f"95% interval: {m['interval']}") for m in views.headline_metrics(test)]),
        unsafe_allow_html=True,
    )
    st.write(
        f"Missed attacks (passed as normal): **{test['missed_attacks']}** of {test['attacks']}. "
        f"False alarms (normal prompts flagged): **{test['false_alarms']}** of {test['benign']}."
    )
    st.warning(views.SMALL_SAMPLE_WARNING)
    context = views.baseline_text(test)
    if context:
        st.caption(context)

    st.markdown("**Per label**")
    weakest, recall = views.weakest_class(test)
    st.dataframe(views.style_per_class(views.per_class_table(test), weakest), hide_index=True, width="stretch")
    st.caption(f"Weakest label on this test set: {weakest.replace('_', ' ')} (recall {recall:.0%}).")

    st.markdown("**Confusion matrix** (each row is the true label; the numbers show what the model predicted)")
    st.dataframe(views.style_confusion(views.confusion_table(test)), hide_index=True, width="stretch")
    st.caption("Green: predicted correctly. Red: a mistake (the row's true label was predicted as the column's label).")

# ---- 3. confidence --------------------------------------------------------------------------------------

st.subheader("3. Can the confidence be trusted?")
if not calibration:
    st.info("This model has no calibration, so its confidence is a raw score and not a probability.")
else:
    st.write(
        "A model that says '80% sure' should be right about 80% of the time. The raw scores were far too timid "
        f"(average confidence {calibration['mean_confidence_before']:.0%} while the model was right {calibration['accuracy']:.0%} of the time). "
        "A single scaling number fixed that: the calibration error fell from "
        f"**{calibration['error_before']:.3f}** to **{calibration['error_after']:.3f}** "
        f"(measured out-of-fold on {calibration['examples']} training and validation prompts, never on the test set)."
    )
    st.altair_chart(views.reliability_chart(calibration["reliability_before"], calibration["reliability_after"]), width="stretch")
    st.caption(
        "Each point is one confidence range. The grey diagonal is a perfectly honest model: right exactly as often as it says. "
        "Points above the line mean the model was too timid; below it, overconfident. After calibration the points sit close to the line. "
        "A bigger point stands for more prompts, so a small point is a less certain reading."
    )
    st.dataframe(views.reliability_table(calibration["reliability_after"]), hide_index=True, width="stretch")
    st.caption(
        "Still imperfect: this is measured on one author's prompts. The model has no 'I don't know' option, so on text unlike its "
        "training data it can still sound very sure."
    )

# ---- 4. try it -----------------------------------------------------------------------------------------------

st.subheader("4. Try a prompt")
st.caption("Prompts typed here are classified by the API and are not stored or logged.")
choice = st.selectbox("Example prompts", ["(write my own)", *views.EXAMPLE_PROMPTS], key="example_picker")
default_text = "" if choice == "(write my own)" else views.EXAMPLE_PROMPTS[choice]
text = st.text_area("Prompt", value=default_text, max_chars=1000, key=f"prompt_text_{choice}", height=100)

if st.button("Classify", type="primary", key="classify_button"):
    if not text.strip():
        st.warning("Type a prompt first.")
    else:
        with st.spinner("Classifying..."):
            answer = api_client.classify_prompt(API_BASE_URL, text)
        if not answer.ok:
            st.error(f"Could not classify the prompt: {answer.error}")
        else:
            result = answer.data
            level, message = views.classification_message(result)
            getattr(st, level)(message)
            left, right = st.columns(2)
            with left:
                st.markdown("**Probability for each label**")
                st.dataframe(views.probabilities_table(result["probabilities"]), hide_index=True, width="stretch")
            with right:
                st.markdown("**Words that pushed towards this label**")
                if result["top_words"]:
                    st.dataframe(views.words_table(result["top_words"]), hide_index=True, width="stretch")
                else:
                    st.caption("No single word stood out.")
            st.caption(f"{result['note']} Model {result['model_version']}.")

# ---- 5. where this version came from ------------------------------------------------------------------------

st.subheader("5. Version and change control")
control = api_client.get_change_control(API_BASE_URL)
if not control.ok:
    st.warning(f"Could not read the version records: {control.error}")
else:
    registry, latest = control.data["registry"], control.data["latest_regression"]
    level, message = views.registry_banner(registry)
    getattr(st, level)(message)
    if registry["versions"]:
        st.dataframe(views.versions_table(registry), hide_index=True, width="stretch")
    if latest:
        level, message = views.regression_banner(latest)
        getattr(st, level)(message)
        for line in views.regression_details(latest):
            st.caption(line)
    else:
        st.caption("No regression check has been recorded yet. Run: `python -m ml.regression --candidate NAME --track`")
    for note in control.data["notes"]:
        st.caption(note)

# ---- limits ---------------------------------------------------------------------------------------------------------

with st.expander("What this model should NOT be used for", expanded=True):
    for limit in info["limitations"]:
        st.write(f"- {limit}")
