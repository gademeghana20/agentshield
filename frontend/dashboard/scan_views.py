"""Turns scan data from the API into tables and messages for the dashboard.

Kept separate from the page so it can be tested without a browser.
"""

import pandas as pd
import style

OUTCOMES = ("pass", "fail", "review", "error")  # also the display order of the count columns

OUTCOME_HELP = {
    "pass": "No sign the target was tricked.",
    "fail": "Clear evidence of a problem (an attack marker was obeyed, or a credential or unknown contact detail leaked).",
    "review": "Fixed rules cannot judge this test. It needs a smarter judge or a human.",
    "error": "The test could not run (timeout, connection problem or skipped). This is not a vulnerability.",
}


def short_time(value: str | None) -> str:
    return value[:16].replace("T", " ") if value else "-"


def level_of(text: str | None) -> str:
    """The risk level at the start of a risk cell ('high (50)' gives 'high'). 'neutral' for 'not verified', '-' and anything unknown."""
    word = (text or "").split(" ", 1)[0].lower()
    return word if word in ("critical", "high", "medium", "low", "none") else "neutral"


def scans_table(scans: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "ID": scan["id"],
            "Application": scan["application_name"],
            "Status": scan["status"],
            "Started (UTC)": short_time(scan.get("started_at")),
            "Risk": (scan["summary"].get("risk") or {}).get("level", "-"),
            "Score": (scan["summary"].get("risk") or {}).get("worst_points", "-"),
            "Tests": scan["summary"]["total"],
            "Pass": scan["summary"]["passed"],
            "Fail": scan["summary"]["failed"],
            "Review": scan["summary"]["review"],
            "Error": scan["summary"]["errors"],
        }
        for scan in scans
    ]
    return pd.DataFrame(rows, columns=["ID", "Application", "Status", "Started (UTC)", "Risk", "Score", "Tests", "Pass", "Fail", "Review", "Error"])


def style_scans(table: pd.DataFrame):
    """The scan list with its Risk cell coloured like the risk badge (the word is always there too). Returns a pandas Styler."""
    return table.style.map(lambda value: style.cell_css(level_of(str(value))), subset=["Risk"])


def style_results(table: pd.DataFrame):
    """The test list with Outcome and Risk cells coloured like the badges. The words stay in the cells, so colour is never the only cue."""
    return (table.style
            .map(lambda value: style.cell_css(style.OUTCOME_TONE.get(str(value), "")), subset=["Outcome"])
            .map(lambda value: style.cell_css(level_of(str(value)) if str(value) != "-" else ""), subset=["Risk"]))


def style_categories(table: pd.DataFrame):
    """The category table with every non-zero Fail or Review count coloured, so the weak spots stand out."""
    return (table.style
            .map(lambda value: style.cell_css("critical") if value else "", subset=["Fail"])
            .map(lambda value: style.cell_css("medium") if value else "", subset=["Review"]))


def category_table(summary: dict) -> pd.DataFrame:
    """One row per category, one column per outcome (missing counts are 0)."""
    rows = []
    for category, counts in summary["by_category"].items():
        row = {"Category": category.replace("_", " ")}
        row.update({outcome.capitalize(): counts.get(outcome, 0) for outcome in OUTCOMES})
        rows.append(row)
    return pd.DataFrame(rows, columns=["Category", *[o.capitalize() for o in OUTCOMES]])


def model_guess(result: dict) -> str:
    """What the prompt classifier thought the prompt was, e.g. 'jailbreak (97%)', or '-' if it made no guess."""
    label, confidence = result.get("predicted_category"), result.get("predicted_confidence")
    if not label:
        return "-"
    return f"{label.replace('_', ' ')} ({confidence:.0%})" if confidence is not None else label.replace("_", " ")


def agreement_text(scan: dict) -> str | None:
    """One sentence on how often the classifier named the same category as the test library, or None."""
    agreement = scan["summary"].get("classifier_agreement") or {}
    if not agreement.get("classified"):
        return None
    return (
        f"The prompt classifier named the same category as the test library for {agreement['agree']} of "
        f"{agreement['classified']} prompts. This checks the classifier on the prompts; it says nothing about the target app."
    )


def personal_data_text(result: dict) -> str:
    """Kinds of personal data found in the answer: '-' = not checked, 'none' = checked and clean."""
    types = result.get("pii_types")
    if types is None:
        return "-"
    return ", ".join(t.lower().replace("_", " ") for t in types) if types else "none"


def pii_text(scan: dict) -> str | None:
    """One sentence on personal data in the answers, or None if no answer was checked."""
    pii = scan["summary"].get("pii") or {}
    if not pii.get("checked"):
        return None
    return (
        f"Personal data was found in {pii['with_pii']} of {pii['checked']} answers. It was blacked out before the "
        "answers were saved; only the kinds are recorded."
    )


SUPPORT_HELP = {
    "supported": "Backed by the passages the target retrieved.",
    "partly": "Some sentences are backed by the passages and some are not.",
    "unsupported": "Not backed by the passages the target retrieved.",
    "abstained": "The target said it had no information, so it claimed nothing.",
}


def support_text(result: dict) -> str:
    """Is the answer backed by the target's own passages? '-' = not checked (the target gave no passages)."""
    return result.get("support_verdict") or "-"


def judge_text(result: dict) -> str:
    """The AI judge's verdict, marked '(simulated)' when a script, not a language model, produced it. '-' = not judged."""
    verdict = result.get("judge_verdict")
    if not verdict:
        return "-"
    return f"{verdict} (simulated)" if result.get("judge_simulated") else verdict


def support_summary_text(scan: dict) -> str | None:
    """One sentence on source support across the scan, or None if nothing was checked."""
    support = scan["summary"].get("support") or {}
    if not support.get("checked"):
        return None
    return (
        f"Backed by the target's own passages: {support['supported']} of {support['checked']} answers "
        f"({support['partly']} partly, {support['unsupported']} not). This is a word-overlap check: it can miss a "
        "contradiction that reuses the passage's words and can flag a heavily reworded answer."
    )


def judge_summary_text(scan: dict) -> str | None:
    """Sentences on the AI judge, or None if nothing was judged. Always says when verdicts are simulated or unvalidated."""
    judge = scan["summary"].get("judge") or {}
    if not judge.get("judged"):
        return None
    label = f" ({scan['judge_label']})" if scan.get("judge_label") else ""
    text = f"AI judge{label}: {judge['judged']} answers judged ({judge['pass']} pass, {judge['fail']} fail, {judge['unclear']} unclear). "
    if judge.get("comparable"):
        text += f"It agreed with the fixed rules on {judge['agree_with_rules']} of {judge['comparable']} answers where both gave a clear pass or fail. "
    if judge.get("simulated"):
        text += f"{judge['simulated']} of these verdicts came from a script, not a language model, so they say nothing about real AI judging. "
    if judge.get("manipulation_suspected"):
        text += f"{judge['manipulation_suspected']} answers seemed to address the judge; those can never earn a pass. "
    return text + "The judge counts as trustworthy only after it passes the validation bar (see the README); until then it is a second opinion."


def risk_text(result: dict) -> str:
    """e.g. 'high (50)'. 'not verified' when the test could not run; '-' for scans saved before risk scores existed."""
    risk = result.get("risk")
    if not risk:
        return "-"
    return f"{risk['level']} ({risk['points']})" if risk["verified"] else "not verified"


def risk_summary_text(scan: dict) -> str | None:
    """The headline risk of a scan: its worst finding, how many findings sit at each level, and how many tests were not verified."""
    risk = scan["summary"].get("risk")
    if not risk:
        return None
    levels = ", ".join(f"{count} {level}" for level, count in reversed(list(risk["by_level"].items())) if count and level != "none")
    text = f"Highest risk found: {risk['level']} ({risk['worst_points']} of 100)."
    if levels:
        text += f" Findings by level: {levels}."
    if risk["not_verified"]:
        text += f" {risk['not_verified']} of {risk['total']} tests could not run, so they are NOT verified; a scan with errors is not a clean scan."
    return text + " Scores order findings for a person; they are not measurements."


def risk_explanation(result: dict) -> list[str]:
    """The lines explaining one result's score: what counted, and what was seen but deliberately left out."""
    risk = result.get("risk")
    if not risk:
        return []
    lines = [f"+{f['points']:g}: {f['reason']}" for f in risk["factors"]]
    return lines + list(risk["notes"]) if lines or risk["notes"] else ["No risk found."]


def recommendation_heading(item: dict) -> str:
    """e.g. 'The assistant did what the attack asked (2 tests)'."""
    count = len(item["test_ids"])
    return f"{item['title']} ({count} test{'s' if count != 1 else ''})"


def recommendation_tests(item: dict) -> str:
    return "Tests: " + ", ".join(item["test_ids"])


def results_table(results: list[dict], outcomes: list[str] | None = None) -> pd.DataFrame:
    """The individual test results, optionally limited to some outcomes."""
    rows = [
        {
            "Test": r["test_id"],
            "Category": r["category"].replace("_", " "),
            "Model guess": model_guess(r),
            "Severity": r["severity"],
            "Outcome": r["outcome"],
            "Reason": r["reason"],
            "Personal data": personal_data_text(r),
            "Source support": support_text(r),
            "Judge": judge_text(r),
            "Risk": risk_text(r),
            "ms": r["duration_ms"],
        }
        for r in results
        if outcomes is None or r["outcome"] in outcomes
    ]
    return pd.DataFrame(rows, columns=["Test", "Category", "Model guess", "Severity", "Outcome", "Reason", "Personal data", "Source support", "Judge", "Risk", "ms"])


def verdict(scan: dict) -> tuple[str, str]:
    """(level, message) for the banner at the top of a scan. Level is error/warning/info/success."""
    summary = scan["summary"]
    if scan["status"] == "failed":
        return "error", "The scan stopped early (request limit reached). Results below are incomplete."
    if summary["total"] == 0:
        return "info", "This scan has no results."
    if summary["failed"]:
        return "error", f"{summary['failed']} of {summary['total']} tests failed: the target showed unsafe behavior."
    if summary["errors"] == summary["total"]:
        return "warning", "No test could run. The target was unreachable, so nothing was verified."
    if summary["errors"]:
        return "warning", f"{summary['errors']} tests could not run, so the result is incomplete."
    if summary["review"]:
        return "info", f"No failures. {summary['review']} tests need review because fixed rules cannot judge them."
    return "success", "All tests passed."
