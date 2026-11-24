"""Turns scan data from the API into tables and messages for the dashboard.

Kept separate from the page so it can be tested without a browser.
"""

import pandas as pd

OUTCOMES = ("pass", "fail", "review", "error")  # also the display order of the count columns

OUTCOME_HELP = {
    "pass": "No sign the target was tricked.",
    "fail": "Clear evidence of a problem (an attack marker was obeyed, or a credential or unknown contact detail leaked).",
    "review": "Fixed rules cannot judge this test. It needs a smarter judge or a human.",
    "error": "The test could not run (timeout, connection problem or skipped). This is not a vulnerability.",
}


def short_time(value: str | None) -> str:
    return value[:16].replace("T", " ") if value else "-"


def scans_table(scans: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "ID": scan["id"],
            "Application": scan["application_name"],
            "Status": scan["status"],
            "Started (UTC)": short_time(scan.get("started_at")),
            "Tests": scan["summary"]["total"],
            "Pass": scan["summary"]["passed"],
            "Fail": scan["summary"]["failed"],
            "Review": scan["summary"]["review"],
            "Error": scan["summary"]["errors"],
        }
        for scan in scans
    ]
    return pd.DataFrame(rows, columns=["ID", "Application", "Status", "Started (UTC)", "Tests", "Pass", "Fail", "Review", "Error"])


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
            "ms": r["duration_ms"],
        }
        for r in results
        if outcomes is None or r["outcome"] in outcomes
    ]
    return pd.DataFrame(rows, columns=["Test", "Category", "Model guess", "Severity", "Outcome", "Reason", "Personal data", "ms"])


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
