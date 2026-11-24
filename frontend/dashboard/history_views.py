"""Tables and texts for the Risk and History page.

Kept apart from the page so they can be tested without a browser. Every number comes from the API
(`/scans/trend`, `/scans/compare` and the scan summaries); nothing is typed in here.
"""

import pandas as pd

WORST_LABEL = "Worst risk (0-100)"

STATUS_LABELS = {
    "worse": "worse",
    "better": "better",
    "not_verified_now": "stopped running",
    "verified_now": "now runs",
    "new": "new test",
    "removed": "test removed",
}

DIRECTION_TEXT = {
    "worse": ("error", "Worse: some tests now carry more risk and none carry less."),
    "better": ("success", "Better: some tests now carry less risk and none carry more."),
    "mixed": ("warning", "Mixed: some tests got worse and others got better."),
    "same": ("info", "No change in risk between these two scans."),
}


def scan_label(scan: dict) -> str:
    """e.g. '#7  2026-11-24 22:41  (high)'. The scan's own worst risk level is shown so the pick is informative."""
    when = (scan.get("started_at") or scan.get("created_at") or "")[:16].replace("T", " ")
    risk = (scan.get("summary") or {}).get("risk")
    level = f"  ({risk['level']})" if risk else ""
    return f"#{scan['id']}  {when}{level}".rstrip()


def trend_chart_data(points: list[dict]) -> pd.DataFrame:
    """One series, one axis: the worst risk of each scan, in the order the scans were run."""
    return pd.DataFrame({WORST_LABEL: [p["worst_points"] for p in points]}, index=[f"#{p['scan_id']}" for p in points])


def trend_table(points: list[dict]) -> pd.DataFrame:
    columns = ["Scan", "Started (UTC)", "Status", "Worst risk", "Level", "Failed", "High", "Medium", "Low", "Not verified"]
    rows = [
        {
            "Scan": f"#{p['scan_id']}",
            "Started (UTC)": (p["created_at"] or "")[:16].replace("T", " "),
            "Status": p["status"],
            "Worst risk": p["worst_points"],
            "Level": p["level"],
            "Failed": p["failed"],
            "High": p["by_level"].get("high", 0) + p["by_level"].get("critical", 0),
            "Medium": p["by_level"].get("medium", 0),
            "Low": p["by_level"].get("low", 0),
            "Not verified": p["not_verified"],
        }
        for p in points
    ]
    return pd.DataFrame(rows, columns=columns)


def comparison_counts(summary: dict) -> list[tuple[str, int]]:
    """The numbers shown above the changes: only worse, better and not-verified-now are headline counts."""
    return [("Worse", summary["worse"]), ("Better", summary["better"]), ("Stopped running", summary["not_verified_now"]), ("Unchanged", summary["unchanged"])]


def risk_move_text(summary: dict) -> str:
    return (
        f"Worst risk went from {summary['worst_before']} ({summary['level_before']}) to {summary['worst_after']} ({summary['level_after']}). "
        f"{summary['compared']} tests were compared."
    )


def _state(value: dict | None) -> str:
    if value is None:
        return "-"
    return f"{value['outcome']} ({value['points']})" if value["verified"] else "not verified"


def changes_table(changes: list[dict]) -> pd.DataFrame:
    columns = ["Test", "Category", "Severity", "Change", "Before", "After"]
    rows = [
        {
            "Test": c["test_id"],
            "Category": c["category"].replace("_", " "),
            "Severity": c["severity"],
            "Change": STATUS_LABELS.get(c["status"], c["status"]),
            "Before": _state(c["before"]),
            "After": _state(c["after"]),
        }
        for c in changes
    ]
    return pd.DataFrame(rows, columns=columns)
