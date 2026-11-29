"""Tables and texts for the Risk and History page.

Kept apart from the page so they can be tested without a browser. Every number comes from the API
(`/scans/trend`, `/scans/compare` and the scan summaries); nothing is typed in here.
"""

import altair as alt
import pandas as pd
import style

WORST_LABEL = "Worst risk (0-100)"

STATUS_LABELS = {
    "worse": "worse",
    "better": "better",
    "not_verified_now": "stopped running",
    "verified_now": "now runs",
    "new": "new test",
    "removed": "test removed",
}

# The level bands of the 0-100 score, drawn behind the trend line: (level, from, to). They must match security.risk.scoring.LEVEL_FLOORS
# (low 1, medium 20, high 40, critical 70); a test checks it, because the dashboard does not import the backend.
RISK_BANDS = (("none", 0, 1), ("low", 1, 20), ("medium", 20, 40), ("high", 40, 70), ("critical", 70, 100))

# how each kind of change is coloured in the changes table (the word stays in the cell too)
CHANGE_TONE = {"worse": "critical", "better": "none", "stopped running": "medium", "now runs": "low", "new test": "neutral", "test removed": "neutral"}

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


def latest_by_application(scans: list[dict]) -> dict[int, dict]:
    """The newest scan of each application (the one with the highest id), keyed by application id."""
    latest: dict[int, dict] = {}
    for scan in scans:
        if scan["application_id"] not in latest or scan["id"] > latest[scan["application_id"]]["id"]:
            latest[scan["application_id"]] = scan
    return latest


def overview_rows(applications: list[dict], scans: list[dict]) -> list[dict]:
    """One row per scanned application for the comparison bars: its latest scan's worst risk, worst first. A scan saved before risk scores existed has no bar length."""
    latest = latest_by_application(scans)
    rows = []
    for application in applications:
        scan = latest.get(application["id"])
        if scan is None:
            continue
        summary = scan.get("summary") or {}
        risk = summary.get("risk")
        counts = f"{summary.get('failed', 0)} failed · {summary.get('review', 0)} to review · scan #{scan['id']}"
        if risk:
            rows.append({"name": application["name"], "level": risk["level"], "points": risk["worst_points"], "detail": counts})
        else:
            rows.append({"name": application["name"], "level": "neutral", "points": 0, "detail": f"scanned before risk scores existed · scan #{scan['id']}"})
    return sorted(rows, key=lambda row: (-row["points"], row["name"]))


def trend_chart(points: list[dict]) -> alt.LayerChart:
    """The worst risk of each scan as a line with one point per scan, coloured by level, over the level bands (so 'high' means something)."""
    data = pd.DataFrame({"Scan": [f"#{p['scan_id']}" for p in points], WORST_LABEL: [p["worst_points"] for p in points], "Level": [p["level"] for p in points]})
    bands = pd.DataFrame([{"level": name, "low": low, "high": high, "mid": (low + high) / 2, "label": name.capitalize() if name != "none" else ""} for name, low, high in RISK_BANDS])
    names = [name for name, _, _ in RISK_BANDS]
    tints = [style.LEVEL_COLORS[name][0] for name in names]
    scale_y = alt.Scale(domain=[0, 100], nice=False)
    background = alt.Chart(bands).mark_rect(opacity=0.85).encode(
        y=alt.Y("low:Q", scale=scale_y, title=WORST_LABEL), y2="high:Q", color=alt.Color("level:N", scale=alt.Scale(domain=names, range=tints), legend=None))
    labels = alt.Chart(bands).mark_text(align="left", baseline="middle", dx=6, fontSize=11, color="#5B6B86").encode(y=alt.Y("mid:Q", scale=scale_y), text="label:N", x=alt.value(0))
    line = alt.Chart(data).mark_line(color="#2A5BD7", strokeWidth=2).encode(x=alt.X("Scan:N", sort=None, title="Scan", axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{WORST_LABEL}:Q", scale=scale_y))
    dots = alt.Chart(data).mark_point(filled=True, size=110, stroke="white", strokeWidth=1.5, opacity=1).encode(
        x=alt.X("Scan:N", sort=None), y=alt.Y(f"{WORST_LABEL}:Q", scale=scale_y),
        color=alt.Color("Level:N", scale=alt.Scale(domain=list(style.LEVEL_ACCENT), range=list(style.LEVEL_ACCENT.values())), legend=None),
        tooltip=["Scan", WORST_LABEL, "Level"])
    return alt.layer(background, labels, line, dots).properties(height=280).resolve_scale(color="independent")


def trend_note(points: list[dict]) -> str | None:
    """A plain sentence when the chart would otherwise look broken: every scan scored the same, so the line is flat."""
    if len(points) >= 2 and len({p["worst_points"] for p in points}) == 1:
        return "Every scan scored the same, so the line is flat. That is expected for a chatbot that answers the same way each time."
    return None


def style_trend(table: pd.DataFrame):
    """The trend table with its Level cell coloured like the risk badge."""
    return table.style.map(lambda value: style.cell_css(str(value)), subset=["Level"])


def style_changes(table: pd.DataFrame):
    """The changes table with its Change cell coloured by what happened (the word stays in the cell)."""
    return table.style.map(lambda value: style.cell_css(CHANGE_TONE.get(str(value), "")), subset=["Change"])


def comparison_tiles(summary: dict) -> list[tuple[str, str, int]]:
    """The four headline counts of a comparison as number tiles: (accent, label, value)."""
    return [("fail", "Worse", summary["worse"]), ("pass", "Better", summary["better"]),
            ("review", "Stopped running", summary["not_verified_now"]), ("neutral", "Unchanged", summary["unchanged"])]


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
