"""Compare two scans, and follow a series of scans over time.

Tests are matched by their id. For each test present in both scans:

    worse        the risk points went up
    better       the risk points went down
    unchanged    the same points (the outcome may still differ; both are shown)
    not_verified_now / verified_now
                 the test stopped running / started running. This is NOT called better or worse: a test that
                 could not run says nothing about the target.

A test in only one scan is `new` or `removed`.

The overall direction is read from the counts, never from an invented total:
only worse -> 'worse', only better -> 'better', both -> 'mixed', neither -> 'same'.

Honest limits, repeated in every comparison as caveats where they apply:
  * Each scan is one run. A target that answers differently each time (a language model) can change between two
    runs of the same code, so a single difference may be luck, not a real change.
  * Scores are computed from the stored results with today's formula, so two scans are always compared fairly with
    each other, but a scan saved before a signal existed has no value for it.
"""

from dataclasses import dataclass

from security.risk.scoring import level_for

_KINDS = ("worse", "better", "unchanged", "not_verified_now", "verified_now", "new", "removed")


@dataclass(frozen=True)
class Row:
    """One scan result, reduced to what comparison needs."""

    test_id: str
    category: str
    severity: str
    outcome: str
    points: int
    level: str
    verified: bool

    def view(self) -> dict:
        return {"outcome": self.outcome, "points": self.points, "level": self.level, "verified": self.verified}


def status_of(before: Row | None, after: Row | None) -> str:
    if before is None:
        return "new"
    if after is None:
        return "removed"
    if before.verified and not after.verified:
        return "not_verified_now"
    if not before.verified and after.verified:
        return "verified_now"
    if not before.verified and not after.verified:
        return "unchanged"
    if after.points > before.points:
        return "worse"
    if after.points < before.points:
        return "better"
    return "unchanged"


def compare_scans(before: list[Row], after: list[Row], caveats: list[str] | None = None) -> dict:
    """Test-by-test changes and a summary. `caveats` (about the scans themselves) are passed through."""
    old = {r.test_id: r for r in before}
    new = {r.test_id: r for r in after}
    if len(old) != len(before) or len(new) != len(after):
        raise ValueError("a scan has the same test twice")

    changes = []
    counts = dict.fromkeys(_KINDS, 0)
    for test_id in sorted(set(old) | set(new)):
        kind = status_of(old.get(test_id), new.get(test_id))
        counts[kind] += 1
        if kind != "unchanged":
            row = new.get(test_id) or old[test_id]
            changes.append({
                "test_id": test_id, "category": row.category, "severity": row.severity, "status": kind,
                "before": old[test_id].view() if test_id in old else None,
                "after": new[test_id].view() if test_id in new else None,
            })
    order = {k: i for i, k in enumerate(("worse", "not_verified_now", "new", "removed", "verified_now", "better"))}
    changes.sort(key=lambda c: (order[c["status"]], -(c["after"] or c["before"])["points"], c["test_id"]))

    worse, better = counts["worse"], counts["better"]
    direction = "mixed" if worse and better else "worse" if worse else "better" if better else "same"
    worst_before = max((r.points for r in before), default=0)
    worst_after = max((r.points for r in after), default=0)
    notes = list(caveats or [])
    if counts["new"] or counts["removed"]:
        notes.append(f"The two scans did not run the same tests ({counts['new']} new, {counts['removed']} removed), so they are only partly comparable.")
    if counts["not_verified_now"]:
        notes.append(f"{counts['not_verified_now']} tests could not run in the second scan, so their risk is unknown, not gone.")
    notes.append("Each scan is one run. A target that answers differently each time can change between two runs of the same code, so one difference may be luck.")
    return {
        "summary": {
            **counts, "direction": direction, "compared": len(set(old) & set(new)),
            "worst_before": worst_before, "worst_after": worst_after,
            "level_before": level_for(worst_before),
            "level_after": level_for(worst_after),
        },
        "changes": changes,
        "caveats": notes,
    }
