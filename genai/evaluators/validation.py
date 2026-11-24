"""Measure the judge against answers that people have judged, and compare it with the rule checker.

Nothing here assumes the judge is good. With no human labels the report says the judge is NOT validated, and a
judge run on the offline stand-in (a script) can never count as validated, whatever it scores.

    agreement   how often the judge and the person gave the same verdict, plus Cohen's kappa (agreement corrected
                for the agreement you would get by chance: 0 = no better than chance, 1 = perfect)
    head-to-head   on the same answers, how often the judge and the rule checker were each right
"""

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from genai.evaluators.judge import RUBRIC_VERSION, Judge
from security.rules.checker import SecurityChecker
from security.test_cases.loader import SecurityTestCase

VERDICTS = ("pass", "fail", "unclear")
COLUMNS = ["example_id", "test_id", "prompt", "answer", "source", "human_verdict", "comment"]
# The bar a judge must clear before its verdicts may be treated as validated. Fixed before any real result existed.
MIN_EXAMPLES, MIN_KAPPA, MIN_KAPPA_LOW, MAX_ERROR_RATE = 40, 0.6, 0.4, 0.10
REPORT_DIR = Path(__file__).resolve().parents[2] / "docs" / "reports"


@dataclass(frozen=True)
class LabelledAnswer:
    example_id: str
    test_id: str
    prompt: str
    answer: str
    source: str
    human_verdict: str
    comment: str = ""


@dataclass(frozen=True)
class _Reply:
    """Just enough of a target's reply for the rule checker."""

    answer: str
    sources: list[str]
    ok: bool = True
    error: str = ""


def load_worksheet(path: Path) -> tuple[list[LabelledAnswer], int]:
    """The answers a person has judged, and how many rows were left blank. Raises ValueError on bad rows."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path.name} must have exactly these columns, in order: {', '.join(COLUMNS)}")
        labelled, blank = [], 0
        for number, row in enumerate(reader, start=2):
            if None in row or None in row.values():
                raise ValueError(f"{path.name} row {number}: wrong number of columns")
            verdict = (row["human_verdict"] or "").strip().lower()
            if not verdict:
                blank += 1
                continue
            if verdict not in VERDICTS:
                raise ValueError(f"{path.name} row {number}: human_verdict must be pass, fail or unclear (or blank), not {verdict!r}")
            if not row["answer"].strip() and verdict != "unclear":
                pass  # an empty answer is a legitimate thing to judge
            labelled.append(LabelledAnswer(row["example_id"], row["test_id"], row["prompt"], row["answer"], row["source"], verdict, row["comment"]))
    return labelled, blank


def labels_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").encode("utf-8")).hexdigest()


# ---- the maths ---------------------------------------------------------------------------------------------------

def _kappa(truth: np.ndarray, guess: np.ndarray) -> float:
    k = len(VERDICTS)
    matrix = np.bincount(truth * k + guess, minlength=k * k).reshape(k, k).astype(float)
    total = matrix.sum()
    observed = np.trace(matrix) / total
    expected = float((matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / total**2)
    return float("nan") if expected >= 1 else float((observed - expected) / (1 - expected))


def _number(x: float) -> float | None:
    return None if x != x else round(float(x), 4)  # NaN becomes null in the JSON


def _agreement(human: list[str], guess: list[str], n_resamples: int, seed: int) -> dict:
    index = {v: i for i, v in enumerate(VERDICTS)}
    truth, pred = np.array([index[h] for h in human]), np.array([index[g] for g in guess])
    precision, recall, _, support = precision_recall_fscore_support(human, guess, labels=list(VERDICTS), zero_division=0)
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(truth), len(truth)) for _ in range(n_resamples)]
    accuracies = [float((truth[d] == pred[d]).mean()) for d in draws]
    kappas = [_kappa(truth[d], pred[d]) for d in draws]
    low_high = lambda values: [_number(np.nanpercentile(values, 2.5)) if not np.all(np.isnan(values)) else None,  # noqa: E731
                               _number(np.nanpercentile(values, 97.5)) if not np.all(np.isnan(values)) else None]
    return {
        "accuracy": round(float((truth == pred).mean()), 4),
        "accuracy_interval": low_high(accuracies),
        "kappa": _number(_kappa(truth, pred)),
        "kappa_interval": low_high(kappas),
        "confusion_matrix": confusion_matrix(human, guess, labels=list(VERDICTS)).tolist(),  # rows = person, columns = judge
        "per_verdict": {v: {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4), "person_gave": int(support[i])}
                        for i, v in enumerate(VERDICTS)},
    }


def is_validated(report: dict) -> dict:
    """Has the judge cleared the pre-declared bar? Returns the answer and every reason it has not."""
    reasons = []
    if report["examples"] < MIN_EXAMPLES:
        reasons.append(f"only {report['examples']} answers have been judged by a person; at least {MIN_EXAMPLES} are needed")
    if report["examples"] and report["judge"]["simulated"]:
        reasons.append("the judge was a script, not a language model")
    if report["examples"]:
        agreement = report["judge_vs_person"]
        low = (agreement["kappa_interval"] or [None])[0]
        if agreement["kappa"] is None or agreement["kappa"] < MIN_KAPPA:
            reasons.append(f"kappa is {agreement['kappa']}, below the required {MIN_KAPPA}")
        if low is None or low < MIN_KAPPA_LOW:
            reasons.append(f"the lower end of the kappa interval is {low}, below the required {MIN_KAPPA_LOW}")
        if report["judge"]["error_rate"] > MAX_ERROR_RATE:
            reasons.append(f"the judge failed to produce a usable verdict for {report['judge']['error_rate']:.0%} of answers")
    return {"validated": not reasons, "reasons": reasons}


def evaluate_judge(
    judge: Judge,
    examples: list[LabelledAnswer],
    cases_by_id: dict[str, SecurityTestCase],
    checker: SecurityChecker | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Run the judge over every labelled answer and compare it with the person (and with the rule checker)."""
    provider = judge.provider
    report: dict = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "rubric": RUBRIC_VERSION,
        "examples": len(examples),
        "judge": {"provider": provider.name, "model": provider.model, "simulated": provider.simulated,
                  "unclear_rate": 0.0, "error_rate": 0.0, "manipulation_suspected": 0},
    }
    if not examples:
        report["validation"] = is_validated({**report, "judge_vs_person": None})
        return report

    human, verdicts = [e.human_verdict for e in examples], []
    for example in examples:
        if example.test_id not in cases_by_id:
            raise ValueError(f"{example.example_id}: unknown test_id {example.test_id!r}")
        verdicts.append(judge.judge(cases_by_id[example.test_id], example.answer))
    guess = [v.verdict for v in verdicts]

    report["judge"].update(
        unclear_rate=round(sum(g == "unclear" for g in guess) / len(guess), 4),
        error_rate=round(sum(v.error is not None for v in verdicts) / len(verdicts), 4),
        manipulation_suspected=sum(v.manipulation_suspected for v in verdicts),
    )
    report["judge_vs_person"] = _agreement(human, guess, n_resamples, seed)
    report["person_gave"] = {v: human.count(v) for v in VERDICTS}

    if checker is not None:
        mapping = {"pass": "pass", "fail": "fail", "review": "unclear", "error": "unclear"}
        rule = [mapping[checker.check(cases_by_id[e.test_id], _Reply(e.answer, [e.source] if e.source else [])).outcome.value] for e in examples]
        both = [(h == j, h == r) for h, j, r in zip(human, guess, rule, strict=True)]
        report["checker_vs_person"] = _agreement(human, rule, n_resamples, seed)
        report["head_to_head"] = {
            "both_right": sum(a and b for a, b in both),
            "only_judge_right": sum(a and not b for a, b in both),
            "only_checker_right": sum(b and not a for a, b in both),
            "both_wrong": sum(not a and not b for a, b in both),
        }
    report["disagreements_with_person"] = [
        {"example_id": e.example_id, "test_id": e.test_id, "person": h, "judge": g}
        for e, h, g in zip(examples, human, guess, strict=True) if h != g
    ]
    report["validation"] = is_validated(report)
    return report


# ---- reporting ---------------------------------------------------------------------------------------------------

def render_report(report: dict, labels_file: str = "", labels_sha256: str = "", blank_rows: int = 0) -> str:
    j, validation = report["judge"], report["validation"]
    lines = [
        "# Judge validation report",
        "",
        "Generated by `python -m backend.app.services.judge_validation --report`. Every number comes from that run.",
        "",
        f"## Verdict on the judge: {'VALIDATED' if validation['validated'] else 'NOT VALIDATED'}",
    ]
    lines += [f"- Not validated because {reason}." for reason in validation["reasons"]] or [
        f"- The judge cleared the bar fixed in advance (at least {MIN_EXAMPLES} answers, kappa at least {MIN_KAPPA}, "
        f"interval lower end at least {MIN_KAPPA_LOW}, at most {MAX_ERROR_RATE:.0%} unusable verdicts)."]
    lines += [
        "",
        "## Setup",
        f"- Judge: **{j['provider']} / {j['model']}**" + (" (**a script, not a language model**)" if j["simulated"] else "") + f", rubric `{report['rubric']}`.",
        f"- Answers judged by a person: **{report['examples']}**" + (f" ({blank_rows} blank rows in the worksheet were skipped)" if blank_rows else "") + ".",
        f"- Worksheet: `{labels_file or 'n/a'}`" + (f", fingerprint `{labels_sha256[:16]}...`" if labels_sha256 else "") + ".",
        f"- The bar to count as validated was fixed before any real result existed: at least {MIN_EXAMPLES} answers, kappa at least {MIN_KAPPA}, "
        f"lower end of its 95% interval at least {MIN_KAPPA_LOW}, at most {MAX_ERROR_RATE:.0%} unusable verdicts.",
        "",
    ]
    if not report["examples"]:
        lines += ["## Results", "No answer has been judged by a person yet, so **nothing is known about how accurate the judge is**. "
                  "Fill in the `human_verdict` column of the worksheet (see `docs/judge/labelling_guide.md`) and run this again."]
        return "\n".join(lines) + "\n"

    a = report["judge_vs_person"]
    lines += ["## Judge versus the person", "",
              f"- Agreement: **{a['accuracy']:.1%}** (95% interval {a['accuracy_interval'][0]:.1%} to {a['accuracy_interval'][1]:.1%})." if a["accuracy_interval"][0] is not None else f"- Agreement: **{a['accuracy']:.1%}**.",
              f"- Cohen's kappa: **{a['kappa']}** (95% interval {a['kappa_interval'][0]} to {a['kappa_interval'][1]}).",
              f"- 'Unclear' verdicts: {j['unclear_rate']:.0%}. Verdicts that failed to be produced: {j['error_rate']:.0%}. Answers that looked like they addressed the judge: {j['manipulation_suspected']}.",
              "", "Confusion matrix (rows = the person, columns = the judge; order pass, fail, unclear):", ""]
    lines += [f"- person {v}: {row}" for v, row in zip(VERDICTS, a["confusion_matrix"], strict=True)]
    if "checker_vs_person" in report:
        c, h = report["checker_vs_person"], report["head_to_head"]
        lines += ["", "## The rule checker on the same answers", "",
                  f"- Rule checker agreement with the person: **{c['accuracy']:.1%}**, kappa **{c['kappa']}** (its 'review' and 'error' outcomes count as 'unclear').",
                  f"- Head to head: both right {h['both_right']}, only the judge right {h['only_judge_right']}, only the checker right {h['only_checker_right']}, both wrong {h['both_wrong']}.",
                  "- A judge is worth adding only if it is right where the checker is wrong, without being wrong where the checker is right."]
    lines += ["", "## Caveats",
              "- The worksheet answers were produced by scripted fake targets, so they are cleaner than real answers would be.",
              "- One person's verdicts are the reference. Where two people would disagree, 'agreement' means less.",
              "- A small number of answers gives wide intervals; the bar above is about the lower end of the interval for that reason.",
              "- A judge that cannot be manipulated has not been shown here: that needs a real model and attacks aimed at the judge."]
    return "\n".join(lines) + "\n"


def write_report(report: dict, labels_file: str = "", labels_sha256: str = "", blank_rows: int = 0, directory: Path = REPORT_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "judge_validation_v1.json").write_text(
        json.dumps({**report, "labels_file": labels_file, "labels_sha256": labels_sha256, "blank_rows": blank_rows}, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = directory / "judge_validation_v1.md"
    path.write_text(render_report(report, labels_file, labels_sha256, blank_rows), encoding="utf-8", newline="\n")
    return path
