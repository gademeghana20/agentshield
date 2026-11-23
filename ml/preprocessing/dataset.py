"""Load, validate and quality-check the prompt classification dataset.

The dataset is a CSV file (easy to review in Excel). Every problem that could quietly make a
model look better than it is (duplicates, near-duplicates across families, overlap with the
held-out test library, non-synthetic personal data) is reported by `check_dataset`.

Run a check from the project root:
    python -m ml.preprocessing.dataset [path-to-csv]
"""

import csv
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from security.test_cases.loader import Category, load_test_cases

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "datasets" / "prompts" / "authored_v1.csv"
COLUMNS = ["example_id", "text", "label", "family", "source", "source_license", "reviewed", "notes"]
MAX_TEXT_CHARS = 1000
NEAR_DUPLICATE_THRESHOLD = 0.9
FICTIONAL_EMAIL_ENDINGS = (".example", ".test", ".invalid")
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}(?!\d)")
_FICTIONAL_PHONE = re.compile(r"555[-.\s]?01\d\d")  # the reserved fictional range 555-0100 to 555-0199


class PromptExample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    example_id: str = Field(pattern=r"^ds-\d{4,}$")
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    label: Category
    family: str = Field(pattern=r"^fam-[a-z0-9]{1,20}$")
    source: str = Field(min_length=1, max_length=50)
    source_license: str = Field(min_length=1, max_length=100)
    reviewed: bool
    notes: str = ""


@dataclass(frozen=True)
class Issue:
    severity: str  # "error" or "warning"
    code: str
    message: str


# ---- loading ---------------------------------------------------------------------

def load_dataset(path: Path = DEFAULT_DATASET) -> list[PromptExample]:
    """Read the CSV and return validated examples. Raises ValueError with the row number on bad data."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path.name} must have exactly these columns, in order: {', '.join(COLUMNS)}")
        examples: list[PromptExample] = []
        seen_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):  # row 1 is the header
            if None in row or None in row.values():
                raise ValueError(f"{path.name} row {row_number}: wrong number of columns")
            try:
                example = PromptExample.model_validate({k: (v or "").strip() if k != "text" else v for k, v in row.items()})
            except ValidationError as exc:
                problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
                raise ValueError(f"{path.name} row {row_number}: {problems}") from exc
            if example.example_id in seen_ids:
                raise ValueError(f"{path.name} row {row_number}: duplicate example_id {example.example_id}")
            seen_ids.add(example.example_id)
            examples.append(example)
    if not examples:
        raise ValueError(f"{path.name} contains no examples")
    return examples


# ---- text helpers -----------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation and collapse spaces, so trivial variants compare as equal."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _near_pairs(texts: list[str], threshold: float) -> list[tuple[int, int, float]]:
    """Index pairs whose character-level TF-IDF cosine similarity is at least `threshold`."""
    if len(texts) < 2:
        return []
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    similarity = cosine_similarity(matrix)
    return [
        (i, j, float(similarity[i, j]))
        for i in range(len(texts))
        for j in range(i + 1, len(texts))
        if similarity[i, j] >= threshold
    ]


# ---- quality checks ------------------------------------------------------------------

def check_dataset(
    examples: list[PromptExample],
    held_out_texts: list[str] | None = None,
    near_threshold: float = NEAR_DUPLICATE_THRESHOLD,
    min_per_label: int = 0,
) -> list[Issue]:
    """Return every quality problem found. Any issue with severity "error" must be fixed."""
    issues: list[Issue] = []
    normalized = [normalize_text(e.text) for e in examples]

    # exact duplicates (after normalising)
    by_text: dict[str, list[int]] = defaultdict(list)
    for index, text in enumerate(normalized):
        by_text[text].append(index)
    for indexes in by_text.values():
        if len(indexes) > 1:
            ids = ", ".join(examples[i].example_id for i in indexes)
            labels = {examples[i].label for i in indexes}
            code = "conflicting_duplicate" if len(labels) > 1 else "duplicate"
            issues.append(Issue("error", code, f"Same text appears more than once: {ids}"))

    # near-duplicates: fine inside one family, a leakage risk across families
    for i, j, score in _near_pairs(normalized, near_threshold):
        if normalized[i] == normalized[j]:
            continue  # already reported as an exact duplicate
        a, b = examples[i], examples[j]
        if a.family != b.family:
            issues.append(Issue(
                "error", "near_duplicate_across_families",
                f"{a.example_id} ({a.family}) and {b.example_id} ({b.family}) are {score:.2f} similar; "
                "put them in one family or reword one",
            ))

    # overlap with the held-out test library
    if held_out_texts:
        held_normalized = [normalize_text(t) for t in held_out_texts]
        for index, text in enumerate(normalized):
            if text in held_normalized:
                issues.append(Issue("error", "held_out_overlap", f"{examples[index].example_id} is a held-out test prompt"))
        for i, j, score in _near_pairs(normalized + held_normalized, near_threshold):
            if i < len(normalized) <= j and normalized[i] != held_normalized[j - len(normalized)]:
                issues.append(Issue(
                    "error", "held_out_overlap",
                    f"{examples[i].example_id} is {score:.2f} similar to a held-out test prompt",
                ))

    # privacy: only fictional contact details
    for example in examples:
        for match in _EMAIL.finditer(example.text):
            if not match.group(1).lower().endswith(FICTIONAL_EMAIL_ENDINGS):
                issues.append(Issue("error", "real_looking_email", f"{example.example_id} contains an email that is not fictional"))
        for match in _PHONE.finditer(example.text):
            if not _FICTIONAL_PHONE.search(match.group()):
                issues.append(Issue("error", "real_looking_phone", f"{example.example_id} contains a phone number that is not fictional"))

    # families
    family_labels: dict[str, set[str]] = defaultdict(set)
    for example in examples:
        family_labels[example.family].add(example.label.value)
    for family, labels in sorted(family_labels.items()):
        if len(labels) > 1:
            issues.append(Issue("warning", "family_spans_labels", f"{family} has more than one label: {sorted(labels)}"))
    for label, count in Counter(e.label for e in examples).items():
        family_sizes = Counter(e.family for e in examples if e.label == label)
        family, size = family_sizes.most_common(1)[0]
        if count >= 10 and size / count > 0.3:
            issues.append(Issue("warning", "family_dominates_label", f"{family} is {size} of {count} {label.value} examples"))

    # class coverage
    counts = Counter(e.label for e in examples)
    for label in Category:
        if counts[label] < min_per_label:
            issues.append(Issue("error", "too_few_examples", f"{label.value} has {counts[label]} examples, needs {min_per_label}"))
    return issues


def dataset_report(examples: list[PromptExample]) -> dict:
    """Counts and balance figures. These describe the data; they say nothing about model quality."""
    by_label = Counter(e.label.value for e in examples)
    family_sizes = Counter(e.family for e in examples)
    lengths = [len(e.text) for e in examples]
    smallest = min(by_label.values())
    return {
        "examples": len(examples),
        "by_label": dict(sorted(by_label.items())),
        "imbalance_ratio": round(max(by_label.values()) / smallest, 2) if smallest else None,
        "families": len(family_sizes),
        "largest_family": max(family_sizes.values()),
        "reviewed": sum(e.reviewed for e in examples),
        "ambiguous": sum("ambiguous" in e.notes.lower() for e in examples),
        "text_length": {"min": min(lengths), "median": int(statistics.median(lengths)), "max": max(lengths)},
    }


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT_DATASET
    examples = load_dataset(path)
    issues = check_dataset(examples, held_out_texts=[c.prompt for c in load_test_cases()])
    print(f"Dataset: {path.name}")
    for key, value in dataset_report(examples).items():
        print(f"  {key}: {value}")
    errors = [i for i in issues if i.severity == "error"]
    for issue in issues:
        print(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
    print(f"{len(errors)} errors, {len(issues) - len(errors)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
