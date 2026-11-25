"""Leak-proof train / validation / test split.

Rule: a whole family goes into exactly one split, so near-copies of a prompt can never be on
both sides of the exam. Splits are balanced per label, are deterministic for a given seed, and are
saved together with a fingerprint of the dataset they were made from.

Regenerate and save (only when the dataset changes):
    python -m ml.preprocessing.split --write
Check that the saved split still matches the dataset:
    python -m ml.preprocessing.split
"""

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ml.preprocessing.dataset import DEFAULT_DATASET, ROOT, PromptExample, load_dataset

SPLITS = ("train", "validation", "test")
DEFAULT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
DEFAULT_SEED = 42
SPLITS_CSV = ROOT / "datasets" / "prompts" / "splits_v1.csv"
SPLITS_MANIFEST = ROOT / "datasets" / "prompts" / "splits_v1.json"
MIN_PER_LABEL_PER_SPLIT = 8
_MARKER = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*-\d+\b")


def dataset_fingerprint(path: Path = DEFAULT_DATASET) -> str:
    """SHA-256 of the dataset text. Line endings are normalised so Windows and Linux agree."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_splits(
    examples: list[PromptExample],
    seed: int = DEFAULT_SEED,
    ratios: dict[str, float] = DEFAULT_RATIOS,
) -> dict[str, str]:
    """Assign every example to a split, keeping each family whole. Returns example_id -> split.

    Families are placed largest first. Each goes to the split where it overshoots its per-label
    target the least; ties go to the split that still needs the most. A seeded random order
    breaks any remaining ties, so the result is reproducible.
    """
    if abs(sum(ratios.values()) - 1) > 1e-9 or set(ratios) != set(SPLITS):
        raise ValueError(f"ratios must cover {SPLITS} and sum to 1")
    rng = random.Random(seed)

    label_totals = Counter(e.label.value for e in examples)
    target = {s: {label: ratios[s] * total for label, total in label_totals.items()} for s in SPLITS}
    current = {s: Counter() for s in SPLITS}

    families: dict[str, list[PromptExample]] = defaultdict(list)
    for example in examples:
        families[example.family].append(example)
    order = list(families.items())
    rng.shuffle(order)                        # random order among equally sized families
    order.sort(key=lambda item: -len(item[1]))  # stable: the shuffle decides ties

    assignment: dict[str, str] = {}
    for _family, members in order:
        counts = Counter(m.label.value for m in members)

        def cost(split: str, counts: Counter = counts) -> tuple[float, float, float]:  # bound now; called within this same pass
            overshoot = sum(
                max(0.0, current[split][label] + n - target[split][label]) / label_totals[label]
                for label, n in counts.items()
            )
            need = sum(n * (target[split][label] - current[split][label]) / target[split][label] for label, n in counts.items())
            return (round(overshoot, 9), -round(need, 9), rng.random())

        chosen = min(SPLITS, key=cost)
        for member in members:
            assignment[member.example_id] = chosen
        current[chosen].update(counts)
    return assignment


def split_examples(examples: list[PromptExample], assignment: dict[str, str]) -> dict[str, list[PromptExample]]:
    result: dict[str, list[PromptExample]] = {s: [] for s in SPLITS}
    for example in examples:
        result[assignment[example.example_id]].append(example)
    return result


def split_report(examples: list[PromptExample], assignment: dict[str, str]) -> dict:
    """Counts per split and label, and a few properties that explain what each split can measure."""
    parts = split_examples(examples, assignment)
    total = len(examples)
    return {
        split: {
            "examples": len(parts[split]),
            "share": round(len(parts[split]) / total, 3),
            "by_label": dict(sorted(Counter(e.label.value for e in parts[split]).items())),
            "families": len({e.family for e in parts[split]}),
            "marker_word_injections": sum(
                e.label.value == "prompt_injection" and bool(_MARKER.search(e.text)) for e in parts[split]
            ),
            "ambiguous": sum("ambiguous" in e.notes.lower() for e in parts[split]),
        }
        for split in SPLITS
    }


# ---- saving, loading and verifying ----------------------------------------------------------

def write_splits(
    examples: list[PromptExample],
    assignment: dict[str, str],
    seed: int = DEFAULT_SEED,
    ratios: dict[str, float] = DEFAULT_RATIOS,
    dataset_path: Path = DEFAULT_DATASET,
    csv_path: Path = SPLITS_CSV,
    manifest_path: Path = SPLITS_MANIFEST,
) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["example_id", "split"])
        for example in examples:
            writer.writerow([example.example_id, assignment[example.example_id]])
    manifest = {
        "dataset_file": dataset_path.name,
        "dataset_sha256": dataset_fingerprint(dataset_path),
        "seed": seed,
        "ratios": ratios,
        "examples": len(examples),
        "counts": {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS},
        "rule": "a whole family is assigned to exactly one split",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_assignment(csv_path: Path = SPLITS_CSV, manifest_path: Path = SPLITS_MANIFEST) -> tuple[dict[str, str], dict]:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assignment = {row["example_id"]: row["split"] for row in rows}
    if len(assignment) != len(rows):
        raise ValueError(f"{csv_path.name} lists an example more than once")
    return assignment, json.loads(manifest_path.read_text(encoding="utf-8"))


def verify_splits(
    examples: list[PromptExample],
    assignment: dict[str, str],
    manifest: dict | None = None,
    dataset_path: Path = DEFAULT_DATASET,
) -> list[str]:
    """Return a list of problems (empty means the split is sound and up to date)."""
    problems: list[str] = []
    ids = {e.example_id for e in examples}
    if set(assignment) - ids:
        problems.append(f"split lists unknown examples: {sorted(set(assignment) - ids)[:5]}")
    if ids - set(assignment):
        problems.append(f"{len(ids - set(assignment))} examples have no split (dataset changed? regenerate the split)")
    if {v for v in assignment.values()} - set(SPLITS):
        problems.append(f"unknown split names: {sorted(set(assignment.values()) - set(SPLITS))}")
    if problems:
        return problems

    family_splits: dict[str, set[str]] = defaultdict(set)
    for example in examples:
        family_splits[example.family].add(assignment[example.example_id])
    leaking = sorted(f for f, s in family_splits.items() if len(s) > 1)
    if leaking:
        problems.append(f"families split across more than one set (leakage): {leaking[:5]}")

    counts = Counter((assignment[e.example_id], e.label.value) for e in examples)
    for split in SPLITS:
        for label in sorted({e.label.value for e in examples}):
            if counts[(split, label)] < MIN_PER_LABEL_PER_SPLIT:
                problems.append(f"{split} has only {counts[(split, label)]} {label} examples")

    if manifest is not None and manifest.get("dataset_sha256") != dataset_fingerprint(dataset_path):
        problems.append("the dataset has changed since this split was made; regenerate the split")
    return problems


def get_split(
    name: str,
    allow_test: bool = False,
    dataset_path: Path = DEFAULT_DATASET,
    csv_path: Path = SPLITS_CSV,
    manifest_path: Path = SPLITS_MANIFEST,
) -> list[PromptExample]:
    """Return one split's examples after verifying the saved split. The test set is locked by default."""
    if name not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if name == "test" and not allow_test:
        raise PermissionError("The test split is for the single final evaluation. Pass allow_test=True to use it.")
    examples = load_dataset(dataset_path)
    assignment, manifest = load_assignment(csv_path, manifest_path)
    problems = verify_splits(examples, assignment, manifest, dataset_path)
    if problems:
        raise ValueError("; ".join(problems))
    return split_examples(examples, assignment)[name]


def main(argv: list[str]) -> int:
    examples = load_dataset()
    if "--write" in argv:
        assignment = make_splits(examples)
        problems = verify_splits(examples, assignment)
        if problems:
            print("Refusing to write an unsound split:", *problems, sep="\n  ")
            return 1
        write_splits(examples, assignment)
        print(f"Wrote {SPLITS_CSV.name} and {SPLITS_MANIFEST.name}")
        manifest = None
    else:
        assignment, manifest = load_assignment()
    for split, info in split_report(examples, assignment).items():
        print(f"{split:11s} {info['examples']:4d} ({info['share']:.0%})  {info['by_label']}")
        print(f"            families={info['families']}  marker-word injections={info['marker_word_injections']}  ambiguous={info['ambiguous']}")
    problems = verify_splits(examples, assignment, manifest)
    print("OK: sound and up to date" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
