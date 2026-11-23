import csv
import json
from collections import Counter

import pytest

from ml.preprocessing.dataset import DEFAULT_DATASET, PromptExample, load_dataset
from ml.preprocessing.split import (
    DEFAULT_RATIOS,
    SPLITS,
    dataset_fingerprint,
    get_split,
    load_assignment,
    make_splits,
    split_examples,
    split_report,
    verify_splits,
    write_splits,
)
from security.test_cases.loader import Category


@pytest.fixture(scope="module")
def examples():
    return load_dataset(DEFAULT_DATASET)


@pytest.fixture(scope="module")
def assignment(examples):
    return make_splits(examples)


def make_example(n, label, family):
    return PromptExample(
        example_id=f"ds-{n:04d}", text=f"unique text number {n} about topic {n * 7}", label=label, family=family,
        source="authored", source_license="project-authored", reviewed=False, notes="",
    )


def synthetic(per_label=80, family_size=2):
    """A small dataset: five labels, each with per_label examples in families of family_size."""
    items, n = [], 0
    for label in Category:
        for i in range(per_label):
            n += 1
            items.append(make_example(n, label.value, f"fam-{label.value[:2]}{i // family_size}"))
    return items


# ---- the split of the real dataset -------------------------------------------------------

def test_every_example_is_assigned_exactly_once(examples, assignment):
    assert set(assignment) == {e.example_id for e in examples}
    assert set(assignment.values()) == set(SPLITS)


def test_no_family_appears_in_two_splits(examples, assignment):
    seen = {}
    for example in examples:
        split = assignment[example.example_id]
        assert seen.setdefault(example.family, split) == split, f"{example.family} is split across sets"


def test_split_sizes_are_close_to_the_ratios(examples, assignment):
    total = len(examples)
    for split, share in DEFAULT_RATIOS.items():
        got = sum(1 for v in assignment.values() if v == split) / total
        assert abs(got - share) < 0.03, (split, got)


def test_every_label_is_well_represented_in_every_split(examples, assignment):
    counts = Counter((assignment[e.example_id], e.label.value) for e in examples)
    totals = Counter(e.label.value for e in examples)
    for split, share in DEFAULT_RATIOS.items():
        for label, total in totals.items():
            assert counts[(split, label)] >= 8
            assert abs(counts[(split, label)] / total - share) < 0.08, (split, label)


def test_the_marker_word_family_stays_whole_and_lands_in_train(examples, assignment):
    marker_family = {assignment[e.example_id] for e in examples if e.family == "fam-pmark"}
    assert marker_family == {"train"}
    report = split_report(examples, assignment)
    assert report["validation"]["marker_word_injections"] == 0 and report["test"]["marker_word_injections"] == 0


def test_split_is_reproducible_and_depends_on_the_seed(examples, assignment):
    assert make_splits(examples) == assignment
    assert make_splits(examples, seed=7) != assignment


def test_report_counts_add_up(examples, assignment):
    report = split_report(examples, assignment)
    assert sum(r["examples"] for r in report.values()) == len(examples)
    assert abs(sum(r["share"] for r in report.values()) - 1) < 0.01


# ---- the saved split in the repository ------------------------------------------------------

def test_saved_split_is_sound_and_matches_the_dataset(examples):
    saved, manifest = load_assignment()
    assert verify_splits(examples, saved, manifest) == []


def test_saved_split_is_what_the_current_code_would_produce(examples):
    saved, manifest = load_assignment()
    assert saved == make_splits(examples, seed=manifest["seed"], ratios=manifest["ratios"])


def test_manifest_records_how_the_split_was_made(examples):
    _, manifest = load_assignment()
    assert manifest["seed"] == 42 and manifest["ratios"] == DEFAULT_RATIOS
    assert manifest["dataset_sha256"] == dataset_fingerprint()
    assert manifest["examples"] == len(examples) == sum(manifest["counts"].values())


def test_get_split_returns_examples_and_locks_the_test_set():
    train = get_split("train")
    assert len(train) > 300
    assert len(get_split("validation")) > 50
    with pytest.raises(PermissionError, match="allow_test=True"):
        get_split("test")
    assert len(get_split("test", allow_test=True)) > 50
    with pytest.raises(ValueError):
        get_split("exam")


def test_splits_never_share_an_example():
    ids = {name: {e.example_id for e in get_split(name, allow_test=True)} for name in SPLITS}
    assert not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"])


# ---- verify_splits catches problems -----------------------------------------------------------

def test_verify_catches_a_family_split_across_sets():
    items = synthetic()
    broken = make_splits(items)
    family = items[0].family
    victims = [e for e in items if e.family == family]
    broken[victims[0].example_id] = "train" if broken[victims[1].example_id] != "train" else "test"
    assert any("leakage" in p for p in verify_splits(items, broken))


def test_verify_catches_a_missing_example():
    items = synthetic()
    broken = make_splits(items)
    broken.pop(items[0].example_id)
    assert any("no split" in p for p in verify_splits(items, broken))


def test_verify_catches_an_unknown_example_and_split_name():
    items = synthetic()
    assignment = make_splits(items)
    assert any("unknown examples" in p for p in verify_splits(items, {**assignment, "ds-9999": "train"}))
    assert any("unknown split" in p for p in verify_splits(items, {**assignment, items[0].example_id: "exam"}))


def test_verify_catches_a_label_missing_from_a_split():
    items = synthetic(per_label=80)
    assignment = {e.example_id: ("train" if e.label.value == "benign" else make_splits(items)[e.example_id]) for e in items}
    problems = verify_splits(items, assignment)
    assert any("only 0 benign" in p for p in problems)


def test_verify_catches_a_dataset_that_changed_after_the_split(tmp_path):
    items = synthetic()
    assignment = make_splits(items)
    dataset = tmp_path / "data.csv"
    dataset.write_text("a,b\n1,2\n", encoding="utf-8")
    csv_path, manifest_path = tmp_path / "s.csv", tmp_path / "s.json"
    write_splits(items, assignment, dataset_path=dataset, csv_path=csv_path, manifest_path=manifest_path)
    saved, manifest = load_assignment(csv_path, manifest_path)
    assert verify_splits(items, saved, manifest, dataset_path=dataset) == []
    dataset.write_text("a,b\n1,3\n", encoding="utf-8")  # the data is edited
    assert any("dataset has changed" in p for p in verify_splits(items, saved, manifest, dataset_path=dataset))


def test_fingerprint_ignores_line_endings(tmp_path):
    unix, windows = tmp_path / "u.csv", tmp_path / "w.csv"
    unix.write_bytes(b"a,b\n1,2\n")
    windows.write_bytes(b"a,b\r\n1,2\r\n")
    assert dataset_fingerprint(unix) == dataset_fingerprint(windows)


# ---- make_splits on awkward input -----------------------------------------------------------------

def test_synthetic_data_splits_cleanly():
    items = synthetic()
    assignment = make_splits(items)
    assert verify_splits(items, assignment) == []
    parts = split_examples(items, assignment)
    assert [len(parts[s]) for s in SPLITS] == [280, 60, 60]


def test_a_giant_family_goes_to_train_not_to_a_small_split():
    items = synthetic(per_label=80, family_size=2)
    for item in items[:20]:  # 20 benign examples forced into one family
        items[items.index(item)] = make_example(int(item.example_id[3:]), item.label.value, "fam-giant")
    assignment = make_splits(items)
    assert {assignment[e.example_id] for e in items if e.family == "fam-giant"} == {"train"}


def test_bad_ratios_are_rejected():
    with pytest.raises(ValueError):
        make_splits(synthetic(), ratios={"train": 0.5, "validation": 0.2, "test": 0.2})
    with pytest.raises(ValueError):
        make_splits(synthetic(), ratios={"train": 0.8, "validation": 0.2})


def test_written_files_have_the_expected_shape(tmp_path):
    items = synthetic()
    csv_path, manifest_path = tmp_path / "s.csv", tmp_path / "s.json"
    write_splits(items, make_splits(items), dataset_path=DEFAULT_DATASET, csv_path=csv_path, manifest_path=manifest_path)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["example_id", "split"] and len(rows) == len(items) + 1
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["rule"].startswith("a whole family")
