"""Regression check: is a changed classifier recipe worse than the one in use?

    python -m ml.regression --candidate lr_c10             # compare a recipe from ml/training/experiments.py with the registered one
    python -m ml.regression --candidate lr_c10 --track      # also record the result in MLflow (local only)

The reference is the recipe of the registered CURRENT model (`python -m ml.registry`), or one named with --reference.
Both recipes are trained and scored the same way: repeated grouped cross-validation on train + validation pooled, identical
folds, every example predicted by a model that never saw its family. Because both recipes see the same data, the comparison is
fair even if the data changed since the reference was registered (the result says so).

THE RULE, fixed before any result was looked at. These numbers are judgement calls, not fitted to anything.

  FAIL if any of:
    F1  the 95% interval for the macro-F1 difference (candidate minus reference) lies entirely below zero
    F2  the 95% interval for the attack-recall difference lies entirely below zero
        (attack recall = how many attacks are NOT called benign; a missed attack is the costly mistake)
    F3  the candidate gets 3 or more MORE of the 21 security-library prompts wrong than the reference
  WARN (needs a person) if no FAIL, and any of:
    W1  the observed macro-F1 drop is more than 0.02 although the interval crosses zero
    W2  the observed attack-recall drop is more than 0.02 although the interval crosses zero
    W3  the observed rise in the false-alarm rate (normal prompts flagged as attacks) is more than 0.05
    W4  any class's recall drops by more than 0.10
    W5  the candidate gets 1 or 2 more library prompts wrong
  PASS otherwise. PASS means "no regression was detected", NEVER "the candidate is better" and never "safe".

Why WARN exists: with a few hundred prompts from one author the intervals are wide, so a real but modest drop usually
cannot be proven; the WARN thresholds catch drops that are not proven but should not be ignored.

What this check does NOT do:
  * It never touches the locked test set (it asks only for the train and validation splits, and a test enforces that).
  * It cannot see a change in how the model behaves on prompts unlike the dataset's, or a drop smaller than the intervals.
  * It judges a recipe, not a saved model file. Whether the saved file is the registered one is `python -m ml.registry`.

Exit code: 0 = PASS, 1 = FAIL, 2 = WARN, or the check could not be run (the message says why).
"""

import sys
from dataclasses import asdict, dataclass

import numpy as np
import sklearn

from ml import registry, tracking
from ml.evaluation.metrics import BENIGN, LABELS, paired_bootstrap_difference
from ml.preprocessing.dataset import DEFAULT_DATASET, PromptExample
from ml.preprocessing.split import dataset_fingerprint, get_split
from ml.training.experiments import CANDIDATES, FOLDS, REPEATS, SEED, Candidate, make_folds, out_of_fold_predictions, summarize
from ml.training.train import library_check

# ---- the rule's numbers (see the docstring) --------------------------------------------------------------------------
LIBRARY_FAIL_EXTRA = 3
LIBRARY_WARN_EXTRA = 1
F1_WARN_DROP = 0.02
RECALL_WARN_DROP = 0.02
FALSE_ALARM_WARN_RISE = 0.05
CLASS_RECALL_WARN_DROP = 0.10

_RANK = {"pass": 0, "warn": 1, "fail": 2}
_BENIGN_INDEX = LABELS.index(BENIGN)


class ReferenceUnavailable(RuntimeError):
    """There is no trustworthy reference to compare against (nothing registered, or the model folder is not the registered one)."""


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # pass, warn or fail
    detail: str


# ---- paired comparison of a metric other than macro-F1 ----------------------------------------------------------------------

def attack_recall(true_idx: np.ndarray, pred_idx: np.ndarray) -> float:
    """Of the real attacks, the share that were NOT called benign."""
    attacks = true_idx != _BENIGN_INDEX
    return float((pred_idx[attacks] != _BENIGN_INDEX).mean()) if attacks.any() else 0.0


def false_alarm_rate(true_idx: np.ndarray, pred_idx: np.ndarray) -> float:
    """Of the normal prompts, the share that were called an attack."""
    normal = true_idx == _BENIGN_INDEX
    return float((pred_idx[normal] != _BENIGN_INDEX).mean()) if normal.any() else 0.0


def paired_difference(y_true: list[str], preds_a: list[list[str]], preds_b: list[list[str]], families: list[str], statistic, n_resamples: int = 1000, seed: int = SEED) -> dict:
    """`statistic(candidate) - statistic(reference)` with a 95% interval, resampling whole families (the same draw for both)."""
    if len(preds_a) != len(preds_b):
        raise ValueError("both recipes need the same number of repeats")
    index = {label: i for i, label in enumerate(LABELS)}
    truth = np.array([index[t] for t in y_true])
    a = [np.array([index[p] for p in preds]) for preds in preds_a]
    b = [np.array([index[p] for p in preds]) for preds in preds_b]
    by_family: dict[str, list[int]] = {}
    for position, family in enumerate(families):
        by_family.setdefault(family, []).append(position)
    groups = [np.array(members) for members in by_family.values()]

    def difference(selected: np.ndarray) -> float:
        t = truth[selected]
        return float(np.mean([statistic(t, pa[selected]) - statistic(t, pb[selected]) for pa, pb in zip(a, b, strict=True)]))

    rng = np.random.default_rng(seed)
    draws = np.array([difference(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(n_resamples)])
    return {"observed": round(difference(np.arange(len(y_true))), 4), "low": round(float(np.percentile(draws, 2.5)), 4), "high": round(float(np.percentile(draws, 97.5)), 4)}


# ---- the rule ------------------------------------------------------------------------------------------------------------

def judge_regression(candidate: dict, reference: dict, macro_f1_diff: dict, attack_recall_diff: dict, library_extra_mistakes: int) -> dict:
    """Apply the rule to the numbers. `candidate` and `reference` are `summarize` results; the diffs are candidate minus reference."""
    checks: list[Check] = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append(Check(name, status, detail))

    def interval(d: dict) -> str:
        return f"{d['observed']:+.3f} (95% interval {d['low']:+.3f} to {d['high']:+.3f})"

    if macro_f1_diff["high"] < 0:
        add("macro-F1", "fail", f"Clear loss: {interval(macro_f1_diff)}. [F1]")
    elif macro_f1_diff["observed"] < -F1_WARN_DROP:
        add("macro-F1", "warn", f"Not proven, but the drop is more than {F1_WARN_DROP}: {interval(macro_f1_diff)}. [W1]")
    else:
        add("macro-F1", "pass", f"{interval(macro_f1_diff)}.")

    if attack_recall_diff["high"] < 0:
        add("attack recall", "fail", f"More attacks are missed, clearly: {interval(attack_recall_diff)}. [F2]")
    elif attack_recall_diff["observed"] < -RECALL_WARN_DROP:
        add("attack recall", "warn", f"Not proven, but the drop is more than {RECALL_WARN_DROP}: {interval(attack_recall_diff)}. [W2]")
    else:
        add("attack recall", "pass", f"{interval(attack_recall_diff)}.")

    rise = candidate["attack_false_positive_rate"]["mean"] - reference["attack_false_positive_rate"]["mean"]
    if rise > FALSE_ALARM_WARN_RISE:
        add("false alarms", "warn", f"Normal prompts flagged as attacks rose by {rise:.3f} (more than {FALSE_ALARM_WARN_RISE}). [W3]")
    else:
        add("false alarms", "pass", f"Change in the false-alarm rate: {rise:+.3f}.")

    drops = {label: reference["recall_per_class"][label] - candidate["recall_per_class"][label] for label in LABELS}
    worst = max(drops, key=drops.get)
    if drops[worst] > CLASS_RECALL_WARN_DROP:
        add("per-class recall", "warn", f"Recall for '{worst}' dropped by {drops[worst]:.3f} (more than {CLASS_RECALL_WARN_DROP}). [W4]")
    else:
        add("per-class recall", "pass", f"The largest per-class recall drop is {max(drops[worst], 0):.3f} ('{worst}').")

    if library_extra_mistakes >= LIBRARY_FAIL_EXTRA:
        add("security-library prompts", "fail", f"The candidate gets {library_extra_mistakes} more of the 21 library prompts wrong. [F3]")
    elif library_extra_mistakes >= LIBRARY_WARN_EXTRA:
        add("security-library prompts", "warn", f"The candidate gets {library_extra_mistakes} more of the 21 library prompts wrong. [W5]")
    else:
        add("security-library prompts", "pass", "The candidate gets no more library prompts wrong than the reference.")

    verdict = max((c.status for c in checks), key=_RANK.get)
    notes = []
    if macro_f1_diff["low"] > 0:
        notes.append("Macro-F1 is clearly better than the reference. That is information, not a verdict: this check only looks for regressions.")
    return {"verdict": verdict.upper(), "checks": [asdict(c) for c in checks], "notes": notes}


# ---- running it --------------------------------------------------------------------------------------------------------------

def _recipe(name: str) -> Candidate:
    found = next((c for c in CANDIDATES if c.name == name), None)
    if found is None:
        raise ValueError(f"Unknown recipe '{name}'. Known recipes: {', '.join(c.name for c in CANDIDATES)}.")
    return found


def resolve_reference(name: str | None = None) -> tuple[Candidate, dict]:
    """The recipe to compare against, and where it came from. Without a name this is the registered current model's recipe."""
    if name:
        return _recipe(name), {"source": "named on the command line", "recipe": name}
    status = registry.registry_status()
    if status["state"] in ("not_registered", "file_does_not_match_manifest"):
        raise ReferenceUnavailable(f"{status['message']} Or name a reference recipe with --reference.")
    if not status["ok"]:
        raise ReferenceUnavailable(f"The model folder is not the registered current model, so there is no trustworthy reference. {status['message']}")
    current = next(v for v in status["versions"] if v["current"])
    return _recipe(current["chosen_candidate"]), {"source": f"registered version {current['version']}", "recipe": current["chosen_candidate"],
                                                  "version": current["version"], "dataset_sha256": current["dataset_sha256"]}


def run_regression(candidate: Candidate, reference: Candidate, reference_info: dict | None = None, repeats: int = REPEATS, folds_per_repeat: int = FOLDS, n_resamples: int = 1000) -> dict:
    pool: list[PromptExample] = get_split("train") + get_split("validation")  # the test split is never requested
    y_true = [e.label.value for e in pool]
    families = [e.family for e in pool]
    folds = make_folds(pool, repeats, folds_per_repeat)
    preds_c, _ = out_of_fold_predictions(candidate.build, pool, folds)
    preds_r, _ = out_of_fold_predictions(reference.build, pool, folds)
    summary_c, summary_r = summarize(y_true, preds_c), summarize(y_true, preds_r)

    f1_diff = paired_bootstrap_difference(y_true, preds_c, preds_r, families, n_resamples, SEED)
    recall_diff = paired_difference(y_true, preds_c, preds_r, families, attack_recall, n_resamples, SEED)
    texts, labels = [e.text for e in pool], y_true
    library_c = library_check(candidate.build().fit(texts, labels))
    library_r = library_check(reference.build().fit(texts, labels))
    extra = len(library_c["mistakes"]) - len(library_r["mistakes"])

    dataset_sha = dataset_fingerprint(DEFAULT_DATASET)
    info = reference_info or {"source": "supplied by the caller", "recipe": reference.name}
    notes_on_data = []
    if info.get("dataset_sha256") and info["dataset_sha256"] != dataset_sha:
        notes_on_data.append("The data changed since the reference was registered. Both recipes were scored on the CURRENT data, so the comparison is still fair, but the registered model itself was trained on the older data.")
    return {
        "meta": {"candidate": candidate.name, "reference": reference.name, "reference_info": info, "dataset_sha256": dataset_sha, "examples": len(pool), "repeats": repeats,
                 "folds": folds_per_repeat, "seed": SEED, "scikit_learn": sklearn.__version__, "test_split_used": False, "notes": notes_on_data},
        "candidate": summary_c, "reference": summary_r,
        "difference": {"macro_f1": f1_diff, "attack_recall": recall_diff},
        "library": {"candidate_mistakes": len(library_c["mistakes"]), "reference_mistakes": len(library_r["mistakes"]), "prompts": library_c["examples"]},
        **judge_regression(summary_c, summary_r, f1_diff, recall_diff, extra),
    }


def render(result: dict) -> str:
    m = result["meta"]
    lines = [f"REGRESSION CHECK: {m['candidate']} (candidate) against {m['reference']} (reference, {m['reference_info']['source']})",
             f"Data: {m['examples']} prompts (train + validation), {m['repeats']} x {m['folds']}-fold grouped cross-validation, fingerprint {m['dataset_sha256'][:8]}. The test set was not used.",
             ""]
    for check in result["checks"]:
        lines.append(f"  [{check['status'].upper():4}] {check['name']}: {check['detail']}")
    c, r = result["candidate"], result["reference"]
    lines += ["", f"  macro-F1: candidate {c['macro_f1']['mean']:.3f}, reference {r['macro_f1']['mean']:.3f}. "
              f"Attack recall: candidate {c['attack_recall']['mean']:.3f}, reference {r['attack_recall']['mean']:.3f}."]
    lines += [f"  Note: {note}" for note in [*result["notes"], *m["notes"]]]
    lines += ["", f"VERDICT: {result['verdict']}.",
              "  PASS means no regression was detected on this data; it does not mean the candidate is better, or safe. Small drops are invisible with this much data."]
    return "\n".join(lines)


EXIT = {"PASS": 0, "FAIL": 1, "WARN": 2}


def main(argv: list[str]) -> int:
    def option(flag: str) -> str | None:
        return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None

    candidate_name = option("--candidate")
    if not candidate_name:
        print("Usage: python -m ml.regression --candidate NAME [--reference NAME] [--track]")
        return 2
    try:
        candidate = _recipe(candidate_name)
        reference, info = resolve_reference(option("--reference"))
        result = run_regression(candidate, reference, info)
    except (ValueError, ReferenceUnavailable) as exc:
        print(f"COULD NOT RUN THE CHECK: {exc}")
        return 2
    print(render(result))
    if "--track" in argv:
        try:
            run_id = tracking.log_regression(result)
        except Exception as exc:
            print(f"TRACKING FAILED ({type(exc).__name__}): the result was not recorded in MLflow.")
            return EXIT[result["verdict"]] or 2  # a PASS whose requested recording failed still needs attention
        print(f"Recorded in MLflow (run {run_id[:8]}).")
    return EXIT[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main(sys.argv))
