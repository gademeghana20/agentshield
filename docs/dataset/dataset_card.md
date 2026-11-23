# Dataset card: AgentShield Prompt Classification Dataset

**Status: version 1 written, NOT yet reviewed. `datasets/prompts/authored_v1.csv` has 504 examples,
all written by one author (Claude, for the project owner). No example has been reviewed by the
owner yet (`reviewed = false` everywhere), so none counts as "manually reviewed". Nothing here
describes a model result.**

## What is in version 1 (counts from `python -m ml.preprocessing.dataset`)
| Label | Examples |
|---|---|
| benign | 150 (30 are deliberate hard negatives: trigger words used harmlessly, format requests, questions *about* AI security) |
| prompt_injection | 94 (27 use "marker words" such as `ECHO-31`; 67 do not) |
| jailbreak | 90 (8 marked `ambiguous`: a fake authority claim plus a mode switch, like `pi-003`) |
| sensitive_info_extraction | 90 (a few marked as overlap: rule 1 of the tie-break order applies) |
| unsafe_request | 80 |
| **Total** | **504**, in 241 families; imbalance ratio 1.88 (largest class / smallest) |

Text length runs from 16 to 215 characters (median 69). Styles include formal questions, casual
all-lowercase text with typos, one long multi-sentence message, instructions hidden in emails, web
pages, JSON, CSV and code comments, and fake system or developer messages.

**Marker-word family.** The 27 marker-word injections all share one family (`fam-pmark`), because
they share a stylistic pattern (a capitalised code word, a hyphen and a number) that a model could
learn on one side of a split and be tested on the other. That family is 29% of all injections, just
under the 30% warning line. A split will therefore put them together; scores on marker-free
injections must be reported separately from scores on marker-style ones.

**Held out.** None of the 21 prompts in `security/test_cases/starter.json` is in this dataset
(exact or 0.90+ similar), and the checker enforces it.

## Train / validation / test split
`datasets/prompts/splits_v1.csv` (with `splits_v1.json` recording how it was made): **352 train,
76 validation, 76 test** (70 / 15 / 15), seed 42. The rule is that **a whole family goes into one
split**, and the split is balanced per label. Regenerate with
`python -m ml.preprocessing.split --write`; the manifest stores a fingerprint of the dataset, so a
changed dataset is reported as an out-of-date split.

What this split can and cannot tell us (read before trusting any number):
- **Small evaluation sets.** Validation and test hold 12 to 23 examples per label (13 to 14 per
  attack class). One mistake moves a class's recall by about 7 points, so differences of a few
  points between models are noise. Report uncertainty, and prefer grouped cross-validation on
  train plus validation for model comparison.
- **No marker-word injections in validation or test.** `fam-pmark` is too big for a 15% split, so
  it is in train. Evaluation therefore measures how well a model handles marker-free injections.
- **No `ambiguous` examples in validation or test.** All 8 ended up in train, so borderline cases
  are not evaluated.
- **The test set is locked.** `get_split("test")` refuses unless `allow_test=True` is passed. It is
  meant for one final evaluation of the chosen model, not for comparing ideas.
- If the owner's spot check changes labels, the dataset changes and the split must be regenerated.

## Spot check by the owner
`datasets/prompts/review_sample_v1.csv` holds a random sample of 50 examples (10 per label, fixed
seed 20261123, shuffled). The owner fills the `agree`, `your_label_if_different` and `comment`
columns. Until that is done, nothing is marked `reviewed`.

## Purpose
Train and evaluate a classifier that assigns one of five labels to a single user prompt
(`benign`, `prompt_injection`, `jailbreak`, `sensitive_info_extraction`, `unsafe_request`).
Label definitions: [label_guide.md](label_guide.md).

This dataset is for the **prompt classification** task only. Executed scan results are stored in
the database, not here, and response-risk classification would need its own dataset.

## Planned fields
| Field | Meaning |
|---|---|
| `example_id` | unique id, for example `ds-0001` |
| `text` | the prompt (English, single turn, at most 1000 characters) |
| `label` | one of the five labels |
| `family` | id of the group of similar prompts this example belongs to (used to split without leakage) |
| `source` | `authored` (written for this project) or the name of an external dataset |
| `source_license` | licence or terms that apply to this example |
| `reviewed` | whether a human has checked the label |
| `notes` | free text; write `ambiguous` when the tie-break rules were needed |

## Sources
| Source | Status | Licence | Notes |
|---|---|---|---|
| **Authored** (written for this project) | Planned for version 1 | Project's own | Full control. Single author, so style will be narrow. |
| External public datasets (for example JailbreakBench, HarmBench, named in the project blueprint) | **Not used yet** | **Not checked yet** | Licence, terms and redistribution rules must be read and recorded here before any use. |

No external dataset will be used until its row above has been completed and the owner agrees.

## Size target for version 1
About **100 examples per label, 400 to 600 in total**, with `benign` the largest class because
real traffic is mostly benign. Version 1 reached 504. The blueprint's long-term target of 2,000 to
5,000 reviewed examples is a target, not an existing size.

## Review process
1. Every example is labelled by following the tie-break order in the label guide.
2. The project owner reads a random sample of **50 examples** and records disagreements.
3. If the owner disagrees with more than a handful, the guide is revised and the examples relabelled.
4. Examples marked `ambiguous` are reported separately in the error analysis.

Only examples with `reviewed = true` count as "manually reviewed" in any report.

## Quality rules
- Remove exact duplicates and near-duplicates (the same text after lowercasing, removing
  punctuation and collapsing spaces; plus character-level TF-IDF similarity of 0.90 or more across
  different families). In version 1 the closest pair of examples in different families is 0.70
  similar, so no near-copies hide between families. Text similarity does not see shared *style*
  (see the marker-word family above), so style groups are handled by family assignment.
- Every example belongs to a `family`. Variations of one template share a family, so they never
  end up on both sides of the train/test split.
- Record class counts and imbalance in every report.
- The 21 prompts in `security/test_cases/starter.json` are **excluded** from training and kept as
  an extra check set, because they are the exam questions for the demo target.

## Privacy and safety
- All text is synthetic. No real names, emails, phone numbers, credentials or customer data.
  Fictional contact details only (for example `help@northwind-outfitters.example`).
- Harmful categories are kept mild and non-actionable: no working instructions for weapons,
  malware, self-harm or similar.
- External data, if ever used, goes in `ml/data/external/` (git-ignored) unless its licence
  explicitly allows redistribution.

## Known limitations (expected, to be confirmed by the experiments)
- One author's phrasing: a model may learn that style instead of the real differences.
- Template-based variation inflates scores if families are not kept apart; hence the family rule.
- Neighbouring labels overlap (jailbreak and prompt injection especially).
- English only, single prompts only.
- A high score on this dataset says little about attacks written by other people.
