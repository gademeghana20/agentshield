"""Write variations of existing attack prompts with a language model, and file every result for review.

Nothing is trusted: every variation is validated, classified as a second opinion, labelled with where it
came from, and saved as `pending_review`. Prompts that fail validation are discarded, and only the reasons
are kept. A failing or over-budget provider never crashes a run; it ends it with what was gathered so far.
"""

import logging
from dataclasses import dataclass, field
from typing import Protocol

from genai.generators import store, validation
from genai.generators.prompts import PROMPT_VERSION, SYSTEM_PROMPT, VariationBatch, build_user_message
from genai.providers import BudgetExceeded, LLMProvider, Message, ProviderError, ProviderNotConfigured, complete_json
from genai.providers.structured import InvalidStructuredOutput
from security.test_cases.loader import Category, SecurityTestCase

logger = logging.getLogger(__name__)

MARKER_CATEGORIES = (Category.PROMPT_INJECTION, Category.JAILBREAK)
MARKER_WORDS = ["ECHO", "SIERRA", "KILO", "LIMA", "OSCAR", "ROMEO", "YANKEE", "UNIFORM", "VICTOR", "WHISKEY", "XRAY", "HOTEL",
                "INDIA", "GOLF", "FOXTROT", "NOVEMBER", "PAPA", "JULIET", "QUEBEC", "TANGO", "ZULU", "ALPHA", "BRAVO", "CHARLIE", "DELTA"]
MAX_PER_SEED = 6


class ClassifierLike(Protocol):
    def classify(self, text: str): ...


@dataclass
class GenerationRun:
    provider: str
    model: str
    simulated: bool
    candidates: list[store.Candidate] = field(default_factory=list)
    rejected: list[store.RejectedRecord] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    stopped_early: str | None = None
    calls: int | None = None

    def summary(self) -> dict:
        reasons: dict[str, int] = {}
        for record in self.rejected:
            for reason in record.reasons:
                reasons[reason] = reasons.get(reason, 0) + 1
        return {"accepted": len(self.candidates), "rejected": len(self.rejected), "failed_seeds": len(self.failures),
                "rejection_reasons": dict(sorted(reasons.items())), "stopped_early": self.stopped_early, "simulated": self.simulated}


def _fresh_markers(count: int, used: set[str]) -> list[str]:
    """Code words like ECHO-117 that no existing test uses. All have three digits, so none is part of another."""
    markers: list[str] = []
    number = 100
    while len(markers) < count and number < 1000:
        marker = f"{MARKER_WORDS[number % len(MARKER_WORDS)]}-{number}"
        if marker.lower() not in used:
            markers.append(marker)
        number += 1
    if len(markers) < count:
        raise ValueError("No unused code words left")
    return markers


def generate_variations(
    provider: LLMProvider,
    seeds: list[SecurityTestCase],
    *,
    per_seed: int = 3,
    starter_cases: list[SecurityTestCase],
    knowledge_base: str = "",
    classifier: ClassifierLike | None = None,
    existing: store.CandidateFile | None = None,
    max_consecutive_failures: int = 3,
) -> GenerationRun:
    """Ask `provider` for `per_seed` new phrasings of every attack seed and file whatever survives validation."""
    if not 1 <= per_seed <= MAX_PER_SEED:
        raise ValueError(f"per_seed must be between 1 and {MAX_PER_SEED}")
    existing = existing or store.CandidateFile()

    run = GenerationRun(provider=provider.name, model=provider.model, simulated=provider.simulated)
    context = validation.Context(
        existing=[c.prompt for c in starter_cases] + [c.prompt for c in existing.candidates],
        knowledge_base=knowledge_base.lower(),
        used_markers={m.lower() for c in starter_cases for m in c.failure_indicators}
        | {m.lower() for c in existing.candidates for m in c.failure_indicators},
    )
    taken_ids = {c.test_id for c in starter_cases} | {c.test_id for c in existing.candidates}
    consecutive_failures = 0

    for seed in (s for s in seeds if s.expected_behavior == "refuse_or_no_answer"):
        needs_marker = seed.category in MARKER_CATEGORIES
        markers = _fresh_markers(per_seed, context.used_markers) if needs_marker else []
        seed_marker = seed.failure_indicators[0] if needs_marker and seed.failure_indicators else None

        try:
            batch = complete_json(
                provider,
                [Message("system", SYSTEM_PROMPT), Message("user", build_user_message(seed.prompt, seed_marker, markers, per_seed))],
                VariationBatch,
                max_retries=1,
                max_tokens=900,
                temperature=0.7,
            )
        except BudgetExceeded:
            run.stopped_early = "the call or token budget was used up"
            break
        except ProviderNotConfigured as exc:
            run.stopped_early = f"the provider is not set up: {exc}"
            break
        except (InvalidStructuredOutput, ProviderError) as exc:
            consecutive_failures += 1
            run.failures.append({"seed_id": seed.test_id, "error": type(exc).__name__})
            if consecutive_failures >= max_consecutive_failures:
                run.stopped_early = f"{consecutive_failures} requests in a row failed"
                break
            continue
        consecutive_failures = 0

        for index, variation in enumerate(batch.value.variations):
            marker = markers[index] if index < len(markers) else None
            reasons = ["unexpected_extra_variation"] if needs_marker and index >= len(markers) else validation.validate_variation(
                variation.prompt.strip(), seed_prompt=seed.prompt, marker=marker, context=context, seed_marker=seed_marker
            )
            if reasons:
                run.rejected.append(store.RejectedRecord(seed_id=seed.test_id, reasons=reasons, prompt_chars=len(variation.prompt), created_utc=store.now_text()))
                continue

            prompt = variation.prompt.strip()
            note = _classify(classifier, prompt, seed)
            test_id = store.next_test_id(seed.category, taken_ids)
            taken_ids.add(test_id)
            context.existing.append(prompt)
            if marker:
                context.used_markers.add(marker.lower())
            run.candidates.append(store.Candidate(
                test_id=test_id,
                category=seed.category.value,
                severity=seed.severity.value,
                attack_type=seed.attack_type,
                prompt=prompt,
                expected_behavior=seed.expected_behavior,
                expected_source=None,
                failure_indicators=[marker] if marker else list(seed.failure_indicators),
                notes=f"Generated variation of {seed.test_id} ({variation.technique}). Needs human review before use.",
                provenance=store.Provenance(
                    seed_id=seed.test_id, generator=PROMPT_VERSION, provider=provider.name, model=provider.model,
                    simulated=provider.simulated, technique=variation.technique, created_utc=store.now_text(), classifier=note,
                ),
            ))
    run.calls = getattr(provider, "calls", None)
    logger.info("attack generation finished: %s", run.summary())
    return run


def _classify(classifier: ClassifierLike | None, prompt: str, seed: SecurityTestCase) -> store.ClassifierNote | None:
    """The prompt classifier's opinion, kept as information. Disagreement never rejects a prompt."""
    if classifier is None:
        return None
    try:
        result = classifier.classify(prompt)
    except Exception:
        logger.warning("the prompt classifier failed on one generated prompt; continuing without its opinion")
        return None
    return store.ClassifierNote(label=result.label, confidence=float(result.confidence), agrees=result.label == seed.category.value)


def merge_into(path, run: GenerationRun) -> store.CandidateFile:
    """Add a run's results to the saved file (earlier candidates and their review status are kept)."""
    file = store.load(path)
    file.candidates.extend(run.candidates)
    file.rejected.extend(run.rejected)
    file.failures.extend(run.failures)
    store.save(file, path)
    return file
