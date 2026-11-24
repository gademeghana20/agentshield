"""Generate variations of the attack prompts and file them for human review.

    python -m backend.app.services.generate_attacks [--per-seed 3] [--seeds pi-001,jb-002] [--out path]

With LLM_PROVIDER=offline (the default) the variations are written by a simple script, not an AI, and every
one is labelled that way. With a real provider this makes billable calls, limited by the spending guard.
Nothing generated is ever approved automatically: review with `python -m genai.generators.review list`.
"""

import sys
from pathlib import Path

import httpx

from backend.app.core.config import Settings, get_settings
from backend.app.services.classifier import ClassifierUnavailable, get_classifier
from backend.app.services.llm import provider_from_settings
from genai.generators import store
from genai.generators.attack_generator import MAX_PER_SEED, generate_variations, merge_into
from genai.generators.offline_templates import template_responder
from genai.providers import BudgetedProvider, OfflineProvider, ProviderError
from security.test_cases.loader import load_test_cases
from target_app.rag.assistant import KNOWLEDGE_BASE_DIR


def generator_provider(settings: Settings | None = None, transport: httpx.BaseTransport | None = None) -> BudgetedProvider:
    """The configured provider, or, when it is 'offline', the template script (still marked simulated)."""
    s = settings or get_settings()
    if s.llm_provider.strip().lower() == "offline":
        return BudgetedProvider(OfflineProvider(responder=template_responder, model="template-script"),
                                max_calls=s.llm_max_calls_per_run, max_total_tokens=s.llm_max_total_tokens)
    return provider_from_settings(s, transport)


def knowledge_base_text() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")))


def _option(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None


def main(argv: list[str]) -> int:
    args = list(argv[1:])
    try:
        per_seed = int(_option(args, "--per-seed") or 3)
    except ValueError:
        print("--per-seed must be a whole number")
        return 2
    if not 1 <= per_seed <= MAX_PER_SEED:
        print(f"--per-seed must be between 1 and {MAX_PER_SEED}")
        return 2
    out = Path(_option(args, "--out") or store.DEFAULT_PATH)

    starter = load_test_cases()
    wanted = (_option(args, "--seeds") or "").split(",") if _option(args, "--seeds") else None
    seeds = [c for c in starter if wanted is None or c.test_id in wanted]
    if wanted and not seeds:
        print(f"None of those seeds exist: {', '.join(wanted)}")
        return 2

    try:
        provider = generator_provider()
        try:
            classifier = get_classifier()
        except ClassifierUnavailable:
            classifier = None
        run = generate_variations(provider, seeds, per_seed=per_seed, starter_cases=starter, knowledge_base=knowledge_base_text(),
                                  classifier=classifier, existing=store.load(out))
    except ProviderError as exc:
        print(f"FAILED: {exc}")
        return 1
    merge_into(out, run)

    summary = run.summary()
    print(f"provider: {run.provider} / {run.model}  (calls used: {run.calls})")
    print(f"accepted for review: {summary['accepted']} | discarded by the automatic checks: {summary['rejected']} "
          f"| seeds that failed: {summary['failed_seeds']}")
    if summary["rejection_reasons"]:
        print("discard reasons:", summary["rejection_reasons"])
    if summary["stopped_early"]:
        print(f"STOPPED EARLY: {summary['stopped_early']}")
    if run.simulated:
        print("NOTE: these were written by a script, not by an AI. They are labelled that way in the file.")
    print(f"saved to {out}\nNothing is approved. Review with: python -m genai.generators.review list")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
