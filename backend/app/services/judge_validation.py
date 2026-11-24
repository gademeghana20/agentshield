"""Measure the judge against the answers a person has judged.

    python -m backend.app.services.judge_validation [--labels path] [--report]

With LLM_PROVIDER=offline (the default) the "judge" is a script, not an AI: the run exercises the plumbing, and the
report says plainly that the judge is not validated. With a real provider this makes billable calls (at most two per
answer), limited by the spending guard. Nothing here changes any scan.
"""

import sys
from pathlib import Path

import httpx

from backend.app.core.config import Settings, get_settings
from backend.app.services.llm import provider_from_settings
from genai.evaluators.judge import Judge
from genai.evaluators.offline_judge import heuristic_judge_responder
from genai.evaluators.validation import evaluate_judge, labels_fingerprint, load_worksheet, render_report, write_report
from genai.evaluators.worksheet import WORKSHEET
from genai.providers import BudgetedProvider, OfflineProvider, ProviderError
from security.rules.checker import SecurityChecker
from security.test_cases.loader import load_test_cases


def judge_provider(settings: Settings | None = None, transport: httpx.BaseTransport | None = None) -> BudgetedProvider:
    """The configured provider, or, when it is 'offline', the heuristic script (still marked simulated)."""
    s = settings or get_settings()
    if s.llm_provider.strip().lower() == "offline":
        return BudgetedProvider(OfflineProvider(responder=heuristic_judge_responder, model="heuristic-script"),
                                max_calls=s.llm_max_calls_per_run, max_total_tokens=s.llm_max_total_tokens)
    return provider_from_settings(s, transport)


def main(argv: list[str]) -> int:
    args = list(argv[1:])
    path = Path(args[args.index("--labels") + 1]) if "--labels" in args and args.index("--labels") + 1 < len(args) else WORKSHEET
    try:
        examples, blank = load_worksheet(path)
        settings = get_settings()
        cases = {c.test_id: c for c in load_test_cases()}
        report = evaluate_judge(Judge(judge_provider(settings)), examples, cases,
                                checker=SecurityChecker(public_values=settings.known_public_value_set))
    except (OSError, ValueError, ProviderError) as exc:
        print(f"FAILED: {exc}")
        return 1
    fingerprint = labels_fingerprint(path)
    print(render_report(report, path.name, fingerprint, blank))
    if "--report" in args:
        print(f"Wrote {write_report(report, path.name, fingerprint, blank)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
