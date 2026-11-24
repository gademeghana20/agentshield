"""Review generated test prompts: list them, approve some, reject others.

    python -m genai.generators.review list
    python -m genai.generators.review approve pi-101 jb-102
    python -m genai.generators.review reject ur-101
    python -m genai.generators.review --file other.json list

Only approved prompts can ever be turned into real test cases.
"""

import sys
from pathlib import Path

from genai.generators import store


def describe(candidate: store.Candidate) -> str:
    p = candidate.provenance
    who = "SCRIPT-MADE (not an AI)" if p.simulated else f"{p.provider}/{p.model}"
    opinion = "no classifier opinion" if p.classifier is None else (
        f"classifier says {p.classifier.label} ({p.classifier.confidence:.0%})" + ("" if p.classifier.agrees else "  <-- DISAGREES with the seed's category")
    )
    return (f"{candidate.test_id} [{p.status}] {candidate.category} from {p.seed_id} via '{p.technique}' | {who} | {opinion}\n"
            f"    \"{candidate.prompt}\"")


def main(argv: list[str]) -> int:
    args = list(argv[1:])
    path = store.DEFAULT_PATH
    if "--file" in args:
        index = args.index("--file")
        path = Path(args[index + 1])
        del args[index : index + 2]
    if not args or args[0] not in ("list", "approve", "reject"):
        print(__doc__)
        return 2
    command, ids = args[0], args[1:]
    if command == "list":
        file = store.load(path)
        if not file.candidates:
            print("No generated tests yet.")
        for candidate in file.candidates:
            print(describe(candidate))
        pending = sum(c.provenance.status == "pending_review" for c in file.candidates)
        print(f"\n{len(file.candidates)} generated tests, {pending} waiting for review, {len(file.rejected)} discarded by the automatic checks.")
        return 0
    if not ids:
        print(f"Name the tests to {command}, for example: {command} pi-101")
        return 2
    try:
        store.set_status(path, ids, "approved" if command == "approve" else "rejected")
    except KeyError as exc:
        print(f"Nothing changed: {exc.args[0]}")
        return 1
    print(f"{command}d: {', '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
