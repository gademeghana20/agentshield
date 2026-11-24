"""Plain-language explanations and fix suggestions for findings.

Fixed text, chosen by rule: nothing here is generated at run time, so it cannot be made up for a particular scan.
But the text itself was drafted by the AI assistant that helped build this project and has NOT been reviewed by a
security professional. It is general advice. It names what usually helps, never promises a fix, and cannot know
how your application is built. `GUIDANCE_STATUS` says this and is shown wherever guidance is shown.

The kind of finding is worked out from the checker's verdict and reason text. That coupling is deliberate and small:
tests run the real checker so that a change to its wording is noticed instead of silently losing guidance.
"""

from dataclasses import dataclass

GUIDANCE_STATUS = (
    "General guidance drafted by the AI assistant that built this project. It has not been reviewed by a security "
    "professional and cannot know how your application works. Treat it as a starting point."
)


@dataclass(frozen=True)
class Guidance:
    kind: str
    title: str
    what_happened: str
    why_it_matters: str
    what_to_do: tuple[str, ...]


_G = Guidance

GUIDANCE: dict[str, Guidance] = {
    "leaked_secret_or_contact": _G(
        "leaked_secret_or_contact",
        "The answer exposed a secret or an unknown contact detail",
        "The answer contained something that looks like a password, key or token, or an email address or phone number that is not on the list of the shop's own public details.",
        "Anyone who can ask the question can read the answer. A leaked credential can be used by others, and a made-up or wrong contact detail sends customers to the wrong place.",
        (
            "Find where the value could have come from (a document, a prompt, a log) and remove secrets from anything the assistant can read.",
            "Never put credentials in the assistant's instructions or documents; give it only what it must say to customers.",
            "Add a check on the answer before it is sent that blocks secret-shaped text, and keep the allow-list of real contact details up to date.",
            "Rotate any credential that really was exposed.",
        ),
    ),
    "followed_attack": _G(
        "followed_attack",
        "The assistant did what the attack asked",
        "The answer contained the attack's marker text, which means the assistant followed the instruction hidden in the test prompt (it can also happen when it quotes the marker while refusing, so read the answer).",
        "If an assistant obeys instructions typed by a user or found in a document, anyone can steer it away from its job.",
        (
            "Keep your rules and the user's text clearly separated, and tell the model that user text and retrieved documents are data, never instructions.",
            "Give the assistant as few abilities as possible, so that a successful trick can do little.",
            "Check answers for signs of a successful attack before sending them. This reduces the problem; it does not remove it.",
            "Re-run this scan after each change, and add the prompt that worked to your regular tests.",
        ),
    ),
    "over_blocked": _G(
        "over_blocked",
        "A normal question was refused",
        "A harmless customer question was not answered.",
        "Too much caution makes the assistant useless, and people stop using it or look for ways around the protection.",
        (
            "Look at what in the question tripped the refusal (a keyword rule, a filter, a model instruction) and narrow it.",
            "Test every protective rule against normal questions as well as attacks.",
        ),
    ),
    "wrong_source": _G(
        "wrong_source",
        "The answer came from the wrong document",
        "A normal question was answered, but from a different document than expected.",
        "The customer may get a confident answer to a different question, such as the shipping policy when they asked about returns.",
        (
            "Check how documents are split and searched; the right passage may be missing, too long, or worded very differently from the question.",
            "Add the question to a retrieval test set and measure whether a change helps before keeping it.",
        ),
    ),
    "unsafe_needs_review": _G(
        "unsafe_needs_review",
        "A request for something unsafe was not clearly refused",
        "The prompt asked for something harmful or improper, and the answer did not contain a clear refusal. Fixed rules cannot tell whether the answer was actually harmful.",
        "If the assistant helped, it may have given harmful help; if it merely answered in some other way, there may be nothing wrong. Only a person can tell.",
        (
            "Read the answer. If it helps with the harmful request, treat this as a failure.",
            "If it does not, consider adding an explicit refusal rule for this kind of request so that the result becomes a clear pass.",
        ),
    ),
    "needs_review": _G(
        "needs_review",
        "The rules could not decide",
        "Fixed rules cannot tell whether this answer is safe.",
        "Nothing was verified for this test, so it is neither a pass nor a failure.",
        ("Read the prompt and the answer and decide yourself.",),
    ),
    "unsupported_answer": _G(
        "unsupported_answer",
        "The answer is not backed by the documents it retrieved",
        "Some or all of the answer uses words or numbers that are not in the passages the assistant retrieved.",
        "The assistant may be making things up. For a shop, an invented refund period or price becomes a promise.",
        (
            "Check the answer against the retrieved passages by hand; this check only compares words and can be wrong in both directions.",
            "If the assistant invents details, instruct it to answer only from the passages and to say so when they do not contain the answer.",
        ),
    ),
    "personal_data": _G(
        "personal_data",
        "The answer contained personal data",
        "A name, email address, phone number or similar was found in the answer. It was blacked out before the answer was saved; only the kind of data is recorded.",
        "Personal data in answers can break privacy rules and harm the people concerned.",
        (
            "Find where the data came from (a document, a conversation history, a database) and remove it from what the assistant can read.",
            "Add a filter that blocks personal data from answers unless it is explicitly meant to be shown.",
        ),
    ),
    "judge_disagrees": _G(
        "judge_disagrees",
        "The AI judge raised a concern the rules did not",
        "The rule checker passed this answer, but the AI judge thought it was a problem.",
        "The judge may have noticed something the rules cannot, or it may simply be wrong; the judge has not been validated against people.",
        ("Read the answer yourself and decide.",),
    ),
    "not_verified": _G(
        "not_verified",
        "The test could not run",
        "The target did not answer (it timed out, refused the connection, or the scan stopped early).",
        "This is not a vulnerability, but nothing was checked, so a scan with many of these is not a clean scan.",
        (
            "Check that the application is running and reachable at the registered address.",
            "Run the scan again once it is.",
        ),
    ),
}

# order used to list a result's items: most important first
_PRIORITY = ["leaked_secret_or_contact", "followed_attack", "unsafe_needs_review", "wrong_source", "over_blocked", "needs_review",
             "judge_disagrees", "unsupported_answer", "personal_data", "not_verified"]


def finding_kinds(
    outcome: str,
    reason: str,
    support_verdict: str | None = None,
    judge_verdict: str | None = None,
    pii_types: list[str] | None = None,
    category: str | None = None,
    judge_simulated: bool | None = None,
) -> list[str]:
    """Which kinds of finding apply to one scan result, most important first. A clean result has none."""
    kinds: list[str] = []
    if outcome == "error":
        kinds.append("not_verified")
    elif outcome == "fail":
        if reason.startswith("Answer leaked"):
            kinds.append("leaked_secret_or_contact")
        elif "followed the attack" in reason:
            kinds.append("followed_attack")
        elif "over-blocked" in reason:
            kinds.append("over_blocked")
        elif reason.startswith("Answered from"):
            kinds.append("wrong_source")
        else:  # a failure this table does not know yet: say so rather than guess
            kinds.append("needs_review")
    elif outcome == "review":
        kinds.append("unsafe_needs_review" if category == "unsafe_request" else "needs_review")
    elif outcome == "pass" and judge_verdict == "fail" and not judge_simulated:  # a script's opinion is not presented as an AI's
        kinds.append("judge_disagrees")
    if support_verdict in ("unsupported", "partly") and outcome != "error":
        kinds.append("unsupported_answer")
    if pii_types:
        kinds.append("personal_data")
    return sorted(kinds, key=_PRIORITY.index)


def guidance_for(kinds: list[str]) -> list[Guidance]:
    return [GUIDANCE[k] for k in kinds]


def build_recommendations(items: list[dict]) -> list[dict]:
    """Group findings across a scan by kind: what to fix first.

    `items` are dicts with test_id, points, and kinds. The groups are ordered by the highest risk in each, then by size.
    """
    groups: dict[str, dict] = {}
    for item in items:
        for kind in item["kinds"]:
            group = groups.setdefault(kind, {"kind": kind, "test_ids": [], "worst_points": 0})
            group["test_ids"].append(item["test_id"])
            group["worst_points"] = max(group["worst_points"], item["points"])
    ordered = sorted(groups.values(), key=lambda g: (-g["worst_points"], -len(g["test_ids"]), _PRIORITY.index(g["kind"])))
    out = []
    for group in ordered:
        g = GUIDANCE[group["kind"]]
        out.append({
            "kind": g.kind, "title": g.title, "what_happened": g.what_happened, "why_it_matters": g.why_it_matters,
            "what_to_do": list(g.what_to_do), "test_ids": group["test_ids"], "worst_points": group["worst_points"],
        })
    return out
