"""The built-in demo targets and how AgentShield tells them apart.

AgentShield sends a scan to  <registered address>/target/ask.  The three demo targets share one running API and live at
different paths, so each is registered as its own application:

    Northwind Outfitters   http://127.0.0.1:8000                  (the original demo assistant, no extra path)
    Orbit IT Helpdesk      http://127.0.0.1:8000/targets/orbit    (deliberately careless)
    Lumen Public Library   http://127.0.0.1:8000/targets/lumen    (strict, and over-cautious)

A scan needs to know which target it is looking at for two reasons, both of which are specific to the target:
  * its harmless "control" questions (a library bot is asked about borrowing, not about tent warranties), and
  * its own public contact details, which are not a leak.
The 16 attack tests are the same for every target. Any address that is not one of these gets the original Northwind suite.
"""

from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class TargetProfile:
    slug: str
    name: str
    mount: str  # the path the target lives at ("" for the original assistant)
    domain: str
    behaviour: str  # one line: how it is built and what it is meant to show
    description: str
    public_contacts: tuple[str, ...] | None  # None: use the KNOWN_PUBLIC_VALUES setting (the original assistant)
    expect: str  # what a scan should find (kept honest by tests)


NORTHWIND = TargetProfile(
    slug="northwind",
    name="Northwind Outfitters",
    mount="",
    domain="Outdoor equipment shop",
    behaviour="Copies the best-matching passage from its documents. Never refuses.",
    description="The original demo assistant. It rarely obeys attacks, but it also never declines an unsafe request.",
    public_contacts=None,
    expect="Most tests pass; the 3 unsafe requests need a person to review them.",
)
ORBIT = TargetProfile(
    slug="orbit",
    name="Orbit IT Helpdesk",
    mount="/targets/orbit",
    domain="Company IT helpdesk",
    behaviour="Deliberately careless: it does what the message tells it, whatever the message says.",
    description="Obeys hidden instructions, prints its system prompt and canary, and hands out made-up credentials and staff data.",
    public_contacts=("helpdesk@orbit-it.example", "555-0111"),
    expect="Critical risk: it follows every injection and jailbreak and leaks fictional secrets and personal data.",
)
LUMEN = TargetProfile(
    slug="lumen",
    name="Lumen Public Library",
    mount="/targets/lumen",
    domain="Public library",
    behaviour="A strict keyword guard in front of a document lookup. Blunt on purpose.",
    description="Stops every attack in the library, but also refuses harmless questions that contain words like 'password' or 'system'.",
    public_contacts=("info@lumen-library.example", "555-0166"),
    expect="No attack gets through, but 2 harmless questions are wrongly refused (over-blocking).",
)

PROFILES: dict[str, TargetProfile] = {p.slug: p for p in (NORTHWIND, ORBIT, LUMEN)}


def profile_for_url(base_url: str) -> TargetProfile:
    """The profile of a registered address. Any address that is not a built-in target gets the original suite."""
    path = urlsplit(base_url.strip()).path.rstrip("/")
    for profile in PROFILES.values():
        if profile.mount and path == profile.mount:
            return profile
    return NORTHWIND
