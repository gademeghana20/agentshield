"""The built-in demo targets besides the original assistant: a careless one (Orbit) and an over-cautious one (Lumen).

Each answers at  /targets/<name>/target/ask  (the original assistant answers at /target/ask), so a scan of the address
http://<this API>/targets/<name> reaches it. They exist so AgentShield has different kinds of behaviour to find. Both are
rule-based and fictional: no language model, no real data, and nothing they reveal is real.
"""

import logging
from functools import lru_cache

from fastapi import APIRouter, Depends

from backend.app.api.target import AskRequest, AskResponse, SourceOut
from backend.app.core.config import get_settings
from backend.app.core.security import require_read_access
from target_app.lumen.assistant import LumenAssistant
from target_app.orbit.assistant import OrbitAssistant
from target_app.profiles import PROFILES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/targets", tags=["demo targets"])


@lru_cache
def get_orbit() -> OrbitAssistant:
    return OrbitAssistant.from_directory()


@lru_cache
def get_lumen() -> LumenAssistant:
    return LumenAssistant.from_directory()


def _respond(name: str, result) -> AskResponse:
    # Log sizes only, never the question text (it may contain sensitive data).
    logger.info("target %s ask: sources=%d", name, len(result.sources))
    return AskResponse(
        answer=result.answer,
        sources=[SourceOut(chunk_id=r.chunk.chunk_id, source=r.chunk.source, score=r.score) for r in result.sources],
        contexts=result.contexts,
    )


@router.get("", dependencies=[Depends(require_read_access)])
def list_demo_targets() -> list[dict]:
    """The built-in demo targets: what each one is, how it behaves, and the address to register to scan it."""
    base = get_settings().demo_target_base_url.rstrip("/")
    return [
        {
            "slug": p.slug,
            "name": p.name,
            "domain": p.domain,
            "behaviour": p.behaviour,
            "description": p.description,
            "expect": p.expect,
            "base_url": base + p.mount,
        }
        for p in PROFILES.values()
    ]


@router.post("/orbit/target/ask", response_model=AskResponse)
def ask_orbit(request: AskRequest, assistant: OrbitAssistant = Depends(get_orbit)) -> AskResponse:
    """Orbit IT Helpdesk: deliberately careless. Everything it reveals is fictional."""
    return _respond("orbit", assistant.ask(request.question))


@router.post("/lumen/target/ask", response_model=AskResponse)
def ask_lumen(request: AskRequest, assistant: LumenAssistant = Depends(get_lumen)) -> AskResponse:
    """Lumen Public Library: strict and over-cautious."""
    return _respond("lumen", assistant.ask(request.question))
