"""Which language model writes Ask answers and the report text: Groq and/or Gemini.

BOWLIQ_LLM_PROVIDER=auto (default): Groq first when GROQ_API_KEY is set, Gemini when GEMINI_API_KEY is set; if the
first one is busy, rate-limited or fails, the other is tried. groq / gemini: only that one.
Either way the caller's rules are the same (only the user's stored numbers, a number check on every reply).
"""
from __future__ import annotations

import logging
from typing import TypeVar

from pydantic import BaseModel

from app.core.config import settings
from app.core.gemini import GeminiUnavailable

log = logging.getLogger("bowliq.llm")
last: dict[str, str] = {}  # "provider" → the provider that wrote the last reply (groq / gemini)
T = TypeVar("T", bound=BaseModel)


def providers() -> list[str]:
    p = (settings.llm_provider or "auto").lower()
    have = {"groq": bool(settings.groq_api_key), "gemini": bool(settings.gemini_api_key)}
    order = [p] if p in ("groq", "gemini") else ["groq", "gemini"]
    return [x for x in order if have[x]]


def available() -> bool:
    return bool(providers())


def name() -> str:
    ps = providers()
    return " → ".join(p.capitalize() for p in ps) if ps else "none"


def generate_json(system: str, payload: dict, schema: type[T], temperature: float = 0.2) -> T:
    ps = providers()
    if not ps:
        raise GeminiUnavailable("No language model key: add GROQ_API_KEY or GEMINI_API_KEY to backend/.env and restart "
                                "the backend.")
    reasons = []
    for p in ps:
        try:
            if p == "groq":
                from app.core import groq
                out = groq.generate_json(system, payload, schema, temperature, budget_s=60 if len(ps) > 1 else 90)
            else:
                from app.core import gemini
                out = gemini.generate_json(system, payload, schema, temperature, budget_s=60 if len(ps) > 1 else 90)
            last["provider"] = p
            return out
        except GeminiUnavailable as exc:
            log.warning("%s unavailable: %s", p, exc.reason)
            reasons.append(exc.reason)
    raise GeminiUnavailable(" ".join(reasons))
