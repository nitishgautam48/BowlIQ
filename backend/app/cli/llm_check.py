"""Check the language-model set-up for Ask and the report text (reads backend/.env). Keys are never printed.

    python -m app.cli.llm_check

Groq (GROQ_API_KEY): lists the chat models the key can use and sends one tiny request.
Gemini (GEMINI_API_KEY): the same, via app.cli.gemini_check.
"""
from __future__ import annotations

import logging
import sys

from pydantic import BaseModel

from app.core.config import settings


class _Pong(BaseModel):
    ok: bool


def check_groq() -> bool:
    key = settings.groq_api_key
    print(f"\n── Groq ──  key: set ({len(key)} characters, ends …{key[-4:]})   GROQ_MODEL: {settings.groq_model}")
    from app.core import groq
    from app.core.gemini import GeminiUnavailable
    try:
        with groq._http() as c:
            r = c.get("/models")
        if r.status_code >= 400:
            print(f"Listing models FAILED: HTTP {r.status_code}: {r.text[:300]}")
            print("→", groq.reason_for(groq.GroqError(r.status_code, r.text)))
            return False
        ranked = groq.rank(r.json().get("data", []))
        print(f"Chat models visible to this key (best first): {', '.join(ranked[:8]) or 'none'}")
    except Exception as exc:
        print(f"Listing models FAILED: {type(exc).__name__}: {str(exc)[:300]}")
        print("→", groq.reason_for(exc))
        return False
    try:
        out = groq.generate_json('Reply with JSON {"ok": true}.', {"ping": 1}, _Pong)
        print(f"Test request: OK (model {groq._state.get('model')}, reply {out.ok})")
        return True
    except GeminiUnavailable as exc:
        print(f"Test request FAILED → {exc.reason}")
        return False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="  %(message)s")
    from app.core import llm
    print(f"Provider order for Ask and report text: {llm.name()}  (BOWLIQ_LLM_PROVIDER={settings.llm_provider})")
    if not llm.available():
        print("No GROQ_API_KEY or GEMINI_API_KEY in backend/.env: add one and run this again.")
        return 1
    ok = []
    if settings.groq_api_key:
        ok.append(check_groq())
    if settings.gemini_api_key:
        print("\n── Gemini ──")
        from app.cli import gemini_check
        ok.append(gemini_check.main() == 0)
    print("\nResult:", "at least one provider works: Ask will answer." if any(ok) else "no provider answered (see above).")
    return 0 if any(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
