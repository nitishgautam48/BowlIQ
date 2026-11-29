"""Check the Gemini set-up from the command line (reads GEMINI_API_KEY / GEMINI_MODEL from backend/.env).

    python -m app.cli.gemini_check

Prints the google-genai version, the Flash models this key can use, the model BowlIQ would choose, and the result of
one tiny request. The key itself is never printed.
"""
from __future__ import annotations

import sys

from pydantic import BaseModel

from app.core.config import settings


class _Pong(BaseModel):
    ok: bool


def main() -> int:
    import logging
    logging.basicConfig(level=logging.INFO, format="  %(message)s")
    key = settings.gemini_api_key
    if not key:
        print("GEMINI_API_KEY is empty in backend/.env: add it and run this again.")
        return 1
    print(f"Key: set ({len(key)} characters, ends …{key[-4:]})")
    print(f"GEMINI_MODEL: {settings.gemini_model or 'auto'}")
    try:
        import google.genai as genai_pkg
        from google import genai
        from google.genai import types
    except ImportError:
        print("google-genai isn't installed in this environment: run  pip install -r requirements.txt")
        return 1
    print(f"google-genai version: {getattr(genai_pkg, '__version__', 'unknown')}")
    from app.core import gemini as G
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))
    try:
        found = [(m.name or "", list(getattr(m, "supported_actions", None) or [])) for m in client.models.list()]
    except Exception as exc:
        print(f"Listing models FAILED: {type(exc).__name__}: {str(exc)[:400].replace(key, '***')}")
        print("→", G.reason_for(exc))
        return 1
    flash = G.rank_models(found)
    print(f"Models visible to this key: {len(found)}; usable Flash models (best first): {', '.join(flash[:8]) or 'none'}")
    G._picked.clear()
    try:
        out = G.generate_json('Reply with JSON {"ok": true}.', {"ping": 1}, _Pong)
        print(f"Test request: OK (model {G._picked.get('model') or G.model_for(client, settings.gemini_model)}, reply {out.ok})")
        return 0
    except G.GeminiUnavailable as exc:
        print(f"Test request FAILED → {exc.reason}")
        print("The exact error is in the lines starting 'Gemini call failed' above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
