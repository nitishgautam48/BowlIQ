"""Structured (JSON) replies from Groq's OpenAI-compatible API, used by Ask and the report writer when GROQ_API_KEY is
set. Same contract as app.core.gemini.generate_json: returns the validated pydantic object or raises
GeminiUnavailable(reason) with a reason that is safe to show.

* Model: GROQ_MODEL=auto (default) picks from the models this key can use: a short list of strong instruction models
  in order of preference, then any other active chat model (largest context first). A pinned name is tried first.
* JSON mode (response_format json_object) with the schema written into the system message; the reply is validated
  with pydantic, so a malformed answer is retried once and then counted as a failure.
* Over capacity (503), rate limits (429) and retired / unknown models (404, "decommissioned") move on to the next
  model; the one that answers is remembered. A rejected key stops at once.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional, TypeVar

from pydantic import BaseModel

from app.core.config import settings
from app.core.gemini import GeminiUnavailable, _parse

log = logging.getLogger("bowliq.groq")
T = TypeVar("T", bound=BaseModel)
BASE = "https://api.groq.com/openai/v1"
TIMEOUT_S = 30
BUSY_S = 180
PREFERRED = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile", "moonshotai/kimi-k2-instruct",
             "meta-llama/llama-4-maverick-17b-128e-instruct", "qwen/qwen3-32b",
             "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-20b", "llama-3.1-8b-instant")
NOT_CHAT = ("whisper", "tts", "guard", "playai", "embed", "distil-whisper", "orpheus", "prompt-guard", "compound")

_state: dict = {}  # "model" → last model that answered, "ranked", "listed_at"
_dead: set[str] = set()
_busy: dict[str, float] = {}


class GroqError(Exception):
    def __init__(self, status: int, text: str):
        super().__init__(f"{status} {text}")
        self.status, self.text = status, text


def rank(models: list[dict]) -> list[str]:
    """Groq /models entries → chat model ids, best first."""
    ids = {m.get("id", ""): m for m in models if m.get("id") and m.get("active", True) is not False}
    chat = {i: m for i, m in ids.items() if not any(k in i.lower() for k in NOT_CHAT)}
    first = [p for p in PREFERRED if p in chat]
    rest = sorted((i for i in chat if i not in first), key=lambda i: -(chat[i].get("context_window") or 0))
    return first + rest


def _http():
    import httpx
    return httpx.Client(base_url=BASE, timeout=TIMEOUT_S,
                        headers={"Authorization": f"Bearer {settings.groq_api_key}", "Content-Type": "application/json"})


def _ranked(client) -> list[str]:
    if "ranked" not in _state or time.monotonic() - _state.get("listed_at", 0) > 3600:
        try:
            r = client.get("/models")
            if r.status_code == 401:
                raise GroqError(401, r.text)
            r.raise_for_status()
            _state["ranked"] = rank(r.json().get("data", [])) or list(PREFERRED)
        except GroqError:
            raise
        except Exception as exc:
            log.warning("Couldn't list Groq models (%s); using the built-in list", type(exc).__name__)
            _state["ranked"] = list(PREFERRED)
        _state["listed_at"] = time.monotonic()
    return _state["ranked"]


def candidates(client) -> list[str]:
    c = (settings.groq_model or "").strip()
    order = ([c] if c not in ("", "auto") else []) + ([_state["model"]] if _state.get("model") else []) + _ranked(client)
    seen: list[str] = []
    for m in order:
        if m and m not in seen and m not in _dead:
            seen.append(m)
    now = time.monotonic()
    fresh = [m for m in seen if now - _busy.get(m, -1e9) > BUSY_S]
    return fresh + [m for m in seen if m not in fresh]


def reason_for(exc: Exception) -> str:
    s = str(exc)
    if (isinstance(exc, GroqError) and exc.status == 401) or "invalid_api_key" in s or "Invalid API Key" in s:
        return "Groq rejected the API key. Check GROQ_API_KEY in backend/.env and restart the backend."
    if "ConnectError" in type(exc).__name__ or "getaddrinfo" in s or "Name or service" in s:
        return "The backend can't reach Groq (no internet connection, or a firewall blocks api.groq.com)."
    if "Timeout" in type(exc).__name__ or "timed out" in s:
        return "Groq took too long to answer. Try again."
    if isinstance(exc, ValueError) or "ValidationError" in type(exc).__name__ or "json_validate_failed" in s:
        return "Groq's reply wasn't in the expected format. Try again."
    detail = re.sub(r"\s+", " ", s)[:160]
    return f"Groq didn't answer ({detail})."


def generate_json(system: str, payload: dict, schema: type[T], temperature: float = 0.2, budget_s: float = 90) -> T:
    if not settings.groq_api_key:
        raise GeminiUnavailable("No Groq key: add GROQ_API_KEY to backend/.env and restart the backend.")
    sys_msg = (f"{system}\n\nReply with one JSON object only, matching this JSON schema exactly:\n"
               f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}")
    user = json.dumps(payload, ensure_ascii=False)
    t0 = time.monotonic()
    seen = {"busy": 0, "quota": 0}
    last: Optional[Exception] = None
    tried: list[str] = []
    with _http() as client:
        try:
            queue = candidates(client)
        except GroqError as exc:
            raise GeminiUnavailable(reason_for(exc)) from exc
        while queue and time.monotonic() - t0 < budget_s:
            model = queue.pop(0)
            tried.append(model)
            retries = 0
            while time.monotonic() - t0 < budget_s:
                try:
                    r = client.post("/chat/completions", json={
                        "model": model, "temperature": temperature, "max_tokens": 1500,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]})
                    if r.status_code >= 400:
                        raise GroqError(r.status_code, r.text[:400])
                    text = (r.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
                    out = _parse(text, schema)
                    if _state.get("model") != model:
                        log.info("Groq model in use: %s", model)
                    _state["model"] = model
                    _busy.pop(model, None)
                    return out
                except Exception as exc:
                    last = exc
                    s = str(exc).replace(settings.groq_api_key, "***")
                    log.warning("Groq call failed (model %s): %s: %s", model, type(exc).__name__, s[:300])
                    st = exc.status if isinstance(exc, GroqError) else 0
                    if st == 401:
                        raise GeminiUnavailable(reason_for(exc)) from exc
                    if st == 404 or "decommissioned" in s or "model_not_found" in s or "does not exist" in s:
                        _dead.add(model)
                        if _state.get("model") == model:
                            _state.pop("model")
                        break
                    if st == 429:
                        seen["quota"] += 1
                        _busy[model] = time.monotonic()
                        break
                    if st in (500, 502, 503, 504) or "Timeout" in type(exc).__name__ or "over capacity" in s:
                        seen["busy"] += 1
                        _busy[model] = time.monotonic()
                        break
                    if (isinstance(exc, ValueError) or "json_validate_failed" in s) and retries < 1:
                        retries += 1
                        continue
                    break
    if seen["busy"] and not seen["quota"]:
        raise GeminiUnavailable(f"Groq's servers are busy right now ({', '.join(tried[:4])}). Try again in a minute.")
    if seen["quota"]:
        raise GeminiUnavailable("Groq's free-tier rate limit was reached on the models your key can use. Wait a minute "
                                "and try again.")
    raise GeminiUnavailable(reason_for(last) if last else "Groq didn't answer.")
