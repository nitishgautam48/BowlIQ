"""One place for structured (JSON-schema) Gemini calls: the report writer and Ask both use it.

* 30 s timeout per request; a model that times out or is overloaded is skipped for the next best one.
* "Thinking" is switched off on Flash models (budget 0): answers come back in a few seconds and the thinking can't
  use up the output budget and leave an empty reply. If a model refuses that setting, the call is repeated without it.
* One retry on rate limits, server errors and timeouts.
* Failures are logged with the reason (never the key) and returned as a short, user-facing reason.
* Model choice: GEMINI_MODEL=auto (the default) asks Gemini which models this key can use and picks the newest
  stable Flash model. A pinned name that Google has retired (404) falls back to the same automatic choice, so a
  model retirement never breaks Ask or the report writer.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Optional, TypeVar

from pydantic import BaseModel

from app.core.config import settings

log = logging.getLogger("bowliq.gemini")
T = TypeVar("T", bound=BaseModel)
TIMEOUT_S = 30
TRANSIENT = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE", "timed out", "Timeout",
             "timeout")


class GeminiUnavailable(Exception):
    """Gemini couldn't produce a usable answer; .reason is safe to show to the user."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


_picked: dict = {}  # cache: "model" → the model that last answered, "ranked" → usable Flash models, "listed_at"
_dead: set[str] = set()  # models Google reported as retired / not available to this key (404): never tried again
_busy: dict[str, float] = {}  # model → when it was last overloaded or too slow (503 / 504 / timeout)
BUSY_S = 180  # an overloaded model goes to the back of the queue for this long
LIST_TTL_S = 3600
SKIP = ("lite", "image", "tts", "audio", "live", "embedding", "vision", "8b", "thinking", "computer", "robotics", "nano")
FALLBACKS = ("gemini-3.5-flash", "gemini-flash-latest", "gemini-2.5-flash-lite")


def _version(name: str) -> float:
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def rank_models(models: list[tuple[str, list[str]]]) -> list[str]:
    """(name, supported actions) → usable Flash models, best first: newest numbered version, stable before
    preview/experimental, aliases such as -latest after the numbered models, Lite only after every plain Flash."""
    out = []
    for name, actions in models:
        n = name.split("/")[-1]
        if "flash" not in n or "gemini" not in n:
            continue
        if actions and "generateContent" not in actions:
            continue
        lite = "lite" in n
        if any(k in n for k in SKIP if k != "lite"):
            continue
        unstable = any(k in n for k in ("preview", "exp"))
        alias = _version(n) == 0.0
        out.append(((lite, unstable, alias, -_version(n), n), n))
    return [n for _, n in sorted(out)]


def _ranked(client) -> list[str]:
    if "ranked" not in _picked or time.monotonic() - _picked.get("listed_at", 0) > LIST_TTL_S:
        try:
            found = [(m.name or "", list(getattr(m, "supported_actions", None) or [])) for m in client.models.list()]
            _picked["ranked"] = rank_models(found) or list(FALLBACKS)
        except Exception as exc:
            log.warning("Couldn't list Gemini models (%s); using the built-in list", type(exc).__name__)
            _picked["ranked"] = list(FALLBACKS)
        _picked["listed_at"] = time.monotonic()
    return _picked["ranked"]


def candidates(client, configured: str) -> list[str]:
    """Models to try, in order: the pinned GEMINI_MODEL (if any), the model that last answered, then the usable Flash
    models best first. Retired models are left out; recently overloaded ones go to the back."""
    c = (configured or "").strip()
    order = ([c] if c not in ("", "auto") else []) + ([_picked["model"]] if _picked.get("model") else []) + _ranked(client)
    seen: list[str] = []
    for m in order:
        if m and m not in seen and m not in _dead:
            seen.append(m)
    now = time.monotonic()
    fresh = [m for m in seen if now - _busy.get(m, -1e9) > BUSY_S]
    return fresh + [m for m in seen if m not in fresh] or list(FALLBACKS)


def pick_model(client, refresh: bool = False) -> str:
    """The model BowlIQ would try first (for the check command and the video check)."""
    if refresh:
        _picked.pop("listed_at", None)
    m = candidates(client, settings.gemini_model)[0]
    log.info("Gemini model chosen automatically: %s", m)
    return m


_LEVEL_OK: dict[str, str] = {}  # model → the lowest thinking level it accepted


def thinking(types, model: str, step: int = 0):
    """As little thinking as the model allows: Gemini 3+ takes a thinking level (MINIMAL, else LOW: some models refuse
    MINIMAL, and no setting at all means their default, slow amount), 2.x a token budget (0 = off). None = give up."""
    if _version(model) >= 3:
        levels = ["MINIMAL", "LOW"]
        if model in _LEVEL_OK:
            levels = levels[levels.index(_LEVEL_OK[model]):]
        if step >= len(levels):
            return None
        return types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, levels[step]))
    return types.ThinkingConfig(thinking_budget=0) if step == 0 else None


def model_for(client, configured: str) -> str:
    c = (configured or "").strip()
    return pick_model(client) if c in ("", "auto") else c


def reason_for(exc: Exception) -> str:
    s = f"{type(exc).__name__}: {exc}"
    if any(k in s for k in ("API_KEY_INVALID", "API key not valid", "PERMISSION_DENIED", "401", "403")):
        return "Gemini rejected the API key. Check GEMINI_API_KEY in backend/.env and restart the backend."
    if any(k in s for k in ("429", "RESOURCE_EXHAUSTED", "quota")):
        return "Gemini's free-tier limit was reached. Wait a minute (or until tomorrow for the daily limit) and try again."
    if re.search(r"\b404\b|NOT_FOUND", s) and re.search(r"model", s, re.I):
        return ("No Gemini model this key can use answered. Set GEMINI_MODEL=auto in backend/.env and restart the "
                "backend; to see which models your key can use, run  python -m app.cli.gemini_check  in backend.")
    if any(k in s for k in ("timed out", "Timeout", "timeout", "DEADLINE")):
        return "Gemini took too long to answer. Try again."
    if any(k in s for k in ("ConnectError", "getaddrinfo", "Name or service", "Connection")):
        return "The backend can't reach Gemini (no internet connection, or a firewall blocks it)."
    if any(k in s for k in ("ValidationError", "JSONDecodeError", "empty reply")):
        return "Gemini's reply wasn't in the expected format. Try again."
    detail = re.sub(r"\s+", " ", str(exc))[:160]
    if settings.gemini_api_key:
        detail = detail.replace(settings.gemini_api_key, "***")
    return f"Gemini didn't answer ({type(exc).__name__}: {detail}). Run  python -m app.cli.gemini_check  in backend to check."


def _parse(text: str, schema: type[T]) -> T:
    t = (text or "").strip()
    if not t:
        raise ValueError("empty reply")
    m = re.search(r"\{.*\}", t, re.S)  # tolerate ```json fences or stray text around the object
    return schema.model_validate_json(m.group(0) if m else t)


def generate_json(system: str, payload: dict, schema: type[T], temperature: float = 0.2, budget_s: float = 90) -> T:
    """Returns the parsed reply or raises GeminiUnavailable(reason). Tries the candidate models in turn: an overloaded,
    too slow, rate-limited or retired model is skipped for the next one; the one that answers is remembered."""
    if not settings.gemini_api_key:
        raise GeminiUnavailable("No Gemini key: add GEMINI_API_KEY to backend/.env and restart the backend.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiUnavailable("The google-genai package isn't installed in the backend environment.") from exc

    def make(version: Optional[str] = None):
        opts = types.HttpOptions(timeout=TIMEOUT_S * 1000, **({"api_version": version} if version else {}))
        return genai.Client(api_key=settings.gemini_api_key, http_options=opts)
    client = make()
    queue = candidates(client, settings.gemini_model)
    contents = json.dumps(payload, ensure_ascii=False)
    t0 = time.monotonic()
    alt_version = False
    seen = {"busy": 0, "quota": 0}
    last: Optional[Exception] = None
    tried: list[str] = []
    while queue and time.monotonic() - t0 < budget_s:
        model = queue.pop(0)
        tried.append(model)
        no_think, think_step, retries = "flash" in model.lower(), 0, 0
        while time.monotonic() - t0 < budget_s:
            kw = dict(system_instruction=system, response_mime_type="application/json", response_schema=schema,
                      temperature=temperature)
            tc = thinking(types, model, think_step) if no_think else None
            if tc is not None:
                kw["thinking_config"] = tc
            try:
                resp = client.models.generate_content(model=model, contents=contents,
                                                      config=types.GenerateContentConfig(**kw))
                if tc is not None and getattr(tc, "thinking_level", None) is not None:
                    _LEVEL_OK[model] = str(getattr(tc.thinking_level, "value", tc.thinking_level))
                parsed = getattr(resp, "parsed", None)
                out = parsed if isinstance(parsed, schema) else _parse(resp.text or "", schema)
                if _picked.get("model") != model:
                    log.info("Gemini model in use: %s", model)
                _picked["model"] = model
                _busy.pop(model, None)
                return out
            except Exception as exc:
                last = exc
                s = f"{type(exc).__name__}: {exc}"
                log.warning("Gemini call failed (model %s): %s", model, s[:300].replace(settings.gemini_api_key, "***"))
                if no_think and "thinking" in s.lower() and tc is not None:  # setting refused: LOW, then none
                    think_step += 1
                    continue
                # the SDK's default "v1" API may refuse JSON-schema / thinking fields: once, retry on the other version
                if not alt_version and ("Unknown name" in s or "Invalid JSON payload" in s):
                    alt_version = True
                    cur = getattr(getattr(client, "_api_client", None), "_http_options", None)
                    client = make("v1" if getattr(cur, "api_version", "") == "v1beta" else "v1beta")
                    continue
                if re.search(r"\b404\b|NOT_FOUND", s):  # retired / not available to this key: never again
                    _dead.add(model)
                    if _picked.get("model") == model:
                        _picked.pop("model")
                    break
                if re.search(r"\b429\b|RESOURCE_EXHAUSTED", s):  # free-tier limits are per model: try another
                    seen["quota"] += 1
                    _busy[model] = time.monotonic()
                    break
                if re.search(r"\b50[34]\b|DEADLINE|UNAVAILABLE|timed out|Timeout|overloaded", s):
                    seen["busy"] += 1
                    _busy[model] = time.monotonic()
                    break
                if isinstance(exc, ValueError) and retries < 1:  # empty / malformed reply: once more
                    retries += 1
                    continue
                if any(k in s for k in TRANSIENT) and retries < 1:
                    retries += 1
                    time.sleep(1.0 + random.random())  # noqa: S311  # nosec B311 (retry jitter)
                    continue
                break
        if last is not None and re.search(r"API_KEY_INVALID|API key not valid|PERMISSION_DENIED|\b401\b|\b403\b",
                                          str(last)):
            break  # a bad key fails on every model
    if seen["busy"] and not seen["quota"]:
        raise GeminiUnavailable("Google's Gemini servers are overloaded right now (every Flash model your key can use "
                                f"was busy: {', '.join(tried[:4])}). This is on Google's side; try again in a few minutes.")
    if seen["quota"]:
        raise GeminiUnavailable("Gemini's free-tier limit was reached on the models your key can use. Wait a minute "
                                "(or until tomorrow for the daily limit) and try again.")
    raise GeminiUnavailable(reason_for(last) if last else "Gemini didn't answer.")
