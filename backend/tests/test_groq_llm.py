"""Groq client (OpenAI-compatible, simulated) and the provider order in app.core.llm."""
import dataclasses
import json

import pytest
from pydantic import BaseModel

from app.ask import answer as A
from app.core import gemini as G
from app.core import groq as Q
from app.core import llm
from app.core.config import settings


class Out(BaseModel):
    answer: str


class Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def fake(monkeypatch, behaviour, models=("openai/gpt-oss-120b", "llama-3.3-70b-versatile", "whisper-large-v3")):
    calls = []

    class C:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, path):
            return Resp(200, {"data": [{"id": m, "active": True, "context_window": 131072} for m in models]})

        def post(self, path, json=None):
            m = json["model"]
            calls.append((m, json))
            seq = behaviour.get(m, [(404, "model_not_found")])
            st, body = seq.pop(0) if len(seq) > 1 else seq[0]
            if st == 200:
                return Resp(200, {"choices": [{"message": {"content": body}}]})
            return Resp(st, body)
    monkeypatch.setattr(Q, "_http", lambda: C())
    return calls


@pytest.fixture
def keys(monkeypatch):
    def use(groq="gsk_test", gemini="", provider="auto", groq_model="auto"):
        s = dataclasses.replace(settings, groq_api_key=groq, gemini_api_key=gemini, llm_provider=provider,
                                groq_model=groq_model)
        for mod in (Q, G, llm):
            monkeypatch.setattr(mod, "settings", s)
    use()
    for c in (Q._state, Q._dead, Q._busy):
        c.clear()
    yield use
    for c in (Q._state, Q._dead, Q._busy):
        c.clear()


def test_rank_prefers_strong_chat_models_and_skips_audio():
    ids = Q.rank([{"id": "whisper-large-v3"}, {"id": "llama-3.1-8b-instant"}, {"id": "llama-3.3-70b-versatile"},
                  {"id": "some-new-model", "context_window": 200000}, {"id": "old", "active": False}])
    assert ids[:2] == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"] and "whisper-large-v3" not in ids
    assert "old" not in ids and "some-new-model" in ids


def test_json_reply_and_schema_in_system_message(monkeypatch, keys):
    calls = fake(monkeypatch, {"openai/gpt-oss-120b": [(200, '{"answer": "ok"}')]})
    assert Q.generate_json("Be brief.", {"q": 1}, Out).answer == "ok"
    body = calls[0][1]
    assert body["response_format"] == {"type": "json_object"} and "JSON schema" in body["messages"][0]["content"]


def test_busy_and_retired_models_fall_through(monkeypatch, keys):
    calls = fake(monkeypatch, {"openai/gpt-oss-120b": [(503, "over capacity")],
                               "llama-3.3-70b-versatile": [(200, '{"answer": "ok"}')]})
    assert Q.generate_json("s", {}, Out).answer == "ok"
    assert [c[0] for c in calls] == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    calls.clear()
    assert Q.generate_json("s", {}, Out).answer == "ok" and calls[0][0] == "llama-3.3-70b-versatile"  # remembered
    keys(groq_model="mixtral-8x7b-32768")  # pinned but decommissioned → skipped for good
    calls = fake(monkeypatch, {"mixtral-8x7b-32768": [(400, '{"error":{"code":"model_decommissioned","message":'
                                                      '"The model mixtral-8x7b-32768 has been decommissioned"}}')],
                               "llama-3.3-70b-versatile": [(200, '{"answer": "ok"}')]})
    assert Q.generate_json("s", {}, Out).answer == "ok" and "mixtral-8x7b-32768" in Q._dead


def test_bad_key_and_rate_limit_reasons(monkeypatch, keys):
    fake(monkeypatch, {m: [(401, '{"error":{"code":"invalid_api_key"}}')] for m in ("openai/gpt-oss-120b",)})
    with pytest.raises(G.GeminiUnavailable) as e:
        Q.generate_json("s", {}, Out)
    assert "GROQ_API_KEY" in e.value.reason
    Q._state.clear()
    fake(monkeypatch, {m: [(429, "rate_limit_exceeded")] for m in ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")})
    with pytest.raises(G.GeminiUnavailable) as e:
        Q.generate_json("s", {}, Out)
    assert "rate limit" in e.value.reason


def test_provider_order_and_fallback_to_gemini(monkeypatch, keys):
    keys(groq="gsk_test", gemini="g-key")
    assert llm.providers() == ["groq", "gemini"]
    fake(monkeypatch, {m: [(503, "over capacity")] for m in ("openai/gpt-oss-120b", "llama-3.3-70b-versatile")})
    monkeypatch.setattr(G, "generate_json", lambda *a, **k: Out(answer="from gemini"))
    assert llm.generate_json("s", {}, Out).answer == "from gemini"
    keys(groq="gsk_test", gemini="g-key", provider="gemini")
    assert llm.providers() == ["gemini"]
    keys(groq="", gemini="")
    assert not llm.available()
    out = A.answer("q", [{"id": "profile", "label": "Profile"}], [])
    assert out["available"] is False and "GROQ_API_KEY" in out["answer"]
