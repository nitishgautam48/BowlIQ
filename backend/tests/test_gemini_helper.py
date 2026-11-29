"""app.core.gemini: model choice and fallback (overloaded / retired / rate-limited models are skipped), thinking
settings, the v1beta retry, readable reasons, and Ask showing them."""
import dataclasses

import pytest
from pydantic import BaseModel

from app.ask import answer as A
from app.core import gemini as G
from app.core import llm
from app.core.config import settings


class Out(BaseModel):
    answer: str


OK = '{"answer": "ok"}'


def install(monkeypatch, behaviour, listed=("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")):
    """behaviour: model → list of exceptions / reply texts consumed per call (the last item repeats).
    Returns the list of (model, config, api_version) calls."""
    from google import genai
    calls = []

    class M:
        def __init__(self, name):
            self.name, self.supported_actions = f"models/{name}", ["generateContent"]

    class Models:
        def __init__(self, version):
            self.version = version

        def list(self):
            return [M(n) for n in listed]

        def generate_content(self, model, contents, config):
            calls.append((model, config, self.version))
            seq = behaviour.get(model, [RuntimeError(f"404 NOT_FOUND models/{model} is not found")])
            item = seq.pop(0) if len(seq) > 1 else seq[0]
            if callable(item) and not isinstance(item, Exception):
                item = item(self.version)
            if isinstance(item, Exception):
                raise item

            class R:
                text, parsed = item, None
            return R()

    class Client:
        def __init__(self, api_key=None, http_options=None):
            self.models = Models(getattr(http_options, "api_version", None))
    monkeypatch.setattr(genai, "Client", Client)
    return calls


@pytest.fixture
def key(monkeypatch):
    def use(model="auto"):
        s = dataclasses.replace(settings, gemini_api_key="test-key", gemini_model=model)
        monkeypatch.setattr(G, "settings", s)
        monkeypatch.setattr(llm, "settings", s)
    use()
    monkeypatch.setattr(G.time, "sleep", lambda s: None)
    for c in (G._picked, G._dead, G._busy, G._LEVEL_OK):
        c.clear()
    yield use
    for c in (G._picked, G._dead, G._busy, G._LEVEL_OK):
        c.clear()


def test_rank_numbered_newest_first_aliases_and_lite_last():
    models = [("models/gemini-2.5-flash", []), ("models/gemini-3.5-flash", []), ("models/gemini-flash-latest", []),
              ("models/gemini-3.8-flash-preview", []), ("models/gemini-3.5-flash-lite", []),
              ("models/gemini-3.5-flash-image", []), ("models/text-embedding-004", ["embedContent"]),
              ("models/gemini-3.5-pro", [])]
    assert G.rank_models(models) == ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-flash-latest",
                                     "gemini-3.8-flash-preview", "gemini-3.5-flash-lite"]


def test_the_users_log_falls_through_to_a_model_that_answers(monkeypatch, key):
    """Pinned gemini-flash-latest overloaded (503), gemini-2.5-flash retired (404 'no longer available to new users'),
    gemini-3.8-flash too slow (504): gemini-3.7-flash answers, is remembered, and the retired model is never retried."""
    key("gemini-flash-latest")
    calls = install(monkeypatch, {
        "gemini-flash-latest": [RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")],
        "gemini-2.5-flash": [RuntimeError("404 NOT_FOUND. This model models/gemini-2.5-flash is no longer available "
                                          "to new users.")],
        "gemini-3.8-flash": [RuntimeError("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete.")],
        "gemini-3.7-flash": [OK]}, listed=("gemini-3.8-flash", "gemini-3.7-flash", "gemini-2.5-flash"))
    assert G.generate_json("sys", {}, Out).answer == "ok"
    assert [c[0] for c in calls] == ["gemini-flash-latest", "gemini-3.8-flash", "gemini-3.7-flash"] or \
        [c[0] for c in calls][-1] == "gemini-3.7-flash"
    calls.clear()
    assert G.generate_json("sys", {}, Out).answer == "ok"
    # next time: the pinned model first (still overloaded → back of the queue), so 3.7 answers straight away
    assert calls[0][0] == "gemini-3.7-flash" and "gemini-2.5-flash" not in [c[0] for c in calls]


def test_retired_model_is_skipped_for_good(monkeypatch, key):
    calls = install(monkeypatch, {"gemini-3.8-flash": [RuntimeError("404 NOT_FOUND models/gemini-3.8-flash is no longer "
                                                                    "available")], "gemini-3.7-flash": [OK]})
    assert G.generate_json("sys", {}, Out).answer == "ok"
    assert "gemini-3.8-flash" in G._dead and [c[0] for c in calls] == ["gemini-3.8-flash", "gemini-3.7-flash"]


def test_everything_overloaded_says_so(monkeypatch, key):
    busy = [RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")]
    install(monkeypatch, {m: list(busy) for m in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")})
    with pytest.raises(G.GeminiUnavailable) as e:
        G.generate_json("sys", {}, Out)
    assert "overloaded" in e.value.reason and "Google" in e.value.reason


def test_rate_limit_moves_to_another_model_then_reports_the_limit(monkeypatch, key):
    q = [RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")]
    calls = install(monkeypatch, {"gemini-3.8-flash": list(q), "gemini-3.7-flash": [OK]})
    assert G.generate_json("sys", {}, Out).answer == "ok" and calls[-1][0] == "gemini-3.7-flash"
    G._picked.clear()
    G._busy.clear()
    install(monkeypatch, {m: list(q) for m in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")})
    with pytest.raises(G.GeminiUnavailable) as e:
        G.generate_json("sys", {}, Out)
    assert "limit" in e.value.reason


def test_bad_key_stops_at_once_with_a_readable_reason(monkeypatch, key):
    calls = install(monkeypatch, {m: [RuntimeError("400 INVALID_ARGUMENT API key not valid. API_KEY_INVALID")]
                                  for m in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")})
    with pytest.raises(G.GeminiUnavailable) as e:
        G.generate_json("sys", {}, Out)
    assert "GEMINI_API_KEY" in e.value.reason and len(calls) == 1


def test_thinking_settings(monkeypatch, key):
    """2.x: budget 0. 3.x: MINIMAL, or LOW where a model refuses MINIMAL (remembered); never 'no setting' first."""
    key("gemini-2.5-flash")
    calls = install(monkeypatch, {"gemini-2.5-flash": ['```json\n{"answer": "ok"}\n```']})
    assert G.generate_json("sys", {}, Out).answer == "ok" and calls[0][1].thinking_config.thinking_budget == 0
    key("gemini-3.8-flash")
    calls = install(monkeypatch, {"gemini-3.8-flash": [
        RuntimeError("400 INVALID_ARGUMENT Thinking level MINIMAL is not supported for this model."), OK]})
    assert G.generate_json("sys", {}, Out).answer == "ok"
    assert [str(c[1].thinking_config.thinking_level.value) for c in calls] == ["MINIMAL", "LOW"]
    calls.clear()
    assert G.generate_json("sys", {}, Out).answer == "ok" and calls[0][1].thinking_config.thinking_level.value == "LOW"


def test_unknown_field_retries_on_v1beta(monkeypatch, key):
    refuse = RuntimeError('400 INVALID_ARGUMENT Invalid JSON payload received. Unknown name "responseSchema"')
    calls = install(monkeypatch, {"gemini-3.8-flash": [lambda v: OK if v == "v1beta" else refuse]})
    assert G.generate_json("sys", {}, Out).answer == "ok"
    assert [c[2] for c in calls] == [None, "v1beta"]


def test_empty_replies_are_reported_as_format(monkeypatch, key):
    install(monkeypatch, {m: [""] for m in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")})
    with pytest.raises(G.GeminiUnavailable) as e:
        G.generate_json("sys", {}, Out)
    assert "format" in e.value.reason


def test_ask_shows_the_reason(monkeypatch, key):
    busy = [RuntimeError("503 UNAVAILABLE high demand")]
    install(monkeypatch, {m: list(busy) for m in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")})
    out = A.answer("How tall am I?", [{"id": "profile", "label": "Profile", "text": "height 183 cm"}], [])
    assert out["available"] is False and "overloaded" in out["answer"]
