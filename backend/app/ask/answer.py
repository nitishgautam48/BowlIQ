"""Answer a question from retrieved documents with Gemini (free tier), citations and the number check.

Rules for the model: use only the documents; every number must appear in them (checked with the report generator's
invented_numbers); cite the document ids each sentence relies on; when the documents don't answer the question, reply
exactly NO_DATA. Invalid answers are retried once with the reason, then replaced by a safe reply.
"""
from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel

from app.core import llm
from app.core.gemini import GeminiUnavailable
from app.report.generator import invented_numbers

log = logging.getLogger("bowliq.ask")
NO_DATA = "I don't have data for that."
SYSTEM = """You are BowlIQ's analysis assistant for a fast bowler. You answer questions about THEIR OWN stored data.
Rules you must follow exactly:
- Use ONLY the documents given (JSON). Do not use outside knowledge about the bowler. General coaching advice must
  come from the documents' coaching notes (cues, drills, why).
- Every number you write must appear in the documents. Never compute, convert, average, round differently or estimate.
- Cite the id of every document you used in "citations" (e.g. "session:abc", "delivery:xyz", "trend:runup_speed").
- If the documents don't contain what's needed, set no_data true and answer exactly: I don't have data for that.
- Plain English, calm coaching voice, at most 6 sentences. No medical diagnosis.
- Output JSON only, matching the schema."""


class AskOut(BaseModel):
    answer: str
    citations: list[str]
    no_data: bool


def _call(question: str, docs: list[dict], history: list[dict], feedback: Optional[str]) -> Optional[AskOut]:
    """One Gemini call through app.core.gemini (timeouts, retries, reasons). Raises GeminiUnavailable(reason)."""
    payload = {"documents": docs, "conversation": history[-6:], "question": question}
    if feedback:
        payload["previous_answer_problem"] = feedback
    return llm.generate_json(SYSTEM, payload, AskOut, temperature=0.2)


def check(out: AskOut, docs: list[dict]) -> Optional[str]:
    """The reason an answer is unacceptable, or None."""
    ids = {d["id"] for d in docs}
    if out.no_data:
        return None
    bad = invented_numbers(out.answer, docs)
    if bad:
        return f"These numbers are not in the documents: {', '.join(bad[:5])}. Use only numbers from the documents."
    cited = [c for c in out.citations if c in ids]
    if not cited:
        return "Cite the ids of the documents you used."
    return None


def answer(question: str, docs: list[dict], history: list[dict], call=_call) -> dict:
    labels = {d["id"]: d.get("label", d["id"]) for d in docs}
    if not llm.available() and call is _call:
        return {"available": False, "answer": "Ask needs a free language-model key: add GROQ_API_KEY (or "
                "GEMINI_API_KEY) to backend/.env and restart the backend. Meanwhile, here's the data your question would use.",
                "citations": [{"id": i, "label": labels[i]} for i in list(labels)[:5]], "no_data": False, "checked": True}
    if not docs:
        return {"available": True, "answer": NO_DATA, "citations": [], "no_data": True, "checked": True}
    feedback = None
    for _ in range(2):
        try:
            out = call(question, docs, history, feedback)
        except GeminiUnavailable as exc:
            return {"available": False, "answer": f"The assistant is unavailable right now. {exc.reason}",
                    "citations": [], "no_data": False, "checked": True}
        if out is None:
            return {"available": False, "answer": "The assistant is unavailable right now (Gemini didn't answer). Try "
                    "again in a minute.", "citations": [], "no_data": False, "checked": True}
        problem = check(out, docs)
        if problem is None:
            if out.no_data:
                return {"available": True, "answer": NO_DATA, "citations": [], "no_data": True, "checked": True}
            cites = [c for c in dict.fromkeys(out.citations) if c in labels]
            return {"available": True, "answer": out.answer.strip(), "no_data": False, "checked": True,
                    "citations": [{"id": c, "label": labels[c]} for c in cites]}
        log.info("Ask: answer rejected (%s)", problem)
        feedback = problem
    return {"available": True, "answer": "I couldn't answer that using only your stored numbers, so I won't guess. "
            "Try asking about a specific session, ball or metric.", "citations": [], "no_data": True, "checked": True}
