"""LLM answer generation for SolarCare AI.

Answers are generated only from retrieved evidence. Every answer carries the
sources that support it, and citations are validated against the evidence blocks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .config import AppConfig
from .retrieval import RetrievedChunk, format_context

_CITATION_RE = re.compile(r"\[S(\d+)\]")


@dataclass
class AnswerResult:
    question: str
    text: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    included: list[RetrievedChunk] = field(default_factory=list)
    model: str = ""
    error: str | None = None
    sufficient: bool = False
    reason: str = ""


def _history_block(history: list[dict[str, Any]] | None, max_turns: int) -> str:
    if not history:
        return ""
    lines: list[str] = []
    for turn in history[-max(0, max_turns):]:
        q = str(turn.get("question", "")).strip()
        a = str(turn.get("answer", "")).strip()
        if q:
            lines.append(f"User: {q}")
        if a:
            lines.append(f"Assistant: {a}")
    return "\n".join(lines)


def answer_from_chunks(
    config: AppConfig,
    question: str,
    chunks: list[RetrievedChunk],
    *,
    history: list[dict[str, Any]] | None = None,
    instruction: str | None = None,
    sufficient: bool = True,
    reason: str = "",
) -> AnswerResult:
    """Generate one answer from a list of retrieved chunks.

    If the API key is missing or the call fails, the returned ``error`` field
    explains the problem and no answer text is invented.
    """
    result = AnswerResult(question=question, model=config.gemini_model, sufficient=sufficient, reason=reason)
    if not chunks:
        result.error = "No evidence was available for this question."
        return result
    if not sufficient:
        result.error = f"Not enough evidence: {reason or 'weak evidence'}."
        return result
    if not config.has_api_key:
        result.error = "GEMINI_API_KEY is not configured."
        return result

    context, included = format_context(chunks, max_chars=config.max_context_chars)
    result.included = included
    if not context.strip():
        result.error = "The retrieved evidence was empty after formatting."
        return result

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:  # pragma: no cover - import failure
        result.error = f"Google GenAI client could not be imported: {exc}"
        return result

    system_instruction = (
        "You are SolarCare AI, a careful technical assistant for solar inverter "
        "manuals. Answer only from the numbered evidence passages [S1], [S2], ... "
        "provided in the user message. Do not use outside knowledge. If the evidence "
        "does not answer the question, say that clearly and do not guess. "
        "Cite every factual statement with the passage number, for example [S1]. "
        "Keep the answer concise, practical and well structured."
    )
    if instruction:
        system_instruction += "\n" + instruction

    history_text = _history_block(history, config.max_history_turns)
    user_message = (
        f"Question: {question}\n\n"
        f"Conversation history:\n{history_text}\n\n" if history_text else f"Question: {question}\n\n"
    )
    user_message += "Evidence passages:\n" + context + "\n\n"
    user_message += "Answer with citations in the form [S1], [S2], etc."

    try:
        client = genai.Client(api_key=config.gemini_api_key)
        response = client.models.generate_content(
            model=config.gemini_model,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=config.llm_temperature,
                max_output_tokens=config.llm_max_output_tokens,
            ),
        )
        text = getattr(response, "text", None)
        result.text = (text or "").strip()
    except Exception as exc:  # noqa: BLE001 - API/network errors vary
        result.error = f"Gemini request failed: {exc}"
        return result

    if not result.text:
        result.error = "Gemini returned an empty response."
        return result

    refs = []
    for match in _CITATION_RE.findall(result.text):
        number = int(match)
        if 1 <= number <= len(included) and number not in refs:
            refs.append(number)
    result.citations = [included[number - 1].citation() for number in refs]
    return result
