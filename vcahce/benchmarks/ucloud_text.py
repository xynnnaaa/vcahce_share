"""Shared UCloud prompt cleaning used by training and benchmarking."""

from __future__ import annotations

import re


CURRENT_MARKER = "[当前问题]:"
HISTORY_MARKER = "[对话历史]:"
PLACEHOLDER_RE = re.compile(
    r"\[(?:TOKEN|IP|EMAIL|PHONE|图片|文件)(?::[^\]]*)?\]",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    return " ".join(str(text or "").split())


def clean_embedding_text(text: str) -> str:
    """Remove desensitization placeholders that carry no semantic intent."""
    return normalize_text(PLACEHOLDER_RE.sub(" ", str(text or "")))


def cleaned_current_question(prompt: str) -> str:
    """Return only the cleaned current-question component."""
    text = str(prompt or "").strip()
    raw_question = text.rsplit(CURRENT_MARKER, 1)[-1]
    return clean_embedding_text(raw_question)


def has_semantic_current_question(prompt: str) -> bool:
    """Whether the current question contains text beyond placeholders."""
    return bool(cleaned_current_question(prompt))


def split_clean_prompt(prompt: str) -> tuple[str, str]:
    """Return cleaned question/history components with symmetric fallback.

    vCache uses one symmetric concatenated vector for both queries and cached
    entries.  Repeating the available component when the other is empty makes
    the fixed weighted cosine reduce exactly to the available component's
    cosine, while keeping training and benchmark representations identical.
    """
    text = str(prompt or "").strip()
    if CURRENT_MARKER not in text:
        cleaned = clean_embedding_text(text)
        return cleaned, cleaned

    prefix, raw_question = text.rsplit(CURRENT_MARKER, 1)
    raw_history = prefix.strip()
    if raw_history.startswith(HISTORY_MARKER):
        raw_history = raw_history[len(HISTORY_MARKER):].strip()

    question = clean_embedding_text(raw_question)
    history = clean_embedding_text(raw_history)
    if question and history:
        return question, history
    if question:
        return question, question
    if history:
        return history, history
    return "", ""
