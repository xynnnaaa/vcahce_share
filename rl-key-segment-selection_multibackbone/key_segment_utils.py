from __future__ import annotations

import random
import re

import numpy as np
import torch

from data import SegmentPair
from chinese_stopwords import KEY_SEGMENT_STOPWORDS
from english_stopwords import ENGLISH_KEY_SEGMENT_STOPWORDS


CURRENT_QUESTION_RE = re.compile(r"\[当前问题\]\s*[:：]\s*", re.IGNORECASE)


ALL_KEY_SEGMENT_STOPWORDS = KEY_SEGMENT_STOPWORDS | ENGLISH_KEY_SEGMENT_STOPWORDS


GENERIC_WORDS = ALL_KEY_SEGMENT_STOPWORDS | {
    "的",
    "地",
    "得",
    "了",
    "吗",
    "呢",
    "啊",
    "呀",
    "哦",
    "嗯",
    "哈",
    "您",
    "你好",
    "您好",
    "谢谢",
    "辛苦",
    "麻烦",
    "稍等",
    "请问",
    "可以",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_segment(text: str) -> str:
    text = str(text).strip()
    while text.startswith("[") and "]:" in text[:24]:
        text = text.split("]:", 1)[1].strip()
    return text


def question_segment_flags(segments: list[str], prompt: str) -> list[bool]:
    """Mark candidates whose lexical text occurs in the current-question part.

    The segmented JSONL already contains de-duplicated candidates but retains
    the original prompt in metadata.  A candidate appearing in both history
    and question is considered a question candidate, which is exactly what the
    hard selection constraint needs.
    """
    text = str(prompt or "")
    matches = list(CURRENT_QUESTION_RE.finditer(text))
    question = text[matches[-1].end():] if matches else text
    question_folded = question.casefold()
    return [
        bool(str(segment).strip())
        and str(segment).strip().casefold() in question_folded
        for segment in segments
    ]


def api_question_keyword_indices(
    row: SegmentPair, side: str, segments: list[str]
) -> list[int]:
    """Resolve API labels against the current (possibly cleaned) segments."""
    metadata = row.metadata or {}
    keyword_fields = metadata.get("llm_question_keywords", {})
    keywords = keyword_fields.get(side, []) if isinstance(keyword_fields, dict) else []
    if isinstance(keywords, list) and keywords:
        wanted = {clean_segment(value) for value in keywords if clean_segment(value)}
        return [index for index, value in enumerate(segments) if value in wanted]
    index_fields = metadata.get("llm_question_keyword_indices", {})
    raw = index_fields.get(side, []) if isinstance(index_fields, dict) else []
    result = []
    if isinstance(raw, list):
        for value in raw:
            try:
                index = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(segments):
                result.append(index)
    return sorted(set(result))


def clean_rows(
    rows: list[SegmentPair], *, remove_stopwords: bool = False
) -> list[SegmentPair]:
    cleaned: list[SegmentPair] = []
    for row in rows:
        segments_a = [clean_segment(x) for x in row.segments_a]
        segments_b = [clean_segment(x) for x in row.segments_b]
        segments_a = [x for x in segments_a if x]
        segments_b = [x for x in segments_b if x]
        if remove_stopwords:
            stopwords = {word.casefold() for word in ALL_KEY_SEGMENT_STOPWORDS}
            segments_a = [x for x in segments_a if x.casefold() not in stopwords]
            segments_b = [x for x in segments_b if x.casefold() not in stopwords]
        if not segments_a or not segments_b:
            continue
        cleaned.append(SegmentPair(segments_a, segments_b, row.correct, row.metadata))
    if not cleaned:
        raise ValueError("No usable rows after cleaning segments")
    return cleaned
