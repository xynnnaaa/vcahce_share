"""Extract current-question keyword segments from pair JSONL with an API.

Only prompts containing a dialogue-history section are sent to the model.  The
model must select indices from the existing segmented candidates, so it cannot
invent new keywords.  Results are cached per unique prompt/segment sequence and
the input records are copied to a new JSONL with question keyword fields added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
)


HISTORY_MARKER = "[对话历史]:"
QUESTION_MARKER = "[当前问题]:"
CACHE_VERSION = 5
SYSTEM_PROMPT = """
你是中文客服问题的关键词标注员。输入只包含当前问题和已有的候选分词列表。
你要选择能表达“当前问题”核心意图的候选词。
优先选择产品、资源、操作、故障现象、限制条件和对象；排除无语义词。
只能选择 candidates 中的索引。输入会给出 min_keywords 和 max_keywords，选择数量必须在这个闭区间内。请选择其中最能表达核心意图的词，不要为了达到上限而选无关词。
仅输出严格 JSON，格式为 {"indices":[0,2]}，不要输出理由、解释或 Markdown。
""".strip()


def current_question(prompt: str) -> str:
    text = str(prompt or "").strip()
    if QUESTION_MARKER in text:
        return text.rsplit(QUESTION_MARKER, 1)[-1].strip()
    return text


def has_dialogue_history(prompt: str) -> bool:
    return HISTORY_MARKER in str(prompt or "")


def cache_key(prompt: str, segments: list[str], model: str) -> str:
    payload = {
        "version": CACHE_VERSION,
        "model": model,
        "prompt": prompt,
        "segments": segments,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_json_object(text: str) -> dict[str, Any]:
    text = str(text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.I | re.S)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("API response must be a JSON object")
    return value


def question_candidate_indices(prompt: str, segments: list[str]) -> list[int]:
    """Return original segment indices whose text occurs in the question."""
    question = current_question(prompt).casefold()
    result = []
    seen_segments = set()
    for index, segment in enumerate(segments):
        normalized = str(segment).strip().casefold()
        if not normalized or normalized not in question or normalized in seen_segments:
            continue
        seen_segments.add(normalized)
        result.append(index)
    return result


def keyword_limit(candidate_count: int) -> int:
    """30% ceiling rounded down, but allow the required minimum of one."""
    if candidate_count <= 0:
        return 0
    return max(1, math.floor(candidate_count * 0.30))


def validate_indices(
    value: Any, allowed_indices: set[int], max_keywords: int,
) -> list[int]:
    if not isinstance(value, list):
        raise ValueError("response field 'indices' must be a list")
    result = []
    seen = set()
    for raw in value:
        if isinstance(raw, bool):
            raise ValueError("boolean is not a valid segment index")
        try:
            index = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid segment index: {raw!r}") from exc
        if index not in allowed_indices:
            raise ValueError(f"segment index {index} was not offered to the API")
        if index not in seen:
            seen.add(index)
            result.append(index)
    if not 1 <= len(result) <= max_keywords:
        raise ValueError(
            f"API selected {len(result)} segments; expected between 1 and {max_keywords}"
        )
    return result


class KeywordAPI:
    def __init__(
        self, *, api_key: str, base_url: str, model: str,
        proxy_url: str | None, timeout: float,
    ) -> None:
        http_kwargs: dict[str, Any] = {"timeout": timeout, "trust_env": False}
        if proxy_url:
            try:
                http_client = httpx.Client(proxy=proxy_url, **http_kwargs)
            except TypeError:
                http_client = httpx.Client(proxies=proxy_url, **http_kwargs)
        else:
            http_client = httpx.Client(**http_kwargs)
        self.model = model
        self.client = OpenAI(
            api_key=api_key.strip().strip('"').strip("'").strip(),
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )

    def extract(self, prompt: str, segments: list[str], retries: int) -> dict[str, Any]:
        candidate_indices = question_candidate_indices(prompt, segments)
        max_keywords = keyword_limit(len(candidate_indices))
        payload = {
            "current_question": current_question(prompt),
            "candidate_count": len(candidate_indices),
            "selection_ratio": 0.30,
            "rounding": "floor",
            "min_keywords": 1,
            "max_keywords": max_keywords,
            "candidates": [
                {"index": index, "segment": segments[index]}
                for index in candidate_indices
            ],
        }
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_completion_tokens=128,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False),
                        },
                    ],
                )
                raw_text = response.choices[0].message.content or ""
                parsed = parse_json_object(raw_text)
                indices = validate_indices(
                    parsed.get("indices"), set(candidate_indices), max_keywords
                )
                return {
                    "indices": indices,
                    "keywords": [segments[index] for index in indices],
                    "raw_response": raw_text,
                }
            except AuthenticationError as exc:
                raise PermissionError("API authentication failed; check OPENAI_API_KEY") from exc
            except (APIConnectionError, APIStatusError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"API extraction failed after {retries + 1} attempts") from last_error


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid cache JSON at line {line_number}") from exc
            if item.get("cache_key"):
                cached[str(item["cache_key"])] = item
    return cached


def write_enriched_output(
    rows: list[dict[str, Any]],
    cached: dict[str, dict[str, Any]],
    output_path: Path,
    model: str,
) -> None:
    """Atomically refresh output from all results currently in the cache."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.with_name(output_path.name + ".tmp")
    with temp_output.open("w", encoding="utf-8") as handle:
        for row in rows:
            enriched = dict(row)
            llm_indices: dict[str, list[int]] = {"a": [], "b": []}
            llm_keywords: dict[str, list[str]] = {"a": [], "b": []}
            for suffix in ("a", "b"):
                prompt = str(row.get(f"prompt_{suffix}", "") or "")
                segments = [str(value) for value in row.get(f"segments_{suffix}", [])]
                key = cache_key(prompt, segments, model)
                result = cached.get(key) if has_dialogue_history(prompt) else None
                llm_indices[suffix] = result.get("indices", []) if result else []
                llm_keywords[suffix] = result.get("keywords", []) if result else []
            enriched["llm_question_keyword_indices"] = llm_indices
            enriched["llm_question_keywords"] = llm_keywords
            handle.write(json.dumps(enriched, ensure_ascii=False) + "\n")
    temp_output.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input train.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Enriched output JSONL")
    parser.add_argument("--cache", type=Path, required=True, help="Append-only API result cache")
    parser.add_argument("--base-url", default="https://endpoint.greatrouter.com")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--proxy-url", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--max-api-calls", type=int, default=0,
        help="Maximum new API calls in this run; 0 means all uncached prompts.",
    )
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument(
        "--save-every", type=int, default=100,
        help=(
            "Atomically refresh the enriched output after every N new API calls "
            "(default: 100). The API cache itself is flushed after every call."
        ),
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("--output must differ from --input")
    if (
        args.retries < 0
        or args.max_api_calls < 0
        or args.progress_every < 1
        or args.save_every < 1
    ):
        parser.error(
            "retries/max-api-calls must be non-negative; "
            "progress-every/save-every must be positive"
        )
    if not args.api_key.strip():
        parser.error("provide --api-key or set OPENAI_API_KEY")

    rows: list[dict[str, Any]] = []
    tasks: dict[str, tuple[str, list[str]]] = {}
    with args.input.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid input JSON at line {line_number}") from exc
            rows.append(row)
            for suffix in ("a", "b"):
                prompt = str(row.get(f"prompt_{suffix}", "") or "")
                raw_segments = row.get(f"segments_{suffix}", [])
                segments = [str(value) for value in raw_segments]
                if (
                    has_dialogue_history(prompt)
                    and segments
                    and keyword_limit(len(question_candidate_indices(prompt, segments))) > 0
                ):
                    key = cache_key(prompt, segments, args.model)
                    tasks.setdefault(key, (prompt, segments))

    cached = load_cache(args.cache)
    pending = [(key, *task) for key, task in tasks.items() if key not in cached]
    if args.max_api_calls > 0:
        pending = pending[:args.max_api_calls]
    print(
        f"rows={len(rows)}, unique_history_prompts={len(tasks)}, "
        f"cached={sum(key in cached for key in tasks)}, api_calls_this_run={len(pending)}"
    )

    client = KeywordAPI(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        proxy_url=args.proxy_url,
        timeout=args.timeout,
    )
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    with args.cache.open("a", encoding="utf-8") as cache_handle:
        for position, (key, prompt, segments) in enumerate(pending, 1):
            result = client.extract(prompt, segments, args.retries)
            record = {
                "cache_key": key,
                "model": args.model,
                "prompt": prompt,
                "current_question": current_question(prompt),
                "segments": segments,
                "question_candidate_count": len(
                    question_candidate_indices(prompt, segments)
                ),
                "min_keywords": 1,
                "max_keywords": keyword_limit(
                    len(question_candidate_indices(prompt, segments))
                ),
                **result,
            }
            cache_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_handle.flush()
            cached[key] = record
            if position % args.save_every == 0:
                write_enriched_output(rows, cached, args.output, args.model)
                print(f"checkpoint output saved after {position} new API calls")
            if position % args.progress_every == 0 or position == len(pending):
                print(f"API extraction: {position}/{len(pending)}")

    unresolved = set(tasks) - set(cached)
    if unresolved:
        print(
            f"Stopped after --max-api-calls; {len(unresolved)} unique prompts remain. "
            "Run the same command again to continue."
        )

    # Always refresh once at normal completion, including cache-only reruns.
    write_enriched_output(rows, cached, args.output, args.model)
    print(f"output={args.output}")
    print(f"cache={args.cache}")
    print(f"unresolved_unique_prompts={len(unresolved)}")


if __name__ == "__main__":
    main()
