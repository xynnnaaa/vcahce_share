"""Label 2--6 whole-prompt category keywords for single-prompt JSONL data.

The model may only return indices from each row's existing ``segments`` list.
Results are cached after every successful API call, making interrupted runs
safe to resume.  The source file is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI


CACHE_VERSION = 1
SYSTEM_PROMPT = """
你是中文客服语义缓存数据的关键词标注员。你的任务是综合完整 Prompt 中的对话历史和当前问题，从给定候选分词中选择最能代表该 Prompt 业务类别与完整核心意图的关键词。

选择规则：
1. 只能选择 candidates 中已有的索引，不得创造、改写或合并词语。
2. 选择 2 到 6 个关键词；在足以表达类别和意图时应尽量少选，不要为了接近 6 个而补充无用词。
3. 优先保留业务对象或产品、用户操作或诉求、故障现象、关键属性和限制条件。例如“云主机、退款”“域名、备案、失败”。类别词和意图词都应保留。
4. 排除虚词、代词、语气词、礼貌用语、与主题无关的和无类别区分度的词，例如“的、你、您好、怎么、一下、问题、情况”。
5. 必须结合对话历史与当前问题理解完整语义。当前问题若出现“这个、那、能否、怎么处理”等省略表达，应从历史中选出被省略的产品、对象或业务类别关键词。
6. 不要选择含义重复的候选词，除非二者组合后才能准确表达业务意图。

仅输出严格 JSON，不要输出解释、Markdown 或其他文字：{"indices":[0,2]}
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--segments-field", default="segments")
    parser.add_argument("--indices-field", default="llm_prompt_keyword_indices")
    parser.add_argument("--keywords-field", default="llm_prompt_keywords")
    parser.add_argument("--min-keywords", type=int, default=2)
    parser.add_argument("--max-keywords", type=int, default=6)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=512)
    parser.add_argument("--max-api-calls", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--error-log",
        type=Path,
        help="Failed API attempts JSONL; defaults to OUTPUT.errors.jsonl.",
    )
    parser.add_argument("--overwrite-labels", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON at line {line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}: line {line_number} must be a JSON object")
            rows.append(value)
    return rows


def normalized_segments(value: Any, row_number: int) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"row {row_number}: segments must be a list")
    segments = [str(item).strip() for item in value]
    if not segments or any(not item for item in segments):
        raise ValueError(f"row {row_number}: segments must contain non-empty strings")
    return segments


def cache_key(prompt: str, segments: list[str], model: str, minimum: int, maximum: int) -> str:
    value = {
        "version": CACHE_VERSION,
        "model": model,
        "prompt": prompt,
        "segments": segments,
        "minimum": minimum,
        "maximum": maximum,
    }
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def effective_bounds(segment_count: int, minimum: int, maximum: int) -> tuple[int, int]:
    """Keep the requested bounds, except when fewer candidates exist."""
    if segment_count < 1:
        raise ValueError("at least one segment is required")
    return min(minimum, segment_count), min(maximum, segment_count)


def parse_response(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.I | re.S)
    if fenced:
        cleaned = fenced.group(1)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("API response must be a JSON object")
    return value


def validate_indices(value: Any, segment_count: int, minimum: int, maximum: int) -> list[int]:
    if not isinstance(value, list):
        raise ValueError("response field 'indices' must be a list")
    indices = []
    seen = set()
    for raw in value:
        if isinstance(raw, bool):
            raise ValueError("boolean is not a valid index")
        index = int(raw)
        if not 0 <= index < segment_count:
            raise ValueError(f"index {index} is outside the segments list")
        if index not in seen:
            seen.add(index)
            indices.append(index)
    # With only two candidates, forcing the model to select both can turn a
    # filler token into a false keyword.  Prefer one meaningful keyword over
    # padding the label with noise.
    accepted_minimum = 1 if segment_count <= 2 else minimum
    if not accepted_minimum <= len(indices) <= maximum:
        raise ValueError(f"selected {len(indices)} keywords; expected {minimum}--{maximum}")
    return sorted(indices)


class KeywordClient:
    def __init__(self, args: argparse.Namespace) -> None:
        options: dict[str, Any] = {"timeout": args.timeout, "trust_env": False}
        if args.proxy:
            try:
                http_client = httpx.Client(proxy=args.proxy, **options)
            except TypeError:
                http_client = httpx.Client(proxies=args.proxy, **options)
        else:
            http_client = httpx.Client(**options)
        self.client = OpenAI(
            api_key=args.api_key.strip().strip('"').strip("'"),
            base_url=args.base_url.rstrip("/"),
            http_client=http_client,
            timeout=args.timeout,
            max_retries=0,
        )
        self.model = args.model
        self.max_completion_tokens = args.max_completion_tokens

    def label(self, prompt: str, segments: list[str], minimum: int, maximum: int, retries: int) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "min_keywords": minimum,
            "max_keywords": maximum,
            "candidates": [
                {"index": index, "segment": segment}
                for index, segment in enumerate(segments)
            ],
        }
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_completion_tokens=self.max_completion_tokens,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
                raw_response = response.choices[0].message.content or ""
                parsed = parse_response(raw_response)
                indices = validate_indices(parsed.get("indices"), len(segments), minimum, maximum)
                return {
                    "indices": indices,
                    "keywords": [segments[index] for index in indices],
                    "raw_response": raw_response,
                }
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"API labeling failed after {retries + 1} attempts") from last_error


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    results = {}
    if not path.exists():
        return results
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid cache JSON at line {line_number}") from exc
            if row.get("cache_key"):
                results[str(row["cache_key"])] = row
    return results


def write_output(
    rows: list[dict[str, Any]], args: argparse.Namespace,
    cache: dict[str, dict[str, Any]],
) -> int:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    unresolved = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row_number, row in enumerate(rows, 1):
            output_row = dict(row)
            existing = output_row.get(args.indices_field)
            if existing and not args.overwrite_labels:
                handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                continue
            prompt = str(row.get(args.prompt_field, "") or "").strip()
            segments = normalized_segments(row.get(args.segments_field), row_number)
            effective_minimum, effective_maximum = effective_bounds(
                len(segments), args.min_keywords, args.max_keywords
            )
            key = cache_key(
                prompt, segments, args.model, effective_minimum, effective_maximum
            )
            result = cache.get(key)
            if result:
                output_row[args.indices_field] = result["indices"]
                output_row[args.keywords_field] = result["keywords"]
            else:
                unresolved += 1
            handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    return unresolved


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("--output must differ from --input")
    if not 1 <= args.min_keywords <= args.max_keywords:
        raise ValueError("require 1 <= --min-keywords <= --max-keywords")
    if (
        args.retries < 0
        or args.max_api_calls < 0
        or args.save_every < 1
        or args.max_completion_tokens < 1
    ):
        raise ValueError("invalid retries/max-api-calls/save-every value")
    if not args.api_key.strip():
        raise ValueError("provide --api-key or set OPENAI_API_KEY")

    rows = load_jsonl(args.input)
    cache = load_cache(args.cache)
    tasks: dict[str, tuple[str, list[str]]] = {}
    kept_existing = 0
    for row_number, row in enumerate(rows, 1):
        if row.get(args.indices_field) and not args.overwrite_labels:
            kept_existing += 1
            continue
        prompt = str(row.get(args.prompt_field, "") or "").strip()
        if not prompt:
            raise ValueError(f"row {row_number}: prompt is empty")
        segments = normalized_segments(row.get(args.segments_field), row_number)
        effective_minimum, effective_maximum = effective_bounds(
            len(segments), args.min_keywords, args.max_keywords
        )
        key = cache_key(
            prompt, segments, args.model, effective_minimum, effective_maximum
        )
        if len(segments) < args.min_keywords:
            cache[key] = {
                "cache_key": key,
                "model": args.model,
                "prompt": prompt,
                "segments": segments,
                "min_keywords": effective_minimum,
                "max_keywords": effective_maximum,
                "indices": list(range(len(segments))),
                "keywords": list(segments),
                "raw_response": "LOCAL_SHORT_SAMPLE_FALLBACK",
            }
            continue
        tasks.setdefault(key, (prompt, segments))

    pending = [(key, *value) for key, value in tasks.items() if key not in cache]
    if args.max_api_calls:
        pending = pending[:args.max_api_calls]
    print(
        f"rows={len(rows)}, kept_existing={kept_existing}, unique_tasks={len(tasks)}, "
        f"cached={sum(key in cache for key in tasks)}, api_calls_this_run={len(pending)}"
    )

    client = KeywordClient(args)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    error_log = args.error_log or args.output.with_name(args.output.name + ".errors.jsonl")
    error_log.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with (
        args.cache.open("a", encoding="utf-8") as cache_handle,
        error_log.open("a", encoding="utf-8") as error_handle,
    ):
        for position, (key, prompt, segments) in enumerate(pending, 1):
            minimum, maximum = effective_bounds(
                len(segments), args.min_keywords, args.max_keywords
            )
            try:
                result = client.label(
                    prompt, segments, minimum, maximum, args.retries
                )
            except Exception as exc:
                failed += 1
                error_handle.write(json.dumps({
                    "cache_key": key,
                    "model": args.model,
                    "prompt": prompt,
                    "segments": segments,
                    "error": repr(exc),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, ensure_ascii=False) + "\n")
                error_handle.flush()
                print(
                    f"WARNING: API labeling failed at {position}/{len(pending)}; "
                    "recorded and continuing"
                )
                continue
            record = {
                "cache_key": key,
                "model": args.model,
                "prompt": prompt,
                "segments": segments,
                "min_keywords": minimum,
                "max_keywords": maximum,
                **result,
            }
            cache_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache_handle.flush()
            cache[key] = record
            if position % args.save_every == 0:
                write_output(rows, args, cache)
                print(f"saved checkpoint output after {position} API calls")
            if position % 20 == 0 or position == len(pending):
                print(f"API labeling: {position}/{len(pending)}")

    unresolved = write_output(rows, args, cache)
    print(f"output={args.output}")
    print(f"cache={args.cache}")
    print(f"error_log={error_log}")
    print(f"failed_this_run={failed}")
    print(f"unresolved_rows={unresolved}")


if __name__ == "__main__":
    main()
