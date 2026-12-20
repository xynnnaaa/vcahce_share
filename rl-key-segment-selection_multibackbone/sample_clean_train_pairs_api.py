"""Sample a cleaner training JSONL from selector pairs with API validation.

The script keeps the original positive/negative ratio in the sampled output.
Negative pairs (``correct == 0``) are sampled directly.  Positive pairs
(``correct == 1``) are accepted only when an API judge says the two prompts can
reuse the same customer-service answer and are about the same topic.  If
``--source-csv`` is provided, the true responses are joined back by
``pair_index_a``/``pair_index_b`` and the judge also checks whether those
responses are semantically equivalent.

Results are cached by pair content, so interrupted runs can be resumed safely.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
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


CACHE_VERSION = 2
SYSTEM_PROMPT = """
你是中文客服语义缓存训练数据质检员。输入是一对客服 prompt，可能包含对话历史和当前问题。
输入可能还包含两边的真实客服回复 response_a 和 response_b。
你的任务是判断这对样本是否适合作为正样本训练：两边真实回复是否语义相同或等价、两边是否可以复用同一个客服回复，并且当前问题与对话主题是否一致。
如果没有提供真实回复，就只判断两边是否应该复用同一个客服回复。
只在非常确定两边客服回复相同或等价、核心业务主题相同、用户诉求一致时才保留。
如果只是同一个大类但处理方式不同、上下文约束不同、资源/故障/操作对象不同、一个需要退款一个需要排障等，都不要保留。
只输出严格 JSON，不要解释，不要 Markdown。格式：
{"same_response":true,"same_topic":true,"keep":true}
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input train_apiselect.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Clean sampled JSONL output")
    parser.add_argument("--cache", type=Path, required=True, help="Append-only API judgement cache")
    parser.add_argument(
        "--source-csv",
        type=Path,
        help=(
            "Optional original/segmented CSV with pair_index and response columns. "
            "When provided, true responses are included in the API judgement."
        ),
    )
    parser.add_argument("--pair-index-column", default="pair_index")
    parser.add_argument("--response-column", default="response")
    parser.add_argument("--sample-size", type=int, default=500, help="Target output rows (default: 500)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-url", default="https://endpoint.greatrouter.com")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--proxy-url", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=0,
        help="Maximum new API calls in this run; 0 means no explicit limit.",
    )
    parser.add_argument(
        "--positive-candidate-multiplier",
        type=float,
        default=4.0,
        help="How many positive candidates to try relative to target positives (default: 4.0).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=20,
        help="Print progress after this many new API calls (default: 20).",
    )
    parser.add_argument(
        "--stop-on-api-error",
        action="store_true",
        help="Abort on one malformed/failed API judgement instead of skipping it.",
    )
    return parser.parse_args()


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


def pair_cache_key(row: dict[str, Any], model: str) -> str:
    payload = {
        "version": CACHE_VERSION,
        "model": model,
        "prompt_a": row.get("prompt_a", ""),
        "prompt_b": row.get("prompt_b", ""),
        "id_a": row.get("id_a", ""),
        "id_b": row.get("id_b", ""),
        "pair_index_a": row.get("pair_index_a", ""),
        "pair_index_b": row.get("pair_index_b", ""),
        "response_a": row.get("response_a", ""),
        "response_b": row.get("response_b", ""),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid cache JSON at line {line_number}") from exc
            key = row.get("cache_key")
            if key:
                cached[str(key)] = row
    return cached


def load_response_lookup(
    path: Path, *, pair_index_column: str, response_column: str,
) -> dict[str, str]:
    lookup: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = {
            column
            for column in (pair_index_column, response_column)
            if column not in columns
        }
        if missing:
            raise ValueError(
                f"source CSV missing columns {sorted(missing)}; "
                f"available columns: {sorted(columns)}"
            )
        for row_number, row in enumerate(reader):
            pair_index = str(row.get(pair_index_column, row_number) or "").strip()
            response = str(row.get(response_column, "") or "").strip()
            if pair_index:
                lookup[pair_index] = response
    return lookup


def attach_responses(
    rows: list[dict[str, Any]], response_lookup: dict[str, str],
) -> tuple[int, int]:
    attached = 0
    missing = 0
    for row in rows:
        for side in ("a", "b"):
            pair_index = str(row.get(f"pair_index_{side}", "") or "").strip()
            response = response_lookup.get(pair_index)
            if response is None:
                missing += 1
                continue
            row[f"response_{side}"] = response
            attached += 1
    return attached, missing


class PairJudgeAPI:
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

    def judge(self, row: dict[str, Any], retries: int) -> dict[str, Any]:
        payload = {
            "id_a": row.get("id_a"),
            "id_b": row.get("id_b"),
            "prompt_a": row.get("prompt_a", ""),
            "prompt_b": row.get("prompt_b", ""),
            "response_a": row.get("response_a", ""),
            "response_b": row.get("response_b", ""),
            "segments_a": row.get("segments_a", []),
            "segments_b": row.get("segments_b", []),
            "expected_label": row.get("correct"),
        }
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_completion_tokens=128,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
                raw_text = response.choices[0].message.content or ""
                parsed = parse_json_object(raw_text)
                same_response = bool(parsed.get("same_response"))
                same_topic = bool(parsed.get("same_topic"))
                keep = bool(parsed.get("keep")) and same_response and same_topic
                return {
                    "same_response": same_response,
                    "same_topic": same_topic,
                    "keep": keep,
                    "raw_response": raw_text,
                }
            except AuthenticationError as exc:
                raise PermissionError("API authentication failed; check OPENAI_API_KEY") from exc
            except (APIConnectionError, APIStatusError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"API judgement failed after {retries + 1} attempts") from last_error


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def main() -> None:
    args = parse_args()
    if args.sample_size <= 0:
        raise ValueError("--sample-size must be positive")
    if args.positive_candidate_multiplier < 1.0:
        raise ValueError("--positive-candidate-multiplier must be >= 1")
    if args.max_api_calls < 0:
        raise ValueError("--max-api-calls must be non-negative")
    if not args.api_key.strip():
        raise ValueError("provide --api-key or set OPENAI_API_KEY")

    rows = load_jsonl(args.input)
    response_pairs_attached = 0
    response_pairs_missing = 0
    if args.source_csv is not None:
        response_lookup = load_response_lookup(
            args.source_csv,
            pair_index_column=args.pair_index_column,
            response_column=args.response_column,
        )
        response_pairs_attached, response_pairs_missing = attach_responses(
            rows, response_lookup
        )
    positives = [row for row in rows if int(row.get("correct", 0)) == 1]
    negatives = [row for row in rows if int(row.get("correct", 0)) == 0]
    if not positives or not negatives:
        raise ValueError("input must contain both positive and negative pairs")

    rng = random.Random(args.seed)
    original_positive_ratio = len(positives) / len(rows)
    target_pos = round(args.sample_size * original_positive_ratio)
    target_pos = max(1, min(target_pos, len(positives), args.sample_size - 1))
    target_neg = args.sample_size - target_pos
    if target_neg > len(negatives):
        target_neg = len(negatives)
        target_pos = min(target_pos, args.sample_size - target_neg)

    rng.shuffle(positives)
    rng.shuffle(negatives)
    selected_negatives = negatives[:target_neg]

    cached = load_cache(args.cache)
    client = PairJudgeAPI(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        proxy_url=args.proxy_url,
        timeout=args.timeout,
    )
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    selected_positives = []
    new_api_calls = 0
    candidate_limit = min(
        len(positives),
        max(target_pos, int(target_pos * args.positive_candidate_multiplier)),
    )
    candidates = positives[:candidate_limit]

    with args.cache.open("a", encoding="utf-8") as cache_handle:
        for row in candidates:
            key = pair_cache_key(row, args.model)
            record = cached.get(key)
            if record is None:
                if args.max_api_calls and new_api_calls >= args.max_api_calls:
                    break
                try:
                    result = client.judge(row, args.retries)
                except Exception as exc:
                    if args.stop_on_api_error:
                        raise
                    result = {
                        "same_response": False,
                        "same_topic": False,
                        "keep": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                record = {
                    "cache_key": key,
                    "model": args.model,
                    "id_a": row.get("id_a"),
                    "id_b": row.get("id_b"),
                    "pair_index_a": row.get("pair_index_a"),
                    "pair_index_b": row.get("pair_index_b"),
                    **result,
                }
                cache_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                cache_handle.flush()
                cached[key] = record
                new_api_calls += 1
                if (
                    new_api_calls % args.progress_every == 0
                    or new_api_calls == args.max_api_calls
                ):
                    print(
                        f"API judged {new_api_calls} new positives; "
                        f"accepted={len(selected_positives)}/{target_pos}"
                    )
            if bool(record.get("keep")):
                enriched = dict(row)
                enriched["api_clean_positive"] = True
                enriched["api_clean_judgement"] = {
                    "same_response": bool(record.get("same_response")),
                    "same_topic": bool(record.get("same_topic")),
                    "keep": bool(record.get("keep")),
                }
                selected_positives.append(enriched)
                if len(selected_positives) >= target_pos:
                    break

    if len(selected_positives) < target_pos:
        raise RuntimeError(
            f"Only accepted {len(selected_positives)} positive pairs, target is {target_pos}. "
            "Increase --positive-candidate-multiplier or rerun without/with larger --max-api-calls."
        )

    output_rows = selected_positives[:target_pos] + selected_negatives
    rng.shuffle(output_rows)
    write_jsonl(args.output, output_rows)

    print(f"input_rows={len(rows)}")
    print(f"input_positive={len(positives)}")
    print(f"input_negative={len(negatives)}")
    if args.source_csv is not None:
        print(f"source_csv={args.source_csv}")
        print(f"response_sides_attached={response_pairs_attached}")
        print(f"response_sides_missing={response_pairs_missing}")
    print(f"original_positive_ratio={original_positive_ratio:.6f}")
    print(f"output_rows={len(output_rows)}")
    print(f"output_positive={target_pos}")
    print(f"output_negative={len(selected_negatives)}")
    print(f"new_api_calls={new_api_calls}")
    print(f"cache={args.cache}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
