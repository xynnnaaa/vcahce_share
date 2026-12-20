"""Append clean training pairs while avoiding test/example leakage.

The script extends an existing clean JSONL produced from train_apiselect.jsonl.
It samples new rows from train_apiselect.jsonl, excludes pair_index values that
already appear in the existing clean file or a test CSV, and prioritizes rows
whose ID_Set appears in the test CSV.  Negative rows are sampled directly.
Positive rows are accepted only if the API judge/cache marks them clean.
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
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI


CACHE_VERSION = 2
SYSTEM_PROMPT = """
你是中文客服语义缓存训练数据质检员。输入是一对客服 prompt，可能包含对话历史和当前问题。输入可能还包含两边的真实客服回复 response_a 和 response_b。你的任务是判断这对样本是否适合作为正样本训练：两边真实回复是否语义相同或等价、两边是否可以复用同一个客服回复，并且当前问题与对话主题是否一致。如果没有提供真实回复，就只判断两边是否应该复用同一个客服回复。只在非常确定两边客服回复相同或等价、核心业务主题相同、用户诉求一致时才保留。如果只是同一个大类但处理方式不同、上下文约束不同、资源/故障/操作对象不同、一个需要退款一个需要排障等，都不要保留。只输出严格 JSON，不要解释，不要 Markdown。格式：
{"same_response":true,"same_topic":true,"keep":true}
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input train_apiselect.jsonl")
    parser.add_argument("--existing-clean", type=Path, required=True, help="Existing clean sample JSONL")
    parser.add_argument("--test-csv", type=Path, required=True, help="Test/eval CSV whose pair_index values must be excluded")
    parser.add_argument("--source-csv", type=Path, required=True, help="Source CSV with pair_index,response,ID_Set")
    parser.add_argument("--output", type=Path, required=True, help="Output appended clean JSONL")
    parser.add_argument("--added-output", type=Path, help="Optional JSONL with only newly added rows")
    parser.add_argument("--cache", type=Path, required=True, help="Append-only API judgement cache")
    parser.add_argument("--add-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefer-test-idsets", action="store_true", default=True)
    parser.add_argument("--positive-candidate-multiplier", type=float, default=40.0)
    parser.add_argument("--max-api-calls", type=int, default=0, help="0 means no explicit limit")
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--base-url", default="https://endpoint.greatrouter.com")
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--proxy-url", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--pair-index-column", default="pair_index")
    parser.add_argument("--response-column", default="response")
    return parser.parse_args()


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(path)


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


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("cache_key")
            if key:
                cached[str(key)] = row
    return cached


def load_source(path: Path, args: argparse.Namespace) -> tuple[dict[str, str], dict[str, str]]:
    responses: dict[str, str] = {}
    idsets: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pair_index = str(row.get(args.pair_index_column, "") or "").strip()
            if not pair_index:
                continue
            responses[pair_index] = str(row.get(args.response_column, "") or "").strip()
            idsets[pair_index] = str(row.get(args.id_column, "") or "").strip()
    return responses, idsets


def load_test_ids_and_pairs(path: Path, args: argparse.Namespace) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    pairs: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            idset = str(row.get(args.id_column, "") or "").strip()
            pair_index = str(row.get(args.pair_index_column, "") or "").strip()
            if idset:
                ids.add(idset)
            if pair_index:
                pairs.add(pair_index)
    return ids, pairs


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
            "prompt_a": row.get("prompt_a"),
            "prompt_b": row.get("prompt_b"),
            "response_a": row.get("response_a", ""),
            "response_b": row.get("response_b", ""),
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
                parsed = parse_json_object(response.choices[0].message.content or "")
                same_response = bool(parsed.get("same_response"))
                same_topic = bool(parsed.get("same_topic"))
                keep = bool(parsed.get("keep")) and same_response and same_topic
                return {"same_response": same_response, "same_topic": same_topic, "keep": keep}
            except AuthenticationError as exc:
                raise PermissionError("API authentication failed; check OPENAI_API_KEY") from exc
            except (APIConnectionError, APIStatusError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
        return {
            "same_response": False,
            "same_topic": False,
            "keep": False,
            "error": f"{type(last_error).__name__}: {last_error}",
        }


def row_pair_indexes(row: dict[str, Any]) -> set[str]:
    return {
        str(row.get(f"pair_index_{side}", "") or "").strip()
        for side in ("a", "b")
        if str(row.get(f"pair_index_{side}", "") or "").strip()
    }


def attach_responses(row: dict[str, Any], responses: dict[str, str]) -> dict[str, Any]:
    enriched = dict(row)
    for side in ("a", "b"):
        pair_index = str(enriched.get(f"pair_index_{side}", "") or "").strip()
        enriched[f"response_{side}"] = responses.get(pair_index, "")
    return enriched


def main() -> None:
    args = parse_args()
    if args.add_size <= 0:
        raise ValueError("--add-size must be positive")
    if args.positive_candidate_multiplier < 1:
        raise ValueError("--positive-candidate-multiplier must be >= 1")

    existing_rows = load_jsonl(args.existing_clean)
    train_rows = load_jsonl(args.input)
    responses, _ = load_source(args.source_csv, args)
    test_ids, test_pair_indexes = load_test_ids_and_pairs(args.test_csv, args)

    used_pair_indexes = set(test_pair_indexes)
    for row in existing_rows:
        used_pair_indexes.update(row_pair_indexes(row))

    existing_positive_ratio = (
        sum(1 for row in existing_rows if int(row.get("correct", 0)) == 1)
        / max(len(existing_rows), 1)
    )
    target_pos = round(args.add_size * existing_positive_ratio)
    target_pos = max(1, min(target_pos, args.add_size - 1))
    target_neg = args.add_size - target_pos

    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    for row in train_rows:
        pair_indexes = row_pair_indexes(row)
        if not pair_indexes or pair_indexes & used_pair_indexes:
            continue
        same_test_idset = (
            str(row.get("id_a", "") or "").strip() in test_ids
            or str(row.get("id_b", "") or "").strip() in test_ids
        )
        enriched = attach_responses(row, responses)
        enriched["_same_test_idset"] = same_test_idset
        if int(row.get("correct", 0)) == 1:
            positives.append(enriched)
        else:
            negatives.append(enriched)

    rng = random.Random(args.seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    positives.sort(key=lambda row: not bool(row.get("_same_test_idset")))
    negatives.sort(key=lambda row: not bool(row.get("_same_test_idset")))

    if len(negatives) < target_neg:
        raise RuntimeError(f"Only {len(negatives)} negative candidates, target is {target_neg}")
    selected_negatives = [dict(row, **{"_same_test_idset": None}) for row in negatives[:target_neg]]
    for row in selected_negatives:
        row.pop("_same_test_idset", None)

    if not args.api_key.strip():
        raise ValueError("provide --api-key or set OPENAI_API_KEY for positive API judgement")

    cached = load_cache(args.cache)
    client = PairJudgeAPI(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        proxy_url=args.proxy_url,
        timeout=args.timeout,
    )
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    selected_positives: list[dict[str, Any]] = []
    new_api_calls = 0
    candidate_limit = min(len(positives), max(target_pos, int(target_pos * args.positive_candidate_multiplier)))
    candidates = positives[:candidate_limit]

    with args.cache.open("a", encoding="utf-8") as cache_handle:
        for row in candidates:
            key = pair_cache_key(row, args.model)
            record = cached.get(key)
            if record is None:
                if args.max_api_calls and new_api_calls >= args.max_api_calls:
                    break
                result = client.judge(row, args.retries)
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
                if new_api_calls % args.progress_every == 0:
                    print(f"API judged {new_api_calls} new positives; accepted={len(selected_positives)}/{target_pos}")
            if bool(record.get("keep")):
                keep_row = dict(row)
                keep_row.pop("_same_test_idset", None)
                keep_row["api_clean_positive"] = True
                keep_row["api_clean_judgement"] = {
                    "same_response": bool(record.get("same_response")),
                    "same_topic": bool(record.get("same_topic")),
                    "keep": bool(record.get("keep")),
                }
                selected_positives.append(keep_row)
                if len(selected_positives) >= target_pos:
                    break

    if len(selected_positives) < target_pos:
        raise RuntimeError(
            f"Only accepted {len(selected_positives)} positive pairs, target is {target_pos}. "
            "Increase --positive-candidate-multiplier or rerun without/with larger --max-api-calls."
        )

    added_rows = selected_positives[:target_pos] + selected_negatives[:target_neg]
    rng.shuffle(added_rows)
    output_rows = existing_rows + added_rows
    write_jsonl(args.output, output_rows)
    if args.added_output:
        write_jsonl(args.added_output, added_rows)

    same_test_added = sum(
        1 for row in added_rows
        if str(row.get("id_a", "") or "").strip() in test_ids
        or str(row.get("id_b", "") or "").strip() in test_ids
    )
    print(f"existing_rows={len(existing_rows)}")
    print(f"existing_positive_ratio={existing_positive_ratio:.6f}")
    print(f"test_idsets={len(test_ids)}")
    print(f"excluded_test_pair_indexes={len(test_pair_indexes)}")
    print(f"positive_candidates={len(positives)}")
    print(f"negative_candidates={len(negatives)}")
    print(f"added_rows={len(added_rows)}")
    print(f"added_positive={target_pos}")
    print(f"added_negative={target_neg}")
    print(f"added_rows_with_test_idset={same_test_added}")
    print(f"new_api_calls={new_api_calls}")
    print(f"output_rows={len(output_rows)}")
    print(f"output={args.output}")
    if args.added_output:
        print(f"added_output={args.added_output}")


if __name__ == "__main__":
    main()
