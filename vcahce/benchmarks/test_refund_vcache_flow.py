"""Replay the real vCache flow for four refund-query representations."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from benchmarks.benchmark_ucloud import UCloudQDocTimedEmbeddingEngine
from vcache.config import VCacheConfig
from vcache.inference_engine.strategies.benchmark import BenchmarkInferenceEngine
from vcache.main import VCache
from vcache.vcache_core.cache.embedding_engine.strategies.bge import BGEEmbeddingEngine
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage import (
    InMemoryEmbeddingMetadataStorage,
)
from vcache.vcache_core.cache.embedding_store.vector_db import (
    HNSWLibVectorDB,
    SimilarityMetricType,
)
from vcache.vcache_core.cache.eviction_policy.strategies.mru import MRUEvictionPolicy
from vcache.vcache_core.similarity_evaluator.strategies.benchmark_comparison import (
    BenchmarkComparisonSimilarityEvaluator,
)
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel
from vcache.vcache_policy.strategies.verified import VerifiedDecisionPolicy


QUESTION_RE = re.compile(r"\[当前问题\]\s*[:：]\s*(.*)\Z", re.S)
HISTORY_RE = re.compile(r"\[对话历史\]\s*[:：]\s*(.*?)\s*\[当前问题\]", re.S)


def scalar(value):
    if pd.isna(value):
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def split_prompt(prompt: object) -> tuple[str, str]:
    text = "" if pd.isna(prompt) else str(prompt).strip()
    q_match = QUESTION_RE.search(text)
    h_match = HISTORY_RE.search(text)
    question = q_match.group(1).strip() if q_match else text
    history = h_match.group(1).strip() if h_match else ""
    return question, history


def load_rows(path: Path) -> list[dict]:
    frame = pd.read_csv(path, low_memory=False)
    missing = sorted({"prompt", "response", "ID_Set"} - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    rows = []
    for index, row in frame.iterrows():
        prompt = "" if pd.isna(row["prompt"]) else str(row["prompt"])
        question, history = split_prompt(prompt)
        rows.append(
            {
                "row_index": index,
                "pair_index": scalar(row["pair_index"]) if "pair_index" in frame.columns else index,
                "prompt": prompt,
                "question": question,
                "history": history,
                "response": "" if pd.isna(row["response"]) else str(row["response"]),
                "id_set": int(row["ID_Set"]),
            }
        )
    return rows


def find_target(rows: list[dict], pair_index, original_question: str) -> int:
    if pair_index is not None:
        matches = [i for i, row in enumerate(rows) if str(row["pair_index"]) == str(pair_index)]
    else:
        matches = [i for i, row in enumerate(rows) if row["question"].strip() == original_question.strip()]
    if not matches:
        raise ValueError("Target request was not found in --dataset")
    if len(matches) > 1:
        print(f"Warning: {len(matches)} target rows matched; using the first at stream index {matches[0]}")
    return matches[0]


def select_forced_rows(
    all_rows: list[dict], pair_indexes: list[str], target: dict
) -> list[dict]:
    """Select rows that must be replayed immediately before the target request."""
    forced = []
    for pair_index in pair_indexes:
        matches = [
            row for row in all_rows
            if str(row["pair_index"]) == str(pair_index)
            and row is not target
        ]
        if not matches:
            raise ValueError(
                f"Forced pair_index={pair_index} was not found in dataset/warm dataset"
            )
        forced.extend(matches)
    # Preserve argument order while avoiding duplicate rows.
    unique = []
    seen = set()
    for row in forced:
        key = (str(row["pair_index"]), row["prompt"], row["id_set"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def metadata_dict(metadata) -> dict | None:
    if metadata is None:
        return None
    return {
        "embedding_id": scalar(getattr(metadata, "embedding_id", None)),
        "id_set": scalar(getattr(metadata, "id_set", None)),
        "prompt": getattr(metadata, "prompt", None),
        "response": getattr(metadata, "response", None),
        "similarity_score": scalar(getattr(metadata, "similarity_score", None)),
    }


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def build_vcache(model, args) -> VCache:
    inference = BenchmarkInferenceEngine()
    embedding = UCloudQDocTimedEmbeddingEngine(
        BGEEmbeddingEngine(embedding_model=model),
        question_weight=args.question_weight,
    )
    config = VCacheConfig(
        inference_engine=inference,
        embedding_engine=embedding,
        vector_db=HNSWLibVectorDB(
            similarity_metric_type=SimilarityMetricType.COSINE,
            max_capacity=args.cache_size,
        ),
        embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
        similarity_evaluator=BenchmarkComparisonSimilarityEvaluator(),
        eviction_policy=MRUEvictionPolicy(
            max_size=args.cache_size,
            watermark=0.99,
            eviction_percentage=0.1,
        ),
    )
    return VCache(config, VerifiedDecisionPolicy(delta=args.delta))


def process_row(vcache: VCache, row: dict, prompt: str | None = None):
    vcache.vcache_config.inference_engine.set_next_response(row["response"])
    result = vcache.infer_with_cache_info(
        prompt=row["prompt"] if prompt is None else prompt,
        id_set=row["id_set"],
    )
    # Cache updates and verified labels are handled asynchronously by this policy.
    time.sleep(0.002)
    return result


def run_one(
    name: str,
    query: str,
    history: str,
    use_history: bool,
    model,
    warm_rows: list[dict],
    stream_prefix: list[dict],
    forced_rows: list[dict],
    target: dict,
    args,
) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    vcache = build_vcache(model, args)
    try:
        forced_keys = {
            (str(row["pair_index"]), row["prompt"], row["id_set"])
            for row in forced_rows
        }
        replay_rows = [
            row for row in warm_rows + stream_prefix
            if (str(row["pair_index"]), row["prompt"], row["id_set"])
            not in forced_keys
        ]
        hits = 0
        for row in tqdm(replay_rows, desc=f"Replay {name}", leave=False):
            is_hit, _, _, _ = process_row(vcache, row)
            hits += int(is_hit)

        forced_replay = []
        for row in forced_rows:
            if args.force_insert_before_target:
                embedding_id = vcache.vcache_policy.cache.add(
                    prompt=row["prompt"],
                    response=row["response"],
                    id_set=row["id_set"],
                )
                forced_replay.append(
                    {
                        "row": row,
                        "mode": "direct_cache_insert",
                        "inserted_embedding_id": scalar(embedding_id),
                        "was_cache_hit": None,
                        "response_metadata": None,
                        "nearest_neighbor_before_insertion": None,
                    }
                )
            else:
                is_hit, _, response_metadata, nn_metadata = process_row(vcache, row)
                forced_replay.append(
                    {
                        "row": row,
                        "mode": "normal_vcache_replay",
                        "inserted_embedding_id": None,
                        "was_cache_hit": bool(is_hit),
                        "response_metadata": metadata_dict(response_metadata),
                        "nearest_neighbor_before_insertion": metadata_dict(nn_metadata),
                    }
                )

        probe_prompt = (
            f"[对话历史]: {history}\n[当前问题]: {query}"
            if use_history
            else f"[当前问题]: {query}"
        )
        is_hit, response, response_metadata, nn_metadata = process_row(
            vcache, target, probe_prompt
        )
        trace = json_safe(dict(getattr(vcache.vcache_policy, "last_decision_trace", {}) or {}))
        return {
            "name": name,
            "query": query,
            "use_history": use_history,
            "history": history if use_history else "",
            "probe_prompt": probe_prompt,
            "replayed_rows": len(replay_rows) + len(forced_rows),
            "replay_cache_hits": hits,
            "forced_rows_immediately_before_target": forced_replay,
            "is_cache_hit": bool(is_hit),
            "returned_response": response,
            "response_metadata": metadata_dict(response_metadata),
            "nearest_neighbor": metadata_dict(nn_metadata),
            "correct_nearest_neighbor": bool(
                nn_metadata is not None
                and getattr(nn_metadata, "id_set", None) == target["id_set"]
            ),
            "decision_trace": trace,
        }
    finally:
        shutdown = getattr(vcache.vcache_policy, "shutdown", None)
        if callable(shutdown):
            shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True, help="Ordered test stream CSV")
    parser.add_argument("--warm-dataset", type=Path, default=None, help="Optional ordered training warm-up CSV")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--delta", type=float, default=0.03)
    parser.add_argument("--min-observations", type=int, default=3)
    parser.add_argument("--question-weight", type=float, default=0.7)
    parser.add_argument("--cache-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-pair-index", default=None)
    parser.add_argument(
        "--force-before-target-pair-index",
        action="append",
        default=[],
        help=(
            "pair_index to remove from its original stream position and replay "
            "immediately before the target; may be supplied more than once"
        ),
    )
    parser.add_argument(
        "--force-insert-before-target",
        action="store_true",
        help=(
            "Directly insert every --force-before-target-pair-index row into "
            "the cache, even if normal vCache policy would treat that row as a hit"
        ),
    )
    parser.add_argument(
        "--actual-target-only",
        action="store_true",
        help="Run one probe using the target row's original question and history",
    )
    parser.add_argument(
        "--original-query",
        default="多扣我的那88块能不能退回来\n我现在选，让我重新支付呢",
    )
    parser.add_argument("--focused-query", default="多扣我的那88块能不能退回来")
    parser.add_argument(
        "--current-history",
        default=(
            "客户: 我充值的时候选的是年付，现在看主机还是月付方式，"
            "怎么变更为年付\n多扣我了88块\n"
            "客服: 续费管理里面看看可以更改计费方式吗"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.question_weight <= 1.0:
        raise ValueError("--question-weight must be between zero and one")
    os.environ["VCACHE_MIN_OBSERVATIONS"] = str(args.min_observations)
    os.environ["VCACHE_DECISION_TRACE_TOP_K"] = "20"

    stream_rows = load_rows(args.dataset)
    warm_rows = load_rows(args.warm_dataset) if args.warm_dataset else []
    target_index = find_target(stream_rows, args.target_pair_index, args.original_query)
    target = stream_rows[target_index]
    stream_prefix = stream_rows[:target_index]
    forced_rows = select_forced_rows(
        warm_rows + stream_rows,
        args.force_before_target_pair_index,
        target,
    )

    model = EmbeddingModel(model_name=args.model, device=args.device)
    if args.actual_target_only:
        specifications = [
            ("actual_target_with_history", target["question"], True),
        ]
        experiment_history = target["history"]
    else:
        specifications = [
            ("original_without_history", args.original_query, False),
            ("focused_without_history", args.focused_query, False),
            ("original_with_history", args.original_query, True),
            ("focused_with_history", args.focused_query, True),
        ]
        experiment_history = args.current_history
    results = [
        run_one(
            name, query, experiment_history, use_history, model,
            warm_rows, stream_prefix, forced_rows, target, args,
        )
        for name, query, use_history in specifications
    ]
    output = {
        "dataset": str(args.dataset),
        "warm_dataset": str(args.warm_dataset) if args.warm_dataset else None,
        "model": args.model,
        "target_stream_index": target_index,
        "target": target,
        "forced_before_target": forced_rows,
        "force_insert_before_target": args.force_insert_before_target,
        "delta": args.delta,
        "min_observations": args.min_observations,
        "question_weight": args.question_weight,
        "independent_fresh_cache_per_experiment": True,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(json_safe(output), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved four-flow vCache comparison: {args.output}")
    for result in results:
        nn = result["nearest_neighbor"] or {}
        print(
            f"{result['name']}: hit={result['is_cache_hit']}, "
            f"correct_nn={result['correct_nearest_neighbor']}, "
            f"nn_id_set={nn.get('id_set')}, similarity={nn.get('similarity_score')}"
        )


if __name__ == "__main__":
    main()
