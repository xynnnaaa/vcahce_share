"""Compare ordinary q/history retrieval with key-information retrieval."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.benchmark_ucloud import UCloudQDocTimedEmbeddingEngine
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel


DEFAULT_KEYWORDS = "流量包,流量,轻量主机,轻量云,GB,套餐,每月,月,剩余,总量,用完,显示,控制面板"
FILLER_RE = re.compile(
    r"(?:你好|您好|请问|咨询(?:一下)?|我的|这个|那个|就是|然后|现在|"
    r"麻烦|帮我|帮忙|看一下|看下|对吧|是吧|是不是|不用管|呀|啊|呢|哦)+"
)


def normalize(model: EmbeddingModel, texts: list[str], device: str) -> np.ndarray:
    vectors = np.asarray(
        model.encode(texts, convert_to_tensor=False, device=device),
        dtype=np.float32,
    )
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def key_info(question: str, history: str, keywords: list[str]) -> str:
    text = f"{history}\n{question}".strip()
    fragments = re.split(r"[\n，。！？；、]+", text)
    kept: list[str] = []
    for fragment in fragments:
        cleaned = re.sub(r"^(?:客户|客服)\s*[:：]\s*", "", fragment).strip()
        if not cleaned:
            continue
        contains_signal = any(word.lower() in cleaned.lower() for word in keywords)
        contains_number = bool(re.search(r"\d+(?:\.\d+)?\s*(?:GB|G|MB|M|%|月|年)", cleaned, re.I))
        if contains_signal or contains_number:
            cleaned = FILLER_RE.sub(" ", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,，。？?!！")
            if cleaned and cleaned not in kept:
                kept.append(cleaned)
    return "；".join(kept) if kept else FILLER_RE.sub(" ", question).strip()


def row_payload(row: pd.Series) -> dict:
    prompt = "" if pd.isna(row["prompt"]) else str(row["prompt"])
    question, history = UCloudQDocTimedEmbeddingEngine.split_prompt(prompt)
    return {
        "pair_index": int(row["pair_index"]),
        "id_set": int(row["ID_Set"]),
        "question": question,
        "history": history,
        "response": "" if pd.isna(row["response"]) else str(row["response"]),
    }


def ranked_result(
    label: str,
    scores: np.ndarray,
    rows: list[dict],
    target_pair_index: int,
    top_k: int,
) -> dict:
    order = np.argsort(-scores)
    target_positions = np.flatnonzero(
        np.asarray([row["pair_index"] == target_pair_index for row in rows])[order]
    )
    top = []
    for rank, position in enumerate(order[:top_k], start=1):
        item = dict(rows[int(position)])
        item["rank"] = rank
        item["similarity"] = float(scores[int(position)])
        top.append(item)
    return {
        "mode": label,
        "target_pair_index": target_pair_index,
        "target_rank": int(target_positions[0] + 1) if len(target_positions) else None,
        "target_similarity": (
            float(scores[int(order[target_positions[0]])]) if len(target_positions) else None
        ),
        "top_k": top,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--query-pair-index", type=int, default=17649)
    parser.add_argument("--expected-pair-index", type=int, default=18013)
    parser.add_argument("--question-weight", type=float, default=0.7)
    parser.add_argument("--manual-query-question", default=None)
    parser.add_argument("--manual-query-history", default=None)
    parser.add_argument("--manual-expected-question", default=None)
    parser.add_argument("--manual-expected-history", default=None)
    parser.add_argument("--keywords", default=DEFAULT_KEYWORDS)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.dataset, low_memory=False)
    required = {"pair_index", "ID_Set", "prompt", "response"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    rows = [row_payload(row) for _, row in frame.iterrows()]
    matches = [row for row in rows if row["pair_index"] == args.query_pair_index]
    if not matches:
        raise ValueError(f"query pair_index={args.query_pair_index} not found")
    query = matches[0]
    # The query itself must never be returned as its own nearest neighbour.
    candidates = [
        row for row in rows if row["pair_index"] != args.query_pair_index
    ]
    keywords = [item.strip() for item in args.keywords.split(",") if item.strip()]
    for row in candidates:
        row["key_info"] = key_info(row["question"], row["history"], keywords)
    query_key_info = key_info(query["question"], query["history"], keywords)

    model = EmbeddingModel(model_name=args.model, device=args.device)
    q_vectors = normalize(
        model,
        [query["question"]] + [row["question"] for row in candidates],
        args.device,
    )
    h_vectors = normalize(
        model,
        [query["history"] or query["question"]]
        + [row["history"] or row["question"] for row in candidates],
        args.device,
    )
    key_vectors = normalize(
        model,
        [query_key_info] + [row["key_info"] for row in candidates],
        args.device,
    )
    original_scores = (
        args.question_weight * (q_vectors[1:] @ q_vectors[0])
        + (1.0 - args.question_weight) * (h_vectors[1:] @ h_vectors[0])
    )
    key_scores = key_vectors[1:] @ key_vectors[0]

    manual_result = None
    if args.manual_query_question is not None or args.manual_query_history is not None:
        manual_question = args.manual_query_question or query["question"]
        manual_history = args.manual_query_history or manual_question
        manual_q = normalize(model, [manual_question], args.device)[0]
        manual_h = normalize(model, [manual_history], args.device)[0]
        manual_scores = (
            args.question_weight * (q_vectors[1:] @ manual_q)
            + (1.0 - args.question_weight) * (h_vectors[1:] @ manual_h)
        )
        if args.manual_expected_question is not None:
            expected_positions = [
                index for index, row in enumerate(candidates)
                if row["pair_index"] == args.expected_pair_index
            ]
            if not expected_positions:
                raise ValueError(
                    f"expected pair_index={args.expected_pair_index} not found"
                )
            expected_question = args.manual_expected_question
            expected_history = args.manual_expected_history or expected_question
            expected_q = normalize(model, [expected_question], args.device)[0]
            expected_h = normalize(model, [expected_history], args.device)[0]
            expected_score = (
                args.question_weight * float(np.dot(expected_q, manual_q))
                + (1.0 - args.question_weight) * float(np.dot(expected_h, manual_h))
            )
            for position in expected_positions:
                manual_scores[position] = expected_score
        manual_result = ranked_result(
            "manual_weighted_question_history",
            manual_scores,
            candidates,
            args.expected_pair_index,
            args.top_k,
        )
        manual_result["manual_question"] = manual_question
        manual_result["manual_history"] = manual_history
        manual_result["manual_expected_question"] = args.manual_expected_question
        manual_result["manual_expected_history"] = (
            args.manual_expected_history or args.manual_expected_question
            if args.manual_expected_question is not None
            else None
        )

    output = {
        "query": query,
        "query_key_info": query_key_info,
        "keywords": keywords,
        "original": ranked_result(
            "weighted_question_history", original_scores, candidates,
            args.expected_pair_index, args.top_k,
        ),
        "key_information": ranked_result(
            "joint_extracted_key_information", key_scores, candidates,
            args.expected_pair_index, args.top_k,
        ),
        "manual": manual_result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted query: {query_key_info}")
    print(
        f"Original target rank={output['original']['target_rank']}, "
        f"similarity={output['original']['target_similarity']}"
    )
    print(
        f"Key-info target rank={output['key_information']['target_rank']}, "
        f"similarity={output['key_information']['target_similarity']}"
    )
    if manual_result is not None:
        print(
            f"Manual target rank={manual_result['target_rank']}, "
            f"similarity={manual_result['target_similarity']}"
        )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
