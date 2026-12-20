"""Small retrieval probe for the UCloud refund cache-miss example.

This intentionally bypasses vCache's dynamic policy.  It answers one question:
does embedding only the focused refund sentence rank the expected refund sample
above the neighbours returned for the original, noisy current question?
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


CURRENT_QUESTION_RE = re.compile(r"\[\s*当前问题\s*\]\s*[:：]\s*(.*)\Z", re.S)
DIALOGUE_HISTORY_RE = re.compile(
    r"\[\s*对话历史\s*\]\s*[:：]\s*(.*?)\s*\[\s*当前问题\s*\]",
    re.S,
)


def python_scalar(value):
    """Convert NumPy/Pandas scalars into values accepted by json.dumps."""
    if pd.isna(value):
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def current_question(prompt: object) -> str:
    text = "" if pd.isna(prompt) else str(prompt).strip()
    match = CURRENT_QUESTION_RE.search(text)
    return match.group(1).strip() if match else text


def dialogue_history(prompt: object) -> str:
    text = "" if pd.isna(prompt) else str(prompt).strip()
    match = DIALOGUE_HISTORY_RE.search(text)
    return match.group(1).strip() if match else ""


@torch.inference_mode()
def encode(
    texts: list[str], tokenizer, model, device: torch.device, batch_size: int, max_length: int
) -> torch.Tensor:
    vectors: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        vectors.append(F.normalize(pooled, p=2, dim=1).cpu())
    return torch.cat(vectors, dim=0)


def rank_query(
    label: str,
    query: str,
    history: str,
    query_vector: torch.Tensor,
    history_vector: torch.Tensor,
    candidate_question_vectors: torch.Tensor,
    candidate_history_vectors: torch.Tensor,
    question_weight: float,
    rows: list[dict],
    target_substring: str,
    top_k: int,
) -> dict:
    question_similarities = candidate_question_vectors @ query_vector
    history_similarities = candidate_history_vectors @ history_vector
    similarities = (
        question_weight * question_similarities
        + (1.0 - question_weight) * history_similarities
    )
    order = torch.argsort(similarities, descending=True)
    target_positions = [
        rank
        for rank, row_index in enumerate(order.tolist(), start=1)
        if target_substring in rows[row_index]["question"]
    ]
    top = []
    for rank, row_index in enumerate(order[:top_k].tolist(), start=1):
        row = rows[row_index]
        top.append(
            {
                "rank": rank,
                "weighted_similarity": float(similarities[row_index]),
                "question_similarity": float(question_similarities[row_index]),
                "history_similarity": float(history_similarities[row_index]),
                "pair_index": python_scalar(row["pair_index"]),
                "ID_Set": python_scalar(row["ID_Set"]),
                "prompt": row["prompt"],
                "dialogue_history": row["dialogue_history"],
                "question": row["question"],
                "response": row["response"],
            }
        )
    return {
        "query_name": label,
        "query": query,
        "current_dialogue_history": history,
        "formula": (
            f"{question_weight}*cos(question)+"
            f"{1.0 - question_weight}*cos(history)"
        ),
        "target_substring": target_substring,
        "target_best_rank": min(target_positions) if target_positions else None,
        "target_best_similarity": (
            float(similarities[order[min(target_positions) - 1]])
            if target_positions
            else None
        ),
        "top_k": top,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--question-weight", type=float, default=0.7)
    parser.add_argument(
        "--original-query",
        default="多扣我的那88块能不能退回来\n我现在选，让我重新支付呢",
    )
    parser.add_argument(
        "--focused-query", default="多扣我的那88块能不能退回来"
    )
    parser.add_argument(
        "--current-history",
        default=(
            "客户: 我充值的时候选的是年付，现在看主机还是月付方式，"
            "怎么变更为年付\n多扣我了88块\n"
            "客服: 续费管理里面看看可以更改计费方式吗"
        ),
    )
    parser.add_argument("--target-substring", default="我要申请退款")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not 0.0 <= args.question_weight <= 1.0:
        raise ValueError("--question-weight must be between zero and one")

    frame = pd.read_csv(args.dataset, low_memory=False)
    required = {"prompt", "response", "ID_Set"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    prompts = ["" if pd.isna(value) else str(value) for value in frame["prompt"]]
    questions = [current_question(value) for value in prompts]
    histories = [dialogue_history(value) for value in prompts]
    keep_indices = [
        index
        for index, question in enumerate(questions)
        if question.strip() != args.original_query.strip()
    ]
    excluded_current_rows = len(frame) - len(keep_indices)
    rows = [
        {
            "pair_index": python_scalar(
                frame.iloc[index]["pair_index"]
                if "pair_index" in frame.columns
                else index
            ),
            "ID_Set": python_scalar(frame.iloc[index]["ID_Set"]),
            "prompt": prompts[index],
            "dialogue_history": histories[index],
            "question": questions[index],
            "response": str(frame.iloc[index]["response"]),
        }
        for index in keep_indices
    ]
    questions = [questions[index] for index in keep_indices]

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True).to(device).eval()
    candidate_question_vectors = encode(
        questions, tokenizer, model, device, args.batch_size, args.max_length
    )
    candidate_history_texts = [
        history if history.strip() else question
        for history, question in zip(
            [row["dialogue_history"] for row in rows], questions
        )
    ]
    candidate_history_vectors = encode(
        candidate_history_texts,
        tokenizer,
        model,
        device,
        args.batch_size,
        args.max_length,
    )
    query_vectors = encode(
        [args.original_query, args.focused_query, args.current_history],
        tokenizer,
        model,
        device,
        3,
        args.max_length,
    )

    results = {
        "dataset": str(args.dataset),
        "model": args.model,
        "candidate_count": len(rows),
        "excluded_exact_current_query_rows": excluded_current_rows,
        "representation": "separate_question_and_history_weighted_cosine",
        "question_weight": args.question_weight,
        "pooling": "masked_mean",
        "results": [
            rank_query(
                "original_query",
                args.original_query,
                args.current_history,
                query_vectors[0],
                query_vectors[2],
                candidate_question_vectors,
                candidate_history_vectors,
                args.question_weight,
                rows,
                args.target_substring,
                args.top_k,
            ),
            rank_query(
                "focused_refund_sentence",
                args.focused_query,
                args.current_history,
                query_vectors[1],
                query_vectors[2],
                candidate_question_vectors,
                candidate_history_vectors,
                args.question_weight,
                rows,
                args.target_substring,
                args.top_k,
            ),
        ],
    }
    rendered = json.dumps(results, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
