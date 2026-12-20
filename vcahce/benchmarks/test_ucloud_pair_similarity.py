"""Compute vCache component similarities for two UCloud CSV rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.benchmark_ucloud import UCloudQDocTimedEmbeddingEngine
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel


def normalized(model: EmbeddingModel, text: str) -> np.ndarray:
    vector = np.asarray(model.get_embedding(text), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


def find_row(frame: pd.DataFrame, pair_index: str) -> pd.Series:
    if "pair_index" not in frame.columns:
        raise ValueError("CSV has no pair_index column")
    matches = frame[frame["pair_index"].astype(str) == str(pair_index)]
    if matches.empty:
        raise ValueError(f"pair_index={pair_index} was not found")
    if len(matches) > 1:
        print(f"Warning: pair_index={pair_index} has {len(matches)} rows; using first")
    return matches.iloc[0]


def row_info(row: pd.Series) -> dict:
    prompt = "" if pd.isna(row["prompt"]) else str(row["prompt"])
    question, history = UCloudQDocTimedEmbeddingEngine.split_prompt(prompt)
    return {
        "pair_index": int(row["pair_index"]),
        "id_set": int(row["ID_Set"]),
        "question": question,
        "history": history,
        "response": "" if pd.isna(row["response"]) else str(row["response"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--left-pair-index", default="17649")
    parser.add_argument("--right-pair-index", default="18013")
    parser.add_argument("--question-weight", type=float, default=0.7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not 0.0 <= args.question_weight <= 1.0:
        raise ValueError("--question-weight must be between 0 and 1")

    frame = pd.read_csv(args.dataset, low_memory=False)
    left = row_info(find_row(frame, args.left_pair_index))
    right = row_info(find_row(frame, args.right_pair_index))
    model = EmbeddingModel(model_name=args.model, device=args.device)

    left_q = normalized(model, left["question"])
    right_q = normalized(model, right["question"])
    # Match benchmark behaviour: a first-turn row uses its question as history.
    left_h = normalized(model, left["history"] or left["question"])
    right_h = normalized(model, right["history"] or right["question"])
    question_similarity = cosine(left_q, right_q)
    history_similarity = cosine(left_h, right_h)
    weighted_similarity = (
        args.question_weight * question_similarity
        + (1.0 - args.question_weight) * history_similarity
    )

    result = {
        "formula": (
            f"{args.question_weight}*cos(question)+"
            f"{1.0 - args.question_weight}*cos(history)"
        ),
        "left": left,
        "right": right,
        "question_similarity": question_similarity,
        "history_similarity": history_similarity,
        "weighted_similarity": weighted_similarity,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
