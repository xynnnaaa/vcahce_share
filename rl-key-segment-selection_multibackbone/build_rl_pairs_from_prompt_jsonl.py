"""Build fixed RL pairs and an optional dynamic-sampling catalog from prompt JSONL."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for number, row in enumerate(rows, 1):
        if not isinstance(row.get("segments"), list) or not row["segments"]:
            raise ValueError(f"{path}: row {number} has no usable segments")
        if row.get("ID_Set") is None:
            raise ValueError(f"{path}: row {number} is missing ID_Set")
    return rows


def identity(row: dict, index: int) -> str:
    return str(row.get("prompt_key") or f"row:{index}")


def pair_object(left: dict, right: dict, left_index: int, right_index: int, correct: int) -> dict:
    return {
        "segments_a": left["segments"],
        "segments_b": right["segments"],
        "correct": correct,
        "prompt_a": str(left.get("prompt", "")),
        "prompt_b": str(right.get("prompt", "")),
        "id_a": str(left["ID_Set"]),
        "id_b": str(right["ID_Set"]),
        "pair_index_a": str(left_index),
        "pair_index_b": str(right_index),
        "response_a": str(left.get("label", "")),
        "response_b": str(right.get("label", "")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pairs-output", type=Path, required=True)
    parser.add_argument("--catalog-output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_rows(args.input)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["ID_Set"])].append(index)

    rng = random.Random(args.seed)
    all_indices = list(range(len(rows)))
    pairs = []
    positive_anchors = 0
    for anchor_index, anchor in enumerate(rows):
        group = str(anchor["ID_Set"])
        positives = [index for index in groups[group] if index != anchor_index]
        if not positives:
            continue
        positive_index = positives[anchor_index % len(positives)]
        negative_candidates = [
            index for index in all_indices if str(rows[index]["ID_Set"]) != group
        ]
        negative_index = rng.choice(negative_candidates)
        pairs.append(pair_object(anchor, rows[positive_index], anchor_index, positive_index, 1))
        pairs.append(pair_object(anchor, rows[negative_index], anchor_index, negative_index, 0))
        positive_anchors += 1

    args.pairs_output.parent.mkdir(parents=True, exist_ok=True)
    with args.pairs_output.open("w", encoding="utf-8", newline="\n") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")

    if args.catalog_output:
        args.catalog_output.parent.mkdir(parents=True, exist_ok=True)
        with args.catalog_output.open("w", encoding="utf-8", newline="\n") as handle:
            for index, row in enumerate(rows):
                catalog_row = {
                    "prompt_key": identity(row, index),
                    "pair_index": str(index),
                    "id_set": str(row["ID_Set"]),
                    "prompt": str(row.get("prompt", "")),
                    "response": str(row.get("label", "")),
                    "segments": row["segments"],
                }
                handle.write(json.dumps(catalog_row, ensure_ascii=False) + "\n")

    print(
        f"input_rows={len(rows)} idsets={len(groups)} "
        f"anchors_with_positive={positive_anchors} pairs={len(pairs)}"
    )
    print(f"pairs_output={args.pairs_output}")
    if args.catalog_output:
        print(f"catalog_output={args.catalog_output}")


if __name__ == "__main__":
    main()
