"""Append random train_apiselect pairs without API judgement.

Rows are sampled from train_apiselect.jsonl while excluding pair_index values
that already appear in the existing clean file or a test CSV.  The sampler keeps
the existing clean file's positive/negative ratio and prioritizes pairs whose
ID_Set appears in the test CSV.  This is meant for manual review afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input train_apiselect.jsonl")
    parser.add_argument("--existing-clean", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--added-output", type=Path, help="Optional JSONL containing only newly added rows")
    parser.add_argument("--add-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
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


def row_pair_indexes(row: dict[str, Any]) -> set[str]:
    return {
        str(row.get(f"pair_index_{side}", "") or "").strip()
        for side in ("a", "b")
        if str(row.get(f"pair_index_{side}", "") or "").strip()
    }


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


def load_responses(path: Path, args: argparse.Namespace) -> dict[str, str]:
    responses: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pair_index = str(row.get(args.pair_index_column, "") or "").strip()
            if pair_index:
                responses[pair_index] = str(row.get(args.response_column, "") or "").strip()
    return responses


def attach_responses(row: dict[str, Any], responses: dict[str, str]) -> dict[str, Any]:
    out = dict(row)
    for side in ("a", "b"):
        pair_index = str(out.get(f"pair_index_{side}", "") or "").strip()
        out[f"response_{side}"] = responses.get(pair_index, "")
    return out


def main() -> None:
    args = parse_args()
    if args.add_size <= 0:
        raise ValueError("--add-size must be positive")

    existing_rows = load_jsonl(args.existing_clean)
    train_rows = load_jsonl(args.input)
    test_ids, test_pair_indexes = load_test_ids_and_pairs(args.test_csv, args)
    responses = load_responses(args.source_csv, args)

    used_pair_indexes = set(test_pair_indexes)
    for row in existing_rows:
        used_pair_indexes.update(row_pair_indexes(row))

    positive_ratio = (
        sum(1 for row in existing_rows if int(row.get("correct", 0)) == 1)
        / max(len(existing_rows), 1)
    )
    target_pos = round(args.add_size * positive_ratio)
    target_pos = max(1, min(target_pos, args.add_size - 1))
    target_neg = args.add_size - target_pos

    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    for row in train_rows:
        pair_indexes = row_pair_indexes(row)
        if not pair_indexes or pair_indexes & used_pair_indexes:
            continue
        enriched = attach_responses(row, responses)
        same_test_idset = (
            str(row.get("id_a", "") or "").strip() in test_ids
            or str(row.get("id_b", "") or "").strip() in test_ids
        )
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

    if len(positives) < target_pos:
        raise RuntimeError(f"Only {len(positives)} positive candidates, target is {target_pos}")
    if len(negatives) < target_neg:
        raise RuntimeError(f"Only {len(negatives)} negative candidates, target is {target_neg}")

    added_rows = positives[:target_pos] + negatives[:target_neg]
    same_test_added = sum(1 for row in added_rows if bool(row.get("_same_test_idset")))
    for row in added_rows:
        row.pop("_same_test_idset", None)
        if int(row.get("correct", 0)) == 1:
            row.setdefault("api_clean_positive", None)
            row.setdefault("api_clean_judgement", {"manual_review_needed": True})

    rng.shuffle(added_rows)
    output_rows = existing_rows + added_rows
    write_jsonl(args.output, output_rows)
    if args.added_output:
        write_jsonl(args.added_output, added_rows)

    print(f"existing_rows={len(existing_rows)}")
    print(f"test_idsets={len(test_ids)}")
    print(f"excluded_test_pair_indexes={len(test_pair_indexes)}")
    print(f"positive_candidates={len(positives)}")
    print(f"negative_candidates={len(negatives)}")
    print(f"added_rows={len(added_rows)}")
    print(f"added_positive={target_pos}")
    print(f"added_negative={target_neg}")
    print(f"added_rows_with_test_idset={same_test_added}")
    print(f"output_rows={len(output_rows)}")
    print(f"output={args.output}")
    if args.added_output:
        print(f"added_output={args.added_output}")


if __name__ == "__main__":
    main()
