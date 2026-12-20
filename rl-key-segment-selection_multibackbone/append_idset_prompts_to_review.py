from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from segment_prompts import segment_prompt


def load_objects(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def collect_pair_indices(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "pair_index" or key.startswith("pair_index_"):
                if isinstance(item, dict):
                    found.update(str(v).strip() for v in item.values() if str(v).strip())
                elif str(item or "").strip():
                    found.add(str(item).strip())
            else:
                found.update(collect_pair_indices(item))
    elif isinstance(value, list):
        for item in value:
            found.update(collect_pair_indices(item))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append non-overlapping source prompts of one ID_Set to a review catalog."
    )
    parser.add_argument("--source-csv", required=True)
    parser.add_argument("--review-jsonl", required=True)
    parser.add_argument("--id-set", required=True)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--segments-source-jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    known_segments: dict[str, list[str]] = {}
    if args.segments_source_jsonl:
        for obj in load_objects(Path(args.segments_source_jsonl)):
            for side in ("a", "b"):
                pair_index = str(obj.get(f"pair_index_{side}", "") or "").strip()
                segments = obj.get(f"segments_{side}")
                if pair_index and isinstance(segments, list):
                    known_segments.setdefault(pair_index, [str(x) for x in segments])

    source_path = Path(args.source_csv)
    review_path = Path(args.review_jsonl)
    review_rows = load_objects(review_path)
    existing = collect_pair_indices(review_rows)
    excluded: set[str] = set(existing)
    excluded_by_path: dict[str, int] = {}
    for raw_path in args.exclude:
        path = Path(raw_path)
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                indices = {
                    str(row.get("pair_index", "") or "").strip()
                    for row in csv.DictReader(handle)
                    if str(row.get("pair_index", "") or "").strip()
                }
        else:
            indices = collect_pair_indices(load_objects(path))
        excluded_by_path[str(path)] = len(indices)
        excluded.update(indices)

    with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = [
            row for row in csv.DictReader(handle)
            if str(row.get("ID_Set", "") or "").strip() == str(args.id_set)
        ]
    eligible = [
        row for row in source_rows
        if str(row.get("pair_index", "") or "").strip() not in excluded
    ]
    import random
    random.Random(args.seed).shuffle(eligible)
    if args.limit > 0:
        eligible = eligible[: args.limit]

    backup = review_path.with_name(
        review_path.stem + f"_before_add_idset{args.id_set}" + review_path.suffix
    )
    if not backup.exists():
        shutil.copy2(review_path, backup)

    final_count = len(review_rows) + len(eligible)
    with review_path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in eligible:
            prompt = str(row.get("prompt", "") or "")
            pair_index = str(row["pair_index"])
            segments = known_segments.get(pair_index)
            if segments is None:
                segments = segment_prompt(
                    prompt, granularity="word", word_tokenizer="jieba",
                    keep_section=False, remove_stopwords=True,
                )
            item = {
                "prompt_key": f"pair_index:{row['pair_index']}",
                "pair_index": str(row["pair_index"]),
                "id_set": str(row["ID_Set"]),
                "prompt": prompt,
                "response": str(row.get("response", "") or ""),
                "segments": segments,
                "llm_question_keyword_indices": [],
                "llm_question_keywords": [],
                "eligible_as_anchor": False,
                "id_set_prompt_count": 1,
                "positive_pool_size": 0,
                "negative_pool_size": max(0, final_count - 1),
                "anchor_exclusion_reason": "no_positive_partner_after_filtering",
                "source_dialogue_id": str(row.get("dialogue_id", "") or ""),
                "source_turn_index": str(row.get("turn_index", "") or ""),
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"source_idset_rows={len(source_rows)}")
    for path, count in excluded_by_path.items():
        print(f"exclude_pair_indices={count} path={path}")
    print(f"already_in_review={len(existing)}")
    print(f"appended={len(eligible)}")
    print("appended_pair_indices=" + ",".join(str(row["pair_index"]) for row in eligible))
    print(f"backup={backup}")
    print(f"output={review_path}")


if __name__ == "__main__":
    main()
