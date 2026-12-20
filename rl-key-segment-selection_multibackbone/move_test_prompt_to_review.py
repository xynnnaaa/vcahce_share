from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def load_segments(path: Path, pair_index: str) -> list[str]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            for side in ("a", "b"):
                if str(obj.get(f"pair_index_{side}", "")) == pair_index:
                    return [str(value) for value in obj[f"segments_{side}"]]
    raise ValueError(f"pair_index={pair_index} has no segments in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Move one CSV test prompt into an independent-prompt review JSONL."
    )
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--review-jsonl", required=True)
    parser.add_argument("--segments-source-jsonl", required=True)
    parser.add_argument("--pair-index", required=True)
    args = parser.parse_args()

    test_path = Path(args.test_csv)
    review_path = Path(args.review_jsonl)
    pair_index = str(args.pair_index)

    with test_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    selected = [row for row in rows if str(row.get("pair_index", "")) == pair_index]
    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one test row for pair_index={pair_index}, found {len(selected)}"
        )

    review_text = review_path.read_text(encoding="utf-8-sig")
    review_rows = [json.loads(line) for line in review_text.splitlines() if line.strip()]
    if any(str(row.get("pair_index", "")) == pair_index for row in review_rows):
        raise ValueError(f"pair_index={pair_index} already exists in {review_path}")

    test_backup = test_path.with_name(
        test_path.stem + f"_before_move_pair{pair_index}" + test_path.suffix
    )
    review_backup = review_path.with_name(
        review_path.stem + f"_before_move_pair{pair_index}" + review_path.suffix
    )
    shutil.copy2(test_path, test_backup)
    shutil.copy2(review_path, review_backup)

    source = selected[0]
    item = {
        "prompt_key": f"pair_index:{pair_index}",
        "pair_index": pair_index,
        "id_set": str(source.get("ID_Set", "")),
        "prompt": str(source.get("prompt", "")),
        "response": str(source.get("response", "")),
        "segments": load_segments(Path(args.segments_source_jsonl), pair_index),
        "llm_question_keyword_indices": [],
        "llm_question_keywords": [],
        "eligible_as_anchor": True,
        "id_set_prompt_count": 2,
        "positive_pool_size": 1,
        "negative_pool_size": len(review_rows) - 1,
        "anchor_exclusion_reason": "",
        "source_dialogue_id": str(source.get("dialogue_id", "")),
        "source_turn_index": str(source.get("turn_index", "")),
    }

    temp_test = test_path.with_suffix(test_path.suffix + ".tmp")
    with temp_test.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            row for row in rows if str(row.get("pair_index", "")) != pair_index
        )
    temp_test.replace(test_path)
    review_rows.append(item)
    id_counts: dict[str, int] = {}
    for row in review_rows:
        id_set = str(row.get("id_set", ""))
        id_counts[id_set] = id_counts.get(id_set, 0) + 1
    for row in review_rows:
        count = id_counts[str(row.get("id_set", ""))]
        row["eligible_as_anchor"] = count > 1
        row["id_set_prompt_count"] = count
        row["positive_pool_size"] = max(0, count - 1)
        row["negative_pool_size"] = len(review_rows) - count if count > 1 else 0
        row["anchor_exclusion_reason"] = (
            "" if count > 1 else "no_positive_partner_after_filtering"
        )
    with review_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in review_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"moved_pair_index={pair_index}")
    print(f"id_set={item['id_set']}")
    print(f"test_rows={len(rows)}->{len(rows) - 1}")
    print(f"review_rows={len(review_rows)}->{len(review_rows) + 1}")
    print(f"test_backup={test_backup}")
    print(f"review_backup={review_backup}")


if __name__ == "__main__":
    main()
