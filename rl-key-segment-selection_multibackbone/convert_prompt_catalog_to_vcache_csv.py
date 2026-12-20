from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


OUTPUT_COLUMNS = [
    "ID_Set",
    "prompt",
    "response",
    "pair_index",
    "dialogue_id",
    "turn_index",
    "llm_question_keyword_indices",
    "llm_question_keywords",
    "segments",
    "eligible_as_anchor",
    "id_set_prompt_count",
    "positive_pool_size",
    "negative_pool_size",
    "anchor_exclusion_reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a reviewed independent-prompt JSONL catalog into a "
            "benchmark_ucloud-compatible CSV and restore dialogue metadata."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def normalize_text(value: object) -> str:
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"No prompt catalog rows found in {path}")
    return rows


def load_source_rows(
    path: Path, required_pair_indices: set[str]
) -> dict[str, dict[str, str]]:
    by_pair_index: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"pair_index", "dialogue_id", "turn_index", "prompt"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, 2):
            pair_index = str(row.get("pair_index", "") or "").strip()
            if not pair_index:
                raise ValueError(f"Empty pair_index at {path}:{line_number}")
            if pair_index not in required_pair_indices:
                continue
            if pair_index in by_pair_index:
                raise ValueError(
                    f"Duplicate required pair_index {pair_index!r} in {path}"
                )
            by_pair_index[pair_index] = row
    return by_pair_index


def json_cell(value: object) -> str:
    return json.dumps(value if value is not None else [], ensure_ascii=False)


def main() -> None:
    args = parse_args()
    catalog_rows = load_jsonl(args.input)
    required_pair_indices = {
        str(row.get("pair_index", "") or "").strip() for row in catalog_rows
    }
    source_by_pair_index = load_source_rows(args.source_csv, required_pair_indices)
    output_rows = []
    empty_responses = 0
    reviewed_id_changes = 0

    for row_number, row in enumerate(catalog_rows, 1):
        pair_index = str(row.get("pair_index", "") or "").strip()
        source = source_by_pair_index.get(pair_index)
        if source is None:
            raise ValueError(
                f"Catalog row {row_number} pair_index {pair_index!r} "
                f"was not found in {args.source_csv}"
            )
        if normalize_text(row.get("prompt")) != normalize_text(source.get("prompt")):
            raise ValueError(
                f"Prompt mismatch for pair_index {pair_index!r}; refusing an "
                "unsafe dialogue_id join"
            )

        reviewed_id = str(row.get("id_set", "") or "").strip()
        if not reviewed_id:
            raise ValueError(f"Catalog row {row_number} has an empty id_set")
        try:
            int(reviewed_id)
        except ValueError as exc:
            raise ValueError(
                f"Catalog row {row_number} has invalid id_set {reviewed_id!r}"
            ) from exc

        response = str(row.get("response", "") or "")
        empty_responses += int(not response.strip())
        reviewed_id_changes += int(
            reviewed_id != str(source.get("ID_Set", "") or "").strip()
        )
        output_rows.append(
            {
                "ID_Set": reviewed_id,
                "prompt": str(row.get("prompt", "") or ""),
                "response": response,
                "pair_index": pair_index,
                "dialogue_id": str(source.get("dialogue_id", "") or "").strip(),
                "turn_index": str(source.get("turn_index", "") or "").strip(),
                "llm_question_keyword_indices": json_cell(
                    row.get("llm_question_keyword_indices", [])
                ),
                "llm_question_keywords": json_cell(
                    row.get("llm_question_keywords", [])
                ),
                "segments": json_cell(row.get("segments", [])),
                "eligible_as_anchor": bool(row.get("eligible_as_anchor", False)),
                "id_set_prompt_count": row.get("id_set_prompt_count", ""),
                "positive_pool_size": row.get("positive_pool_size", ""),
                "negative_pool_size": row.get("negative_pool_size", ""),
                "anchor_exclusion_reason": str(
                    row.get("anchor_exclusion_reason", "") or ""
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"catalog_rows={len(catalog_rows)}")
    print(f"matched_source_rows={len(output_rows)}")
    print(f"reviewed_id_changes_preserved={reviewed_id_changes}")
    print(f"empty_responses_preserved={empty_responses}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
