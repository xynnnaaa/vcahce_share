"""Add API-selected question keyword fields from pair JSONL back to vCache CSV.

The API enrichment script writes two pair-level fields:

* llm_question_keyword_indices: {"a": [...], "b": [...]}
* llm_question_keywords: {"a": [...], "b": [...]}

This script maps those side-specific values back to one-row-per-prompt vCache
CSV files.  Matching is prompt based by default, so shuffled CSV rows are fine.
If the CSV prompt text differs slightly, pass the exact CSV prompt column with
``--csv-prompt-column``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


KEYWORD_INDICES_COLUMN = "llm_question_keyword_indices"
KEYWORDS_COLUMN = "llm_question_keywords"
DEFAULT_PROMPT_COLUMNS = (
    "prompt",
    "Prompt",
    "full_prompt",
    "query",
    "question",
    "text",
    "content",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Existing vCache CSV, for example vcache_test_with_dialogue_id_shuffled.csv.",
    )
    parser.add_argument(
        "--api-jsonl",
        type=Path,
        required=True,
        help="JSONL enriched by extract_question_keywords_api.py.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Output CSV with API keyword columns added.",
    )
    parser.add_argument(
        "--csv-prompt-column",
        help="CSV column containing the complete prompt. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--unmatched-output",
        type=Path,
        help="Optional CSV listing input rows that could not be matched.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Overwrite existing keyword columns instead of failing.",
    )
    return parser.parse_args()


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize_prompt(value: Any) -> str:
    return str(value or "").strip().replace("\r\n", "\n").replace("\r", "\n")


def choose_prompt_column(fieldnames: list[str], explicit: str | None) -> str:
    if explicit:
        if explicit not in fieldnames:
            raise ValueError(
                f"--csv-prompt-column {explicit!r} is not in CSV columns: {fieldnames}"
            )
        return explicit
    for name in DEFAULT_PROMPT_COLUMNS:
        if name in fieldnames:
            return name
    raise ValueError(
        "Could not auto-detect prompt column. Pass --csv-prompt-column. "
        f"CSV columns: {fieldnames}"
    )


def side_value(row: dict[str, Any], column: str, side: str) -> list[Any]:
    value = row.get(column, {})
    if not isinstance(value, dict):
        return []
    selected = value.get(side, [])
    return selected if isinstance(selected, list) else []


def build_prompt_index(api_jsonl: Path) -> dict[str, dict[str, str]]:
    prompt_to_records: dict[str, list[dict[str, str]]] = defaultdict(list)
    with api_jsonl.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {api_jsonl}:{line_number}") from exc
            for side in ("a", "b"):
                prompt = normalize_prompt(row.get(f"prompt_{side}"))
                if not prompt:
                    continue
                prompt_to_records[prompt].append(
                    {
                        KEYWORD_INDICES_COLUMN: compact_json(
                            side_value(row, KEYWORD_INDICES_COLUMN, side)
                        ),
                        KEYWORDS_COLUMN: compact_json(
                            side_value(row, KEYWORDS_COLUMN, side)
                        ),
                    }
                )

    index: dict[str, dict[str, str]] = {}
    conflicts = 0
    for prompt, records in prompt_to_records.items():
        counts = Counter(
            (
                record[KEYWORD_INDICES_COLUMN],
                record[KEYWORDS_COLUMN],
            )
            for record in records
        )
        (indices, keywords), _ = counts.most_common(1)[0]
        if len(counts) > 1:
            conflicts += 1
        index[prompt] = {
            KEYWORD_INDICES_COLUMN: indices,
            KEYWORDS_COLUMN: keywords,
        }
    if conflicts:
        print(
            f"warning: {conflicts} prompts had conflicting API keyword values; "
            "used the most common value for each prompt"
        )
    return index


def main() -> None:
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(args.input_csv)
    if not args.api_jsonl.is_file():
        raise FileNotFoundError(args.api_jsonl)

    prompt_index = build_prompt_index(args.api_jsonl)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    with args.input_csv.open("r", encoding="utf-8-sig", newline="") as input_handle:
        reader = csv.DictReader(input_handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {args.input_csv}")
        prompt_column = choose_prompt_column(reader.fieldnames, args.csv_prompt_column)
        new_columns = [KEYWORD_INDICES_COLUMN, KEYWORDS_COLUMN]
        existing = [name for name in new_columns if name in reader.fieldnames]
        if existing and not args.overwrite_existing:
            raise ValueError(
                f"CSV already contains {existing}; pass --overwrite-existing to replace them"
            )
        fieldnames = list(reader.fieldnames)
        for column in new_columns:
            if column not in fieldnames:
                fieldnames.append(column)

        rows = []
        unmatched = []
        for row_number, row in enumerate(reader, 2):
            match = prompt_index.get(normalize_prompt(row.get(prompt_column)))
            if match is None:
                row[KEYWORD_INDICES_COLUMN] = "[]"
                row[KEYWORDS_COLUMN] = "[]"
                unmatched.append({"csv_line": row_number, **row})
            else:
                row.update(match)
            rows.append(row)

    with args.output_csv.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if args.unmatched_output:
        args.unmatched_output.parent.mkdir(parents=True, exist_ok=True)
        with args.unmatched_output.open("w", encoding="utf-8", newline="") as handle:
            unmatched_fields = ["csv_line", *fieldnames]
            writer = csv.DictWriter(handle, fieldnames=unmatched_fields)
            writer.writeheader()
            writer.writerows(unmatched)

    print(f"csv_rows={len(rows)}")
    print(f"api_unique_prompts={len(prompt_index)}")
    print(f"matched_rows={len(rows) - len(unmatched)}")
    print(f"unmatched_rows={len(unmatched)}")
    print(f"prompt_column={prompt_column}")
    print(f"output={args.output_csv}")
    if args.unmatched_output:
        print(f"unmatched_output={args.unmatched_output}")


if __name__ == "__main__":
    main()
