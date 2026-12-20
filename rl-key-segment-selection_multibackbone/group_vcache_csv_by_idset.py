"""Group a vCache CSV by ID_Set for manual consistency review.

The input CSV is never modified.  The grouped JSONL preserves every original
field for every row.  The optional review CSV puts each ID_Set on one row with
all prompts/responses joined for quick spreadsheet inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--review-csv",
        type=Path,
        help="Optional grouped CSV for spreadsheet/manual review.",
    )
    parser.add_argument(
        "--flat-review-csv",
        type=Path,
        help=(
            "Optional item-level review CSV. One source row per CSV row, sorted "
            "by ID_Set, with prompt and response combined into one column. This "
            "avoids spreadsheet cell-length truncation for large ID_Set groups."
        ),
    )
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--response-column", default="response")
    parser.add_argument("--dialogue-id-column", default="dialogue_id")
    parser.add_argument("--pair-index-column", default="pair_index")
    parser.add_argument(
        "--max-items-in-review",
        type=int,
        default=0,
        help="Maximum rows shown per ID_Set in review CSV; 0 means all.",
    )
    parser.add_argument(
        "--sort-by",
        choices=("id", "count_desc"),
        default="count_desc",
        help="Group order in outputs (default: count_desc).",
    )
    parser.add_argument(
        "--drop-empty-idset",
        action="store_true",
        help="Skip malformed/source rows whose ID_Set is empty.",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=1,
        help="Keep only ID_Set groups with at least this many rows (default: 1).",
    )
    parser.add_argument(
        "--filtered-csv",
        type=Path,
        help=(
            "Optional row-level CSV containing only rows that pass the ID_Set "
            "filters. Original input CSV is never modified."
        ),
    )
    return parser.parse_args()


def compact_preview(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def sort_groups(groups: dict[str, list[dict[str, str]]], mode: str):
    def id_key(value: str):
        try:
            return (0, int(value))
        except ValueError:
            return (1, value)

    items = list(groups.items())
    if mode == "count_desc":
        items.sort(key=lambda item: (-len(item[1]), id_key(item[0])))
    else:
        items.sort(key=lambda item: id_key(item[0]))
    return items


def main() -> None:
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(args.input_csv)

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with args.input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if args.id_column not in fieldnames:
            raise ValueError(
                f"id column {args.id_column!r} not found; available columns: {fieldnames}"
            )
        for row_number, row in enumerate(reader, 2):
            item = dict(row)
            item["_source_line"] = str(row_number)
            id_value = str(row.get(args.id_column, "") or "").strip()
            if args.drop_empty_idset and not id_value:
                continue
            groups[id_value].append(item)

    ordered = sort_groups(groups, args.sort_by)
    if args.min_group_size > 1:
        ordered = [
            (id_set, rows)
            for id_set, rows in ordered
            if len(rows) >= args.min_group_size
        ]
        groups = dict(ordered)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for id_set, rows in ordered:
            record = {
                args.id_column: id_set,
                "count": len(rows),
                "dialogue_ids": sorted(
                    {
                        str(row.get(args.dialogue_id_column, "") or "").strip()
                        for row in rows
                        if str(row.get(args.dialogue_id_column, "") or "").strip()
                    }
                ),
                "pair_indexes": [
                    str(row.get(args.pair_index_column, "") or "").strip()
                    for row in rows
                ],
                "rows": rows,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if args.review_csv:
        args.review_csv.parent.mkdir(parents=True, exist_ok=True)
        review_fields = [
            args.id_column,
            "count",
            "dialogue_ids",
            "pair_indexes",
            "prompt_response_items",
            "prompts",
            "responses",
            "llm_question_keywords",
        ]
        with args.review_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=review_fields)
            writer.writeheader()
            for id_set, rows in ordered:
                shown = rows
                if args.max_items_in_review > 0:
                    shown = rows[: args.max_items_in_review]
                writer.writerow(
                    {
                        args.id_column: id_set,
                        "count": len(rows),
                        "dialogue_ids": "\n---\n".join(
                            sorted(
                                {
                                    str(row.get(args.dialogue_id_column, "") or "").strip()
                                    for row in rows
                                    if str(row.get(args.dialogue_id_column, "") or "").strip()
                                }
                            )
                        ),
                        "pair_indexes": "\n---\n".join(
                            str(row.get(args.pair_index_column, "") or "").strip()
                            for row in shown
                        ),
                        "prompt_response_items": "\n\n==== ITEM ====\n\n".join(
                            "pair_index={pair_index} dialogue_id={dialogue_id}\n"
                            "[PROMPT]\n{prompt}\n[RESPONSE]\n{response}".format(
                                pair_index=str(
                                    row.get(args.pair_index_column, "") or ""
                                ).strip(),
                                dialogue_id=str(
                                    row.get(args.dialogue_id_column, "") or ""
                                ).strip(),
                                prompt=compact_preview(
                                    row.get(args.prompt_column, "")
                                ),
                                response=compact_preview(
                                    row.get(args.response_column, "")
                                ),
                            )
                            for row in shown
                        ),
                        "prompts": "\n\n==== ITEM ====\n\n".join(
                            compact_preview(row.get(args.prompt_column, ""))
                            for row in shown
                        ),
                        "responses": "\n\n==== ITEM ====\n\n".join(
                            compact_preview(row.get(args.response_column, ""))
                            for row in shown
                        ),
                        "llm_question_keywords": "\n---\n".join(
                            compact_preview(row.get("llm_question_keywords", ""))
                            for row in shown
                        ),
                    }
                )

    if args.flat_review_csv:
        args.flat_review_csv.parent.mkdir(parents=True, exist_ok=True)
        flat_fields = [
            args.id_column,
            "group_count",
            "item_index_in_group",
            args.dialogue_id_column,
            args.pair_index_column,
            "prompt_response",
            "llm_question_keywords",
            *fieldnames,
        ]
        # Deduplicate if source fieldnames overlap with the leading review fields.
        flat_fields = list(dict.fromkeys(flat_fields))
        with args.flat_review_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=flat_fields)
            writer.writeheader()
            for id_set, rows in ordered:
                for item_index, row in enumerate(rows, 1):
                    out = dict(row)
                    out.update(
                        {
                            args.id_column: id_set,
                            "group_count": len(rows),
                            "item_index_in_group": item_index,
                            "prompt_response": (
                                "pair_index={pair_index} dialogue_id={dialogue_id}\n"
                                "[PROMPT]\n{prompt}\n[RESPONSE]\n{response}"
                            ).format(
                                pair_index=str(
                                    row.get(args.pair_index_column, "") or ""
                                ).strip(),
                                dialogue_id=str(
                                    row.get(args.dialogue_id_column, "") or ""
                                ).strip(),
                                prompt=compact_preview(row.get(args.prompt_column, "")),
                                response=compact_preview(
                                    row.get(args.response_column, "")
                                ),
                            ),
                        }
                    )
                    writer.writerow({field: out.get(field, "") for field in flat_fields})

    if args.filtered_csv:
        args.filtered_csv.parent.mkdir(parents=True, exist_ok=True)
        filtered_fields = list(fieldnames)
        with args.filtered_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=filtered_fields)
            writer.writeheader()
            for _id_set, rows in ordered:
                for row in rows:
                    writer.writerow(
                        {
                            field: row.get(field, "")
                            for field in filtered_fields
                        }
                    )

    print(f"input_rows={sum(len(rows) for rows in groups.values())}")
    print(f"groups={len(groups)}")
    print(f"output_jsonl={args.output_jsonl}")
    if args.review_csv:
        print(f"review_csv={args.review_csv}")
    if args.flat_review_csv:
        print(f"flat_review_csv={args.flat_review_csv}")
    if args.filtered_csv:
        print(f"filtered_csv={args.filtered_csv}")
    for id_set, rows in ordered[:10]:
        print(f"ID_Set={id_set} count={len(rows)}")


if __name__ == "__main__":
    main()
