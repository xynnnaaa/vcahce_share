"""Append vCache rows whose ID_Set already exists in the current sample.

This is useful for building a review/eval subset where rows remain useful after
singleton ID_Set groups are filtered out.  The input CSV is not modified unless
the output path is explicitly the same path.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-csv", type=Path, required=True)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--sample-output-csv", type=Path, help="Optional CSV containing only sampled new rows.")
    parser.add_argument("--sample-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--pair-index-column", default="pair_index")
    parser.add_argument(
        "--extra-empty-json-columns",
        default="llm_question_keyword_indices,llm_question_keywords",
        help="Comma-separated columns to add as [] when absent in source.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def nonempty(row: dict[str, str], column: str) -> str:
    return str(row.get(column, "") or "").strip()


def main() -> None:
    args = parse_args()
    if args.sample_size <= 0:
        raise ValueError("--sample-size must be positive")

    existing_fields, existing_rows = read_csv(args.existing_csv)
    source_fields, source_rows = read_csv(args.source_csv)
    for column in (args.id_column, args.pair_index_column):
        if column not in existing_fields:
            raise ValueError(f"{column!r} missing from existing CSV")
        if column not in source_fields:
            raise ValueError(f"{column!r} missing from source CSV")

    existing_ids = {nonempty(row, args.id_column) for row in existing_rows if nonempty(row, args.id_column)}
    existing_pair_indexes = {
        nonempty(row, args.pair_index_column)
        for row in existing_rows
        if nonempty(row, args.pair_index_column)
    }
    candidates = [
        row
        for row in source_rows
        if nonempty(row, args.id_column) in existing_ids
        and nonempty(row, args.pair_index_column)
        and nonempty(row, args.pair_index_column) not in existing_pair_indexes
    ]
    if len(candidates) < args.sample_size:
        raise ValueError(
            f"Only {len(candidates)} candidates share an existing {args.id_column}, "
            f"but sample-size={args.sample_size}"
        )

    rng = random.Random(args.seed)
    sampled = rng.sample(candidates, args.sample_size)

    extra_empty_columns = [
        column.strip()
        for column in str(args.extra_empty_json_columns or "").split(",")
        if column.strip()
    ]
    output_fields = list(existing_fields)
    for column in extra_empty_columns:
        if column not in output_fields:
            output_fields.append(column)

    normalized_sampled = []
    for row in sampled:
        out = {field: row.get(field, "") for field in output_fields}
        for column in extra_empty_columns:
            if not str(out.get(column, "") or "").strip():
                out[column] = "[]"
        normalized_sampled.append(out)

    write_csv(args.output_csv, output_fields, existing_rows + normalized_sampled)
    if args.sample_output_csv:
        write_csv(args.sample_output_csv, output_fields, normalized_sampled)

    print(f"existing_rows={len(existing_rows)}")
    print(f"source_rows={len(source_rows)}")
    print(f"existing_nonempty_idsets={len(existing_ids)}")
    print(f"same_idset_non_overlapping_candidates={len(candidates)}")
    print(f"sampled_rows={len(normalized_sampled)}")
    print(f"output_rows={len(existing_rows) + len(normalized_sampled)}")
    print(f"output_csv={args.output_csv}")
    if args.sample_output_csv:
        print(f"sample_output_csv={args.sample_output_csv}")


if __name__ == "__main__":
    main()
