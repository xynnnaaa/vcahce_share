"""Append random non-overlapping source rows to a vCache CSV.

The input vCache CSV is never modified.  New rows are sampled from the source
CSV by excluding pair_index values already present in the existing vCache CSV.
Output fields follow the existing vCache CSV; missing API keyword fields are
filled with empty JSON arrays.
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
    parser.add_argument("--sample-output-csv", type=Path, help="Optional CSV containing only newly sampled rows.")
    parser.add_argument("--sample-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pair-index-column", default="pair_index")
    parser.add_argument(
        "--empty-api-keywords",
        default="[]",
        help="Value used for missing llm_question_keyword* fields (default: []).",
    )
    return parser.parse_args()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    temp_path.replace(path)


def main() -> None:
    args = parse_args()
    if args.sample_size <= 0:
        raise ValueError("--sample-size must be positive")

    existing_fields, existing_rows = read_csv(args.existing_csv)
    source_fields, source_rows = read_csv(args.source_csv)
    if args.pair_index_column not in existing_fields:
        raise ValueError(f"{args.existing_csv} lacks {args.pair_index_column!r}")
    if args.pair_index_column not in source_fields:
        raise ValueError(f"{args.source_csv} lacks {args.pair_index_column!r}")

    existing_pair_indexes = {
        str(row.get(args.pair_index_column, "") or "").strip()
        for row in existing_rows
        if str(row.get(args.pair_index_column, "") or "").strip()
    }
    candidates = [
        row
        for row in source_rows
        if str(row.get(args.pair_index_column, "") or "").strip()
        and str(row.get(args.pair_index_column, "") or "").strip()
        not in existing_pair_indexes
    ]
    if len(candidates) < args.sample_size:
        raise ValueError(
            f"Only {len(candidates)} non-overlapping source rows available; "
            f"requested {args.sample_size}"
        )

    rng = random.Random(args.seed)
    sampled = rng.sample(candidates, args.sample_size)
    output_fields = list(existing_fields)
    for field in source_fields:
        if field in {"turn_index"}:
            continue
        if field not in output_fields:
            output_fields.append(field)

    normalized_sampled = []
    for source_row in sampled:
        row = {field: source_row.get(field, "") for field in output_fields}
        for field in ("llm_question_keyword_indices", "llm_question_keywords"):
            if field in output_fields and not str(row.get(field, "") or "").strip():
                row[field] = args.empty_api_keywords
        normalized_sampled.append(row)

    combined_rows = [
        {field: row.get(field, "") for field in output_fields}
        for row in existing_rows
    ] + normalized_sampled

    write_csv(args.output_csv, output_fields, combined_rows)
    if args.sample_output_csv:
        write_csv(args.sample_output_csv, output_fields, normalized_sampled)

    print(f"existing_rows={len(existing_rows)}")
    print(f"source_rows={len(source_rows)}")
    print(f"existing_pair_indexes={len(existing_pair_indexes)}")
    print(f"candidate_rows={len(candidates)}")
    print(f"sampled_rows={len(normalized_sampled)}")
    print(f"output_rows={len(combined_rows)}")
    print(f"output_csv={args.output_csv}")
    if args.sample_output_csv:
        print(f"sample_output_csv={args.sample_output_csv}")


if __name__ == "__main__":
    main()
