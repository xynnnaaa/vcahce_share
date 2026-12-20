"""Extract useful subsets after appending same-ID_Set rows to a vCache CSV."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-repeated-csv", type=Path, required=True)
    parser.add_argument("--plus-repeated-csv", type=Path, required=True)
    parser.add_argument("--new-rows-csv", type=Path, required=True)
    parser.add_argument("--new-rows-in-final-output", type=Path, required=True)
    parser.add_argument("--new-idset-final-output", type=Path, required=True)
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--pair-index-column", default="pair_index")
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


def value(row: dict[str, str], column: str) -> str:
    return str(row.get(column, "") or "").strip()


def main() -> None:
    args = parse_args()
    base_fields, base_repeated_rows = read_csv(args.base_repeated_csv)
    plus_fields, plus_repeated_rows = read_csv(args.plus_repeated_csv)
    new_fields, new_rows = read_csv(args.new_rows_csv)

    for fields, path in (
        (base_fields, args.base_repeated_csv),
        (plus_fields, args.plus_repeated_csv),
        (new_fields, args.new_rows_csv),
    ):
        for column in (args.id_column, args.pair_index_column):
            if column not in fields:
                raise ValueError(f"{column!r} missing from {path}")

    base_repeated_idsets = {value(row, args.id_column) for row in base_repeated_rows if value(row, args.id_column)}
    plus_repeated_idsets = {value(row, args.id_column) for row in plus_repeated_rows if value(row, args.id_column)}
    final_pair_indexes = {value(row, args.pair_index_column) for row in plus_repeated_rows if value(row, args.pair_index_column)}
    newly_repeated_idsets = plus_repeated_idsets - base_repeated_idsets

    new_rows_in_final = [
        row for row in new_rows
        if value(row, args.pair_index_column) in final_pair_indexes
    ]
    new_idset_final_rows = [
        row for row in plus_repeated_rows
        if value(row, args.id_column) in newly_repeated_idsets
    ]

    write_csv(args.new_rows_in_final_output, new_fields, new_rows_in_final)
    write_csv(args.new_idset_final_output, plus_fields, new_idset_final_rows)

    new_final_counts = Counter(value(row, args.id_column) for row in new_rows_in_final if value(row, args.id_column))
    new_idset_counts = Counter(value(row, args.id_column) for row in new_idset_final_rows if value(row, args.id_column))

    print(f"base_repeated_rows={len(base_repeated_rows)}")
    print(f"base_repeated_idset_groups={len(base_repeated_idsets)}")
    print(f"plus_repeated_rows={len(plus_repeated_rows)}")
    print(f"plus_repeated_idset_groups={len(plus_repeated_idsets)}")
    print(f"newly_repeated_idset_groups={len(newly_repeated_idsets)}")
    print(f"new_rows_in_final={len(new_rows_in_final)}")
    print(f"new_idset_final_rows={len(new_idset_final_rows)}")
    print(f"new_rows_in_final_output={args.new_rows_in_final_output}")
    print(f"new_idset_final_output={args.new_idset_final_output}")
    print("top_new_rows_in_final=" + repr(new_final_counts.most_common(10)))
    print("top_newly_repeated_idsets=" + repr(new_idset_counts.most_common(10)))


if __name__ == "__main__":
    main()
