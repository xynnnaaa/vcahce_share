w"""Manually merge two audited UCloud ID_Set values in a CSV dataset.

Every row whose ID_Set equals either input ID is assigned the chosen target
ID. Source and output may be the same path; in that case an atomic temporary-
file replacement avoids leaving a partially written CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def normalize_id(value: object) -> str:
    return "" if value is None else str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge two manually verified ID_Set values and write a new CSV."
    )
    parser.add_argument("--source", required=True, help="Input CSV.")
    parser.add_argument("--output", required=True, help="Merged CSV; may equal --source.")
    parser.add_argument("--id-set-a", required=True, help="First ID_Set; retained by default.")
    parser.add_argument("--id-set-b", required=True, help="Second ID_Set to merge.")
    parser.add_argument(
        "--target-id-set",
        help="ID_Set retained after merging; must equal id-set-a or id-set-b. Default: id-set-a.",
    )
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--audit", help="Optional JSON audit path; default is OUTPUT.manual_merge.json.")
    parser.add_argument("--reason", default="manually verified equivalent")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    if not source.is_file():
        parser.error(f"source CSV does not exist: {source}")

    id_a = normalize_id(args.id_set_a)
    id_b = normalize_id(args.id_set_b)
    target = normalize_id(args.target_id_set) if args.target_id_set is not None else id_a
    if not id_a or not id_b:
        parser.error("both ID_Set values must be non-empty")
    if id_a == id_b:
        parser.error("--id-set-a and --id-set-b are already identical")
    if target not in {id_a, id_b}:
        parser.error("--target-id-set must equal --id-set-a or --id-set-b")

    with source.open("r", encoding=args.encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or args.id_column not in reader.fieldnames:
            parser.error(f"source CSV does not contain column {args.id_column!r}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    before = Counter(normalize_id(row.get(args.id_column)) for row in rows)
    missing = [value for value in (id_a, id_b) if before[value] == 0]
    if missing:
        parser.error(f"ID_Set value(s) not found in source CSV: {', '.join(missing)}")

    changed_rows = 0
    for row in rows:
        current = normalize_id(row.get(args.id_column))
        if current in {id_a, id_b}:
            if current != target:
                changed_rows += 1
            row[args.id_column] = target

    output.parent.mkdir(parents=True, exist_ok=True)
    in_place = source == output
    temporary_path = None
    try:
        if in_place:
            descriptor, temporary_name = tempfile.mkstemp(
                dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            destination = temporary_path
        else:
            destination = output
        with destination.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        if in_place:
            os.replace(temporary_path, output)
            temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    audit_path = Path(args.audit).resolve() if args.audit else output.with_suffix(output.suffix + ".manual_merge.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "operation": "manual_id_set_merge",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "output": str(output),
        "in_place": in_place,
        "id_column": args.id_column,
        "id_set_a": id_a,
        "id_set_b": id_b,
        "target_id_set": target,
        "reason": args.reason,
        "source_total_rows": len(rows),
        "rows_in_id_set_a_before": before[id_a],
        "rows_in_id_set_b_before": before[id_b],
        "rows_in_target_after": before[id_a] + before[id_b],
        "rows_changed": changed_rows,
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"Merged CSV: {output}")
    print(f"Audit JSON: {audit_path}")


if __name__ == "__main__":
    main()
