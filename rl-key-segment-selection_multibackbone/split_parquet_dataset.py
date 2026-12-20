"""Split a Parquet dataset into disjoint row subsets with fixed counts.

The train and validation sizes are specified explicitly; every remaining row
is written to the test split. ID_Set values are allowed to occur in multiple
splits, while each source row is assigned to exactly one split. All original
columns, including list-valued ``segments``, are preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def normalized_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def index_digest(indexes: np.ndarray) -> str:
    payload = ",".join(str(int(value)) for value in sorted(indexes.tolist()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, required=True)
    parser.add_argument("--validation-count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--text-column", default="prompt")
    parser.add_argument(
        "--output-format", choices=["parquet", "jsonl", "both"], default="parquet",
        help=(
            "Write Parquet files, line-delimited JSON files, or both. JSONL "
            "keeps segments as arrays and can be read directly by API labeling."
        ),
    )
    parser.add_argument(
        "--deduplicate-text",
        action="store_true",
        help=(
            "Before splitting, keep only the first case/whitespace-normalized "
            "occurrence of --text-column. Disabled by default."
        ),
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input does not exist: {args.input}")
    if args.train_count < 0 or args.validation_count < 0:
        parser.error("--train-count and --validation-count must be >= 0")

    frame = pd.read_parquet(args.input)
    required = {args.id_column, args.text_column}
    missing = required - set(frame.columns)
    if missing:
        parser.error(f"input is missing columns: {sorted(missing)}")

    original_rows = len(frame)
    if args.deduplicate_text:
        keys = frame[args.text_column].map(normalized_text)
        frame = frame.loc[~keys.duplicated(keep="first")].copy()
    # Preserve the original index only in memory for leakage verification; do
    # not add it to the output, so every split retains the input schema.
    source_indexes = frame.index.to_numpy(dtype=np.int64, copy=True)

    requested = args.train_count + args.validation_count
    if requested > len(frame):
        parser.error(
            f"train+validation counts exceed available rows: "
            f"{args.train_count}+{args.validation_count}>{len(frame)}"
        )

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(frame))
    train_positions = order[:args.train_count]
    validation_positions = order[
        args.train_count:args.train_count + args.validation_count
    ]
    test_positions = order[args.train_count + args.validation_count:]

    position_sets = [
        set(train_positions.tolist()),
        set(validation_positions.tolist()),
        set(test_positions.tolist()),
    ]
    if any(
        position_sets[left] & position_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise RuntimeError("source-row leakage detected across splits")
    if len(set().union(*position_sets)) != len(frame):
        raise RuntimeError("not every eligible source row was assigned exactly once")

    splits = {
        "train": train_positions,
        "validation": validation_positions,
        "test": test_positions,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    id_sets: dict[str, set[str]] = {}
    report: dict[str, object] = {
        "input": str(args.input),
        "input_rows": original_rows,
        "eligible_rows": len(frame),
        "duplicate_text_rows_removed": original_rows - len(frame),
        "deduplicate_text": args.deduplicate_text,
        "seed": args.seed,
        "split_unit": "source_row",
        "id_sets_may_overlap_across_splits": True,
        "source_rows_disjoint_across_splits": True,
        "test_receives_all_remaining_rows": True,
        "columns": list(frame.columns),
    }

    for name, positions in splits.items():
        split_frame = frame.iloc[positions].reset_index(drop=True)
        outputs: dict[str, str] = {}
        if args.output_format in {"parquet", "both"}:
            parquet_output = args.output_dir / f"{name}.parquet"
            split_frame.to_parquet(parquet_output, index=False)
            outputs["parquet"] = str(parquet_output)
        if args.output_format in {"jsonl", "both"}:
            jsonl_output = args.output_dir / f"{name}.jsonl"
            split_frame.to_json(
                jsonl_output,
                orient="records",
                lines=True,
                force_ascii=False,
            )
            outputs["jsonl"] = str(jsonl_output)
        ids = set(split_frame[args.id_column].astype(str))
        id_sets[name] = ids
        selected_source_indexes = source_indexes[positions]
        report[name] = {
            "rows": len(split_frame),
            "id_sets": len(ids),
            "source_index_sha256": index_digest(selected_source_indexes),
            "outputs": outputs,
        }

    report["shared_id_sets"] = {
        "train_validation": len(id_sets["train"] & id_sets["validation"]),
        "train_test": len(id_sets["train"] & id_sets["test"]),
        "validation_test": len(id_sets["validation"] & id_sets["test"]),
        "all_three": len(
            id_sets["train"] & id_sets["validation"] & id_sets["test"]
        ),
    }
    report_path = args.output_dir / "split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
