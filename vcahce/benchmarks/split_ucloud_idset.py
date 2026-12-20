"""Create deterministic group-aware UCloud train/test CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.train_ucloud_embedding import (
    read_rows,
    split_by_id_set,
    split_train_validation,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.0,
        help="Fraction split from the development portion for validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be between 0 and 1")
    if not 0 <= args.validation_ratio < 1:
        raise ValueError("--validation-ratio must be in [0, 1)")

    rows = read_rows(args.dataset, "prompt")
    development_rows, test_rows, _ = split_by_id_set(
        rows, args.train_ratio, args.seed
    )
    if args.validation_ratio:
        train_rows, validation_rows = split_train_validation(
            development_rows, args.validation_ratio, args.seed
        )
    else:
        train_rows, validation_rows = development_rows, []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "ucloud_labeled_train.csv"
    validation_path = args.output_dir / "ucloud_labeled_validation.csv"
    test_path = args.output_dir / "ucloud_labeled_test.csv"
    write_csv(train_path, train_rows)
    write_csv(validation_path, validation_rows)
    write_csv(test_path, test_rows)

    total = len(train_rows) + len(validation_rows) + len(test_rows)
    train_ids = {row["_gid"] for row in train_rows}
    validation_ids = {row["_gid"] for row in validation_rows}
    test_ids = {row["_gid"] for row in test_rows}
    overlap = (
        (train_ids & validation_ids)
        | (train_ids & test_ids)
        | (validation_ids & test_ids)
    )
    if overlap:
        raise RuntimeError(f"ID_Set leakage between train/test: {len(overlap)} groups")

    print(f"Source rows: {total}")
    print(f"Train rows: {len(train_rows)} ({len(train_rows) / total * 100:.2f}%)")
    print(
        f"Validation rows: {len(validation_rows)} "
        f"({len(validation_rows) / total * 100:.2f}%)"
    )
    print(f"Test rows: {len(test_rows)} ({len(test_rows) / total * 100:.2f}%)")
    print(f"ID_Set overlap: {len(overlap)}")
    print(f"Train CSV: {train_path}")
    print(f"Validation CSV: {validation_path}")
    print(f"Test CSV: {test_path}")


if __name__ == "__main__":
    main()
