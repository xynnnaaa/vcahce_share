"""Split prompt rows while controlling within-split ID_Set multiplicity.

The default recipe creates the English selector split discussed for SFT/RL:

* train: 200 ID_Sets with 3--5 rows plus 200 one-row ID_Sets (1000 rows),
* validation: 40 ID_Sets with 3--5 rows plus 40 one-row ID_Sets
  (200 rows),
* test: every remaining source row.

Source rows never overlap.  ID_Set values may overlap across splits.  By
default validation multi-row groups are taken from training ID_Sets whenever
enough unused rows exist, which measures generalisation to new phrasings of a
known semantic group.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--id-column", default="ID_Set")
    parser.add_argument("--text-column", default="prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-format", choices=["parquet", "jsonl", "both"], default="both"
    )
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--train-multi-idsets", type=int, default=200)
    parser.add_argument("--train-single-idsets", type=int, default=200)
    parser.add_argument("--validation-count", type=int, default=200)
    parser.add_argument("--validation-multi-idsets", type=int, default=40)
    parser.add_argument("--validation-single-idsets", type=int, default=40)
    parser.add_argument("--multi-min", type=int, default=3)
    parser.add_argument("--multi-max", type=int, default=5)
    parser.add_argument(
        "--validation-multi-overlap-ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of validation multi-row ID_Sets requested from training "
            "multi-row ID_Sets. Rows remain disjoint (default: 1.0)."
        ),
    )
    parser.add_argument(
        "--deduplicate-text",
        action="store_true",
        help="Remove later case/whitespace-normalized duplicate prompts first.",
    )
    parser.add_argument(
        "--exclude-prompt-collections",
        action="store_true",
        help=(
            "Exclude rows whose prompt field starts with a {prompts: [...]} "
            "collection wrapper. Use this when one model-output cell contains "
            "multiple prompt variants and has not yet been expanded to rows."
        ),
    )
    parser.add_argument(
        "--drop-empty-segments",
        action="store_true",
        help="Drop rows whose segments array is absent or empty before splitting.",
    )
    parser.add_argument("--segments-column", default="segments")
    return parser.parse_args()


def normalized_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


PROMPT_COLLECTION_PATTERN = re.compile(
    r"^\s*(?:\{\s*)?(?:\\?[\"'])?prompts(?:\\?[\"'])?\s*:\s*\[",
    re.IGNORECASE,
)


def is_prompt_collection(value: object) -> bool:
    return bool(PROMPT_COLLECTION_PATTERN.search(str(value or "")))


def has_segments(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return bool(value.strip())
    try:
        return len(value) > 0
    except TypeError:
        return False


def read_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".jsonl", ".json"}:
        return pd.read_json(path, lines=True)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported input format: {path.suffix}")


def target_sizes(
    total_rows: int,
    multi_idsets: int,
    single_idsets: int,
    minimum: int,
    maximum: int,
    rng: random.Random,
) -> list[int]:
    """Return shuffled multi-group sizes that exactly meet a split row count."""
    multi_rows = total_rows - single_idsets
    low = multi_idsets * minimum
    high = multi_idsets * maximum
    if not low <= multi_rows <= high:
        raise ValueError(
            f"impossible split recipe: {total_rows} total rows minus "
            f"{single_idsets} singleton rows leaves {multi_rows} multi rows, "
            f"but {multi_idsets} groups of size {minimum}..{maximum} require "
            f"{low}..{high} rows"
        )
    # Start with genuinely varied sizes, then make one-step random corrections
    # until the exact requested row total is reached.  Starting every group at
    # ``minimum`` would turn an average-size target (e.g. 4 in a 3--5 range)
    # into the unhelpful all-4 distribution.
    sizes = [rng.randint(minimum, maximum) for _ in range(multi_idsets)]
    difference = multi_rows - sum(sizes)
    while difference:
        if difference > 0:
            eligible = [i for i, size in enumerate(sizes) if size < maximum]
            index = rng.choice(eligible)
            sizes[index] += 1
            difference -= 1
        else:
            eligible = [i for i, size in enumerate(sizes) if size > minimum]
            index = rng.choice(eligible)
            sizes[index] -= 1
            difference += 1
    rng.shuffle(sizes)
    return sizes


def choose_new_multi_groups(
    pools: dict[str, list[int]],
    sizes: list[int],
    excluded_ids: set[str],
    used_rows: set[int],
    rng: random.Random,
) -> dict[str, list[int]]:
    candidates = list(pools)
    rng.shuffle(candidates)
    selected: dict[str, list[int]] = {}
    # Allocate large targets first so small groups cannot consume scarce IDs.
    for size in sorted(sizes, reverse=True):
        eligible = [
            group_id for group_id in candidates
            if group_id not in excluded_ids and group_id not in selected
            and sum(index not in used_rows for index in pools[group_id]) >= size
        ]
        if not eligible:
            raise RuntimeError(
                f"not enough unused ID_Sets with at least {size} available rows"
            )
        group_id = eligible[0]
        available = [index for index in pools[group_id] if index not in used_rows]
        rng.shuffle(available)
        rows = available[:size]
        selected[group_id] = rows
        used_rows.update(rows)
    return selected


def choose_overlap_multi_groups(
    pools: dict[str, list[int]],
    train_groups: dict[str, list[int]],
    sizes: list[int],
    used_rows: set[int],
    rng: random.Random,
) -> dict[str, list[int]]:
    candidates = list(train_groups)
    rng.shuffle(candidates)
    selected: dict[str, list[int]] = {}
    for size in sorted(sizes, reverse=True):
        eligible = [
            group_id for group_id in candidates
            if group_id not in selected
            and sum(index not in used_rows for index in pools[group_id]) >= size
        ]
        if not eligible:
            break
        group_id = eligible[0]
        available = [index for index in pools[group_id] if index not in used_rows]
        rng.shuffle(available)
        rows = available[:size]
        selected[group_id] = rows
        used_rows.update(rows)
    return selected


def choose_single_groups(
    pools: dict[str, list[int]],
    count: int,
    excluded_ids: set[str],
    used_rows: set[int],
    rng: random.Random,
) -> dict[str, list[int]]:
    candidates = [
        group_id for group_id, indexes in pools.items()
        if group_id not in excluded_ids
        and any(index not in used_rows for index in indexes)
    ]
    rng.shuffle(candidates)
    if len(candidates) < count:
        raise RuntimeError(
            f"need {count} one-row ID_Sets but only {len(candidates)} are available"
        )
    selected: dict[str, list[int]] = {}
    for group_id in candidates[:count]:
        available = [index for index in pools[group_id] if index not in used_rows]
        index = rng.choice(available)
        selected[group_id] = [index]
        used_rows.add(index)
    return selected


def flatten(groups: dict[str, list[int]], rng: random.Random) -> np.ndarray:
    rows = [index for indexes in groups.values() for index in indexes]
    rng.shuffle(rows)
    return np.asarray(rows, dtype=np.int64)


def digest(indexes: Iterable[int]) -> str:
    payload = ",".join(str(value) for value in sorted(int(x) for x in indexes))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_summary(frame: pd.DataFrame, positions: np.ndarray, id_column: str) -> dict:
    counts = frame.iloc[positions][id_column].astype(str).value_counts()
    distribution = Counter(int(value) for value in counts.tolist())
    return {
        "rows": int(len(positions)),
        "id_sets": int(len(counts)),
        "multi_sample_id_sets": int((counts > 1).sum()),
        "multi_sample_rows": int(counts[counts > 1].sum()),
        "single_sample_id_sets": int((counts == 1).sum()),
        "group_size_distribution": {
            str(size): int(number) for size, number in sorted(distribution.items())
        },
        "source_index_sha256": digest(positions),
    }


def write_split(
    frame: pd.DataFrame,
    positions: np.ndarray,
    name: str,
    output_dir: Path,
    output_format: str,
) -> dict[str, str]:
    selected = frame.iloc[positions].reset_index(drop=True)
    outputs: dict[str, str] = {}
    if output_format in {"parquet", "both"}:
        path = output_dir / f"{name}.parquet"
        selected.to_parquet(path, index=False)
        outputs["parquet"] = str(path)
    if output_format in {"jsonl", "both"}:
        path = output_dir / f"{name}.jsonl"
        selected.to_json(path, orient="records", lines=True, force_ascii=False)
        outputs["jsonl"] = str(path)
    return outputs


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.multi_min < 2 or args.multi_max < args.multi_min:
        raise ValueError("require 2 <= --multi-min <= --multi-max")
    if not 0.0 <= args.validation_multi_overlap_ratio <= 1.0:
        raise ValueError("--validation-multi-overlap-ratio must be in [0, 1]")
    for value in (
        args.train_count, args.train_multi_idsets, args.train_single_idsets,
        args.validation_count, args.validation_multi_idsets,
        args.validation_single_idsets,
    ):
        if value < 0:
            raise ValueError("split counts must be non-negative")

    frame = read_frame(args.input)
    missing = {args.id_column, args.text_column} - set(frame.columns)
    if missing:
        raise ValueError(f"input is missing columns: {sorted(missing)}")
    original_rows = len(frame)
    prompt_collection_rows_removed = 0
    empty_segment_rows_removed = 0
    if args.exclude_prompt_collections:
        collection_mask = frame[args.text_column].map(is_prompt_collection)
        prompt_collection_rows_removed = int(collection_mask.sum())
        frame = frame.loc[~collection_mask].copy()
    if args.drop_empty_segments:
        if args.segments_column not in frame.columns:
            raise ValueError(
                f"--drop-empty-segments requires column {args.segments_column!r}"
            )
        segment_mask = frame[args.segments_column].map(has_segments)
        empty_segment_rows_removed = int((~segment_mask).sum())
        frame = frame.loc[segment_mask].copy()
    if args.deduplicate_text:
        keys = frame[args.text_column].map(normalized_text)
        frame = frame.loc[~keys.duplicated(keep="first")].reset_index(drop=True)
    else:
        frame = frame.reset_index(drop=True)

    rng = random.Random(args.seed)
    pools: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(frame[args.id_column].astype(str)):
        pools[group_id].append(index)
    for indexes in pools.values():
        rng.shuffle(indexes)

    train_sizes = target_sizes(
        args.train_count, args.train_multi_idsets, args.train_single_idsets,
        args.multi_min, args.multi_max, rng,
    )
    validation_sizes = target_sizes(
        args.validation_count, args.validation_multi_idsets,
        args.validation_single_idsets, args.multi_min, args.multi_max, rng,
    )

    used_rows: set[int] = set()
    train_multi = choose_new_multi_groups(
        pools, train_sizes, set(), used_rows, rng
    )
    train_single = choose_single_groups(
        pools, args.train_single_idsets, set(train_multi), used_rows, rng
    )

    requested_overlap = round(
        args.validation_multi_idsets * args.validation_multi_overlap_ratio
    )
    overlap_sizes = validation_sizes[:requested_overlap]
    validation_multi = choose_overlap_multi_groups(
        pools, train_multi, overlap_sizes, used_rows, rng
    )
    remaining_sizes = validation_sizes[len(validation_multi):]
    new_validation_multi = choose_new_multi_groups(
        pools,
        remaining_sizes,
        set(validation_multi) | set(train_multi) | set(train_single),
        used_rows,
        rng,
    )
    validation_multi.update(new_validation_multi)
    validation_single = choose_single_groups(
        pools,
        args.validation_single_idsets,
        set(validation_multi),
        used_rows,
        rng,
    )

    train_groups = {**train_multi, **train_single}
    validation_groups = {**validation_multi, **validation_single}
    train_positions = flatten(train_groups, rng)
    validation_positions = flatten(validation_groups, rng)
    test_positions = np.asarray(
        [index for index in range(len(frame)) if index not in used_rows],
        dtype=np.int64,
    )
    rng.shuffle(test_positions)

    split_sets = [set(x.tolist()) for x in (
        train_positions, validation_positions, test_positions
    )]
    if any(
        split_sets[i] & split_sets[j]
        for i in range(3) for j in range(i + 1, 3)
    ):
        raise RuntimeError("source-row leakage detected")
    if len(set().union(*split_sets)) != len(frame):
        raise RuntimeError("not every eligible source row was assigned exactly once")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_positions = {
        "train": train_positions,
        "validation": validation_positions,
        "test": test_positions,
    }
    split_ids: dict[str, set[str]] = {}
    report: dict[str, object] = {
        "input": str(args.input),
        "input_rows": original_rows,
        "eligible_rows": len(frame),
        "prompt_collection_rows_removed": prompt_collection_rows_removed,
        "empty_segment_rows_removed": empty_segment_rows_removed,
        "duplicate_text_rows_removed": (
            original_rows - prompt_collection_rows_removed
            - empty_segment_rows_removed - len(frame)
        ),
        "exclude_prompt_collections": args.exclude_prompt_collections,
        "drop_empty_segments": args.drop_empty_segments,
        "seed": args.seed,
        "source_rows_disjoint_across_splits": True,
        "id_sets_may_overlap_across_splits": True,
        "test_receives_all_remaining_rows": True,
        "requested_validation_multi_overlap_id_sets": requested_overlap,
        "actual_validation_multi_overlap_id_sets": len(
            set(train_multi) & set(validation_multi)
        ),
    }
    for name, positions in split_positions.items():
        summary = split_summary(frame, positions, args.id_column)
        summary["outputs"] = write_split(
            frame, positions, name, args.output_dir, args.output_format
        )
        report[name] = summary
        split_ids[name] = set(frame.iloc[positions][args.id_column].astype(str))

    report["shared_id_sets"] = {
        "train_validation": len(split_ids["train"] & split_ids["validation"]),
        "train_test": len(split_ids["train"] & split_ids["test"]),
        "validation_test": len(split_ids["validation"] & split_ids["test"]),
        "all_three": len(
            split_ids["train"] & split_ids["validation"] & split_ids["test"]
        ),
    }
    report_path = args.output_dir / "split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
