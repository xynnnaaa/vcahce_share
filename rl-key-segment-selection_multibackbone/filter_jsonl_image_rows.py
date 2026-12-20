"""Filter JSONL rows that contain image placeholders.

Rows containing markers such as ``[图片]`` are removed because the image content
is unavailable to the model and API judge.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_PATTERNS = (
    r"\[图片\]",
    r"\[图像\]",
    r"\[截图\]",
    r"\[image\]",
    r"\[IMG\]",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Filtered JSONL")
    parser.add_argument(
        "--removed-output",
        type=Path,
        help="Optional JSONL containing removed rows with removal reason.",
    )
    parser.add_argument(
        "--patterns",
        default=",".join(DEFAULT_PATTERNS),
        help="Comma-separated regex patterns to remove (default: image placeholders).",
    )
    parser.add_argument(
        "--fields",
        default=(
            "prompt_a,prompt_b,response_a,response_b,prompt,response,"
            "segments_a,segments_b,segments"
        ),
        help="Comma-separated fields to inspect.",
    )
    return parser.parse_args()


def iter_text(value: Any):
    if value is None:
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from iter_text(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_text(item)


def match_row(row: dict[str, Any], fields: list[str], patterns: list[re.Pattern]):
    for field in fields:
        if field not in row:
            continue
        for text in iter_text(row.get(field)):
            for pattern in patterns:
                if pattern.search(text):
                    return field, pattern.pattern, text
    return None


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def main() -> None:
    args = parse_args()
    fields = [field.strip() for field in args.fields.split(",") if field.strip()]
    patterns = [
        re.compile(pattern.strip(), flags=re.IGNORECASE)
        for pattern in args.patterns.split(",")
        if pattern.strip()
    ]
    kept = []
    removed = []
    with args.input.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            hit = match_row(row, fields, patterns)
            if hit is None:
                kept.append(row)
            else:
                field, pattern, text = hit
                removed.append(
                    {
                        "line_number": line_number,
                        "matched_field": field,
                        "matched_pattern": pattern,
                        "matched_text": text,
                        "row": row,
                    }
                )

    write_jsonl(args.output, kept)
    if args.removed_output:
        write_jsonl(args.removed_output, removed)
    print(f"input_rows={len(kept) + len(removed)}")
    print(f"kept_rows={len(kept)}")
    print(f"removed_rows={len(removed)}")
    print(f"output={args.output}")
    if args.removed_output:
        print(f"removed_output={args.removed_output}")


if __name__ == "__main__":
    main()
