"""Compare two vCache audit files and retain retrieval regressions.

The selected cases are requests for which audit A retrieved an item from the
correct ID_Set while audit B retrieved an item from a different ID_Set.

Both classification_audit_*.json and wrong_candidate_audit.json are accepted.
For reliable alignment, classification audit files from runs over the same
dataset/order are preferred because they contain ``sample_index``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Save requests whose nearest-neighbour ID_Set is correct in the "
            "first audit and incorrect in the second audit."
        )
    )
    parser.add_argument("--first-audit", type=Path, required=True)
    parser.add_argument("--second-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--output-format",
        choices=("json", "jsonl"),
        default="json",
        help="Output format inferred independently of the filename (default: json).",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    with path.expanduser().open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _flatten_classification_groups(groups: Any) -> list[dict[str, Any]]:
    if not isinstance(groups, dict):
        return []
    rows: list[dict[str, Any]] = []
    for name in ("TP", "FP", "TN", "FN"):
        values = groups.get(name, [])
        if isinstance(values, list):
            rows.extend(row for row in values if isinstance(row, dict))
    return rows


def _extract_samples(document: Any) -> list[dict[str, Any]]:
    """Extract samples from all audit layouts currently produced by vCache."""
    if isinstance(document, list):
        return [row for row in document if isinstance(row, dict)]
    if not isinstance(document, dict):
        raise ValueError("Audit root must be a JSON object or array")

    # classification_audit_*.json: prefer overall_samples because it is not
    # affected by --reusable-only-metrics filtering.
    for key in ("overall_samples", "samples"):
        value = document.get(key)
        if isinstance(value, dict):
            rows = _flatten_classification_groups(value)
            if rows:
                return rows
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]

    # results_*.json stores an audit list directly.
    value = document.get("overall_hit_audit_samples")
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    value = document.get("hit_audit_samples")
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]

    raise ValueError(
        "Unsupported audit format: expected samples, overall_samples, "
        "overall_hit_audit_samples, or hit_audit_samples"
    )


def _first_present(row: dict[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return value
    return None


def _as_id(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    # Make JSON numbers 71 and 71.0 comparable with CSV strings "71".
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def _current_id(row: dict[str, Any]) -> str | None:
    return _as_id(_first_present(row, ("current_id_set", "label_id_set", "id_set")))


def _retrieved_id(row: dict[str, Any]) -> str | None:
    return _as_id(
        _first_present(
            row,
            (
                "retrieved_id_set",
                "candidate_id_set",
                "nearest_neighbor_id_set",
                "cached_id_set",
            ),
        )
    )


def _prompt(row: dict[str, Any]) -> str:
    value = _first_present(
        row,
        ("current_prompt", "query_prompt_full", "prompt", "query"),
    )
    return str(value or "").strip()


def _trace_value(row: dict[str, Any], *names: str) -> Any:
    """Read an audit field, falling back to the embedded decision trace."""
    value = _first_present(row, names)
    if value is not None:
        return value
    trace = row.get("decision_trace")
    if isinstance(trace, dict):
        return _first_present(trace, names)
    return None


def _is_correct_retrieval(row: dict[str, Any]) -> bool | None:
    current = _current_id(row)
    retrieved = _retrieved_id(row)
    if current is None or retrieved is None:
        return None
    return current == retrieved


def _indexed_samples(
    rows: list[dict[str, Any]], *, use_sample_index: bool
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Index by sample_index, falling back to prompt/id plus occurrence."""
    indexed: dict[tuple[Any, ...], dict[str, Any]] = {}
    occurrences: defaultdict[tuple[str, str | None], int] = defaultdict(int)
    for row in rows:
        sample_index = row.get("sample_index")
        if use_sample_index and sample_index is not None:
            key = ("sample_index", str(sample_index))
        else:
            base = (_prompt(row), _current_id(row))
            occurrence = occurrences[base]
            occurrences[base] += 1
            key = ("prompt_id_occurrence", base[0], base[1], occurrence)
        # Keep the first copy if a results file accidentally repeats a sample.
        indexed.setdefault(key, row)
    return indexed


def main() -> None:
    args = _parse_args()
    first_path = args.first_audit.expanduser().resolve()
    second_path = args.second_audit.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    first_rows = _extract_samples(_load_json(first_path))
    second_rows = _extract_samples(_load_json(second_path))
    # Use row positions only when both inputs expose them. This also permits a
    # classification audit to be compared with the bounded wrong-candidate
    # audit, which intentionally has no benchmark sample_index.
    use_sample_index = (
        any(row.get("sample_index") is not None for row in first_rows)
        and any(row.get("sample_index") is not None for row in second_rows)
    )
    first_by_key = _indexed_samples(first_rows, use_sample_index=use_sample_index)
    second_by_key = _indexed_samples(second_rows, use_sample_index=use_sample_index)

    shared_keys = first_by_key.keys() & second_by_key.keys()
    selected: list[dict[str, Any]] = []
    unknown_first = 0
    unknown_second = 0
    for key in sorted(shared_keys, key=str):
        first = first_by_key[key]
        second = second_by_key[key]
        first_correct = _is_correct_retrieval(first)
        second_correct = _is_correct_retrieval(second)
        if first_correct is None:
            unknown_first += 1
            continue
        if second_correct is None:
            unknown_second += 1
            continue
        if first_correct and not second_correct:
            selected.append(
                {
                    "match_key": list(key),
                    "sample_index": first.get("sample_index", second.get("sample_index")),
                    "current_id_set": _current_id(first),
                    "current_prompt": _prompt(first) or _prompt(second),
                    "first_retrieved_id_set": _retrieved_id(first),
                    "second_retrieved_id_set": _retrieved_id(second),
                    "first_query_selected_keywords": _trace_value(
                        first, "query_selected_keywords"
                    ),
                    "first_query_selected_text": _trace_value(
                        first, "query_selected_text"
                    ),
                    "first_retrieved_selected_keywords": _trace_value(
                        first,
                        "cached_selected_keywords",
                        "wrong_cached_selected_keywords",
                    ),
                    "first_retrieved_selected_text": _trace_value(
                        first, "cached_selected_text"
                    ),
                    "first_correct_cached_selected_keywords": _trace_value(
                        first, "correct_cached_selected_keywords"
                    ),
                    "first_correct_cached_selected_text": _trace_value(
                        first, "correct_cached_selected_text"
                    ),
                    "second_query_selected_keywords": _trace_value(
                        second, "query_selected_keywords"
                    ),
                    "second_query_selected_text": _trace_value(
                        second, "query_selected_text"
                    ),
                    "second_retrieved_selected_keywords": _trace_value(
                        second,
                        "cached_selected_keywords",
                        "wrong_cached_selected_keywords",
                    ),
                    "second_retrieved_selected_text": _trace_value(
                        second, "cached_selected_text"
                    ),
                    "second_correct_cached_selected_keywords": _trace_value(
                        second, "correct_cached_selected_keywords"
                    ),
                    "second_correct_cached_selected_text": _trace_value(
                        second, "correct_cached_selected_text"
                    ),
                    "first_audit_sample": first,
                    "second_audit_sample": second,
                }
            )

    summary = {
        "first_audit": str(first_path),
        "second_audit": str(second_path),
        "first_sample_count": len(first_rows),
        "second_sample_count": len(second_rows),
        "matched_request_count": len(shared_keys),
        "matching_strategy": (
            "sample_index" if use_sample_index else "prompt_id_occurrence"
        ),
        "first_retrieval_status_unknown": unknown_first,
        "second_retrieval_status_unknown": unknown_second,
        "first_correct_second_incorrect_count": len(selected),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.output_format == "jsonl":
        with output_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "summary", **summary}, ensure_ascii=False) + "\n")
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "samples": selected}, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"output = {output_path}")


if __name__ == "__main__":
    main()
