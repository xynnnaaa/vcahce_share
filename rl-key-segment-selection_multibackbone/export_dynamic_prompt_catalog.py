from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from data import DynamicPromptPairSampler, load_jsonl
from key_segment_utils import clean_rows


def sort_identifier(value: str) -> tuple[int, int | str]:
    text = str(value or "").strip()
    try:
        return 0, int(text)
    except ValueError:
        return 1, text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the deduplicated prompt catalog used by dynamic training sampling."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--filter-stopwords-on-load",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    rows = clean_rows(
        load_jsonl(args.input), remove_stopwords=args.filter_stopwords_on_load
    )
    sampler = DynamicPromptPairSampler(rows, seed=args.seed)
    id_counts = Counter(sample.id_set for sample in sampler.prompts.values())
    eligible = set(sampler.anchor_keys)

    catalog = []
    for key, sample in sampler.prompts.items():
        catalog.append(
            {
                "prompt_key": key,
                "pair_index": sample.pair_index,
                "id_set": sample.id_set,
                "prompt": sample.prompt,
                "response": sample.response,
                "segments": sample.segments,
                "llm_question_keyword_indices": sample.question_keyword_indices,
                "llm_question_keywords": sample.question_keywords,
                "eligible_as_anchor": key in eligible,
                "id_set_prompt_count": id_counts[sample.id_set],
                "positive_pool_size": len(sampler.positive_keys.get(key, [])),
                "negative_pool_size": len(sampler.negative_keys.get(key, [])),
                "anchor_exclusion_reason": (
                    "" if key in eligible else "no_positive_partner_after_filtering"
                ),
            }
        )

    catalog.sort(
        key=lambda row: (
            sort_identifier(row["id_set"]),
            sort_identifier(row["pair_index"]),
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in catalog:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"input_rows={len(rows)}")
    print(f"unique_prompts={len(catalog)}")
    print(f"eligible_anchors={sum(row['eligible_as_anchor'] for row in catalog)}")
    print(f"excluded_prompts={sum(not row['eligible_as_anchor'] for row in catalog)}")
    print(f"id_sets={len(id_counts)}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
