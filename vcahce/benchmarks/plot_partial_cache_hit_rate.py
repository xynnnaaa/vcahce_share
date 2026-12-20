#!/usr/bin/env python3
"""Plot cumulative cache hit rate from partial benchmark result JSON files.

Example:
  python benchmarks/plot_partial_cache_hit_rate.py \
    --input results_2026-05-26_16-11.json \
    --out partial_cache_hit_rate.png
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Sequence, Tuple


def _recover_cache_hits_from_broken_json(path: str) -> List[int]:
    with open(path, "r", encoding="utf-8") as result_file:
        text = result_file.read()

    match = re.search(r'"cache_hit_list"\s*:\s*\[', text)
    if match is None:
        raise ValueError(f"{path}: cannot find field 'cache_hit_list'")

    decoder = json.JSONDecoder()
    position = match.end()
    cache_hits: List[int] = []
    while position < len(text):
        while position < len(text) and text[position] in " \t\r\n,":
            position += 1
        if position >= len(text) or text[position] == "]":
            break
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break
        cache_hits.append(int(bool(value)))

    if not cache_hits:
        raise ValueError(f"{path}: could not recover values from 'cache_hit_list'")
    print(
        f"[WARNING] {path}: JSON is incomplete; "
        f"recovered {len(cache_hits)} cache-hit entries from the valid prefix."
    )
    return cache_hits


def _load_cache_hits(path: str) -> List[int]:
    try:
        with open(path, "r", encoding="utf-8") as result_file:
            data = json.load(result_file)
    except json.JSONDecodeError:
        return _recover_cache_hits_from_broken_json(path)

    cache_hits = data.get("cache_hit_list")
    if not isinstance(cache_hits, list):
        raise ValueError(f"{path}: missing list field 'cache_hit_list'")

    return [int(bool(value)) for value in cache_hits]


def _cumulative_hit_rate(
    cache_hits: Sequence[int], sample_every: int
) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    total_hits = 0
    for sample_count, is_hit in enumerate(cache_hits, start=1):
        total_hits += int(is_hit)
        if sample_count % sample_every == 0 or sample_count == len(cache_hits):
            xs.append(sample_count)
            ys.append(total_hits / sample_count * 100.0)
    return xs, ys


def _default_label(path: str) -> str:
    return Path(path).parent.name or Path(path).stem


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot cumulative cache hit rate versus processed samples."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Path to a benchmark results_*.json file. Repeat to compare curves.",
    )
    parser.add_argument(
        "--label",
        action="append",
        help="Legend label matching each --input. Defaults to the parent directory name.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output image path, for example partial_cache_hit_rate.png.",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=100,
        help="Plot one point every N samples to keep large plots responsive. Default: 100.",
    )
    parser.add_argument(
        "--title",
        default="Cumulative Cache Hit Rate",
        help="Plot title.",
    )
    args = parser.parse_args()

    if args.sample_every < 1:
        parser.error("--sample-every must be at least 1")
    if args.label and len(args.label) != len(args.input):
        parser.error("Provide either no --label values or exactly one per --input")

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib is required. Install it with: pip install matplotlib") from e

    labels = args.label or [_default_label(path) for path in args.input]
    plt.figure(figsize=(12, 6))

    for path, label in zip(args.input, labels):
        cache_hits = _load_cache_hits(path)
        if not cache_hits:
            raise ValueError(f"{path}: 'cache_hit_list' is empty")
        xs, ys = _cumulative_hit_rate(cache_hits, args.sample_every)
        plt.plot(
            xs,
            ys,
            linewidth=2.0,
            label=f"{label} (samples={len(cache_hits)}, final={ys[-1]:.2f}%)",
        )

    plt.title(args.title)
    plt.xlabel("Processed Samples")
    plt.ylabel("Cumulative Cache Hit Rate (%)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[OK] Wrote plot to {out_path}")


if __name__ == "__main__":
    main()
