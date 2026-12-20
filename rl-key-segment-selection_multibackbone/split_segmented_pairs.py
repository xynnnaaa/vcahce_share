"""Split segmented rows into disjoint row sets and create labeled selector pairs.

Supports random negatives and embedding-retrieved hard negatives. Mining is
performed independently inside each split to prevent row-level data leakage.
The same ID_Set may occur in train, validation, and test, but an original row
is assigned to exactly one split.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def _segments_value(value, *, location):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid segments JSON at {location}") from exc
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"segments must be a list at {location}")
    return [str(item) for item in value if str(item).strip()]


def read_rows(path, segments_column, id_column, text_column, encoding):
    groups = defaultdict(list)
    input_path = Path(path)
    if input_path.suffix.lower() in {".parquet", ".pq"}:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Parquet input requires pandas and pyarrow: pip install pandas pyarrow"
            ) from exc
        frame = pd.read_parquet(input_path)
        required = {segments_column, id_column, text_column}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Parquet missing required columns: {sorted(missing)}")
        records = frame.to_dict(orient="records")
        source_offset = 0
        source_kind = "Parquet row"
    else:
        with input_path.open("r", encoding=encoding, newline="") as src:
            records = list(csv.DictReader(src))
        source_offset = 2
        source_kind = "CSV row"

    for row_number, row in enumerate(records):
            id_value = row.get(id_column)
            if id_value is None or str(id_value).strip().casefold() in {"", "nan", "none"}:
                continue
            location_number = row_number + source_offset
            segments = _segments_value(
                row.get(segments_column, []),
                location=f"{source_kind} {location_number}",
            )
            if not segments:
                continue
            item = {
                "segments": segments,
                "text": str(row.get(text_column, "") or "").strip(),
                "pair_index": row.get("pair_index", row_number),
                "id_set": str(id_value),
                "source_row_number": row_number,
            }
            if item["segments"]:
                groups[item["id_set"]].append(item)
    return groups


def deduplicate_rows(rows):
    """Keep the first occurrence of each case/whitespace-normalized prompt."""
    seen = set()
    result = []
    for row in rows:
        key = re.sub(r"\s+", " ", row["text"]).strip().casefold()
        if not key:
            key = "\x1f".join(row["segments"]).casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


def _mining_text(row, source):
    # With a no-prefix segmented CSV this cannot reintroduce section prefixes.
    return " ".join(row["segments"]) if source == "segments" else (row["text"] or " ".join(row["segments"]))


def mine_hard_negative_pools(
    rows, *, model_name, device, batch_size, search_batch_size,
    pool_size, min_similarity, max_length, text_source,
):
    """Return row-index -> [(cross-ID candidate-index, cosine), ...]."""
    import torch
    from tqdm import tqdm
    from model import FrozenSegmentEncoder

    target_device = torch.device(device)
    encoder = FrozenSegmentEncoder(model_name, max_length=max_length).to(target_device)
    texts = [_mining_text(row, text_source) for row in rows]
    encoded = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding rows for hard negatives"):
        encoded.append(encoder.encode_flat(texts[start:start + batch_size], target_device).cpu())
    embeddings = torch.cat(encoded, dim=0)
    corpus = embeddings.to(target_device)

    id_to_code = {value: index for index, value in enumerate(dict.fromkeys(row["id_set"] for row in rows))}
    id_codes = torch.tensor([id_to_code[row["id_set"]] for row in rows], device=target_device)
    pools = {}
    # Retrieve more rows than the requested pool because the nearest rows can
    # all belong to one large ID_Set. The final pool keeps only the best row
    # from each distinct target ID_Set.
    scan_k = min(max(1, pool_size * 10), max(1, len(rows) - 1))
    for start in tqdm(range(0, len(rows), search_batch_size), desc="Mining cross-ID hard negatives"):
        end = min(start + search_batch_size, len(rows))
        scores = corpus[start:end] @ corpus.T
        scores.masked_fill_(id_codes[start:end, None].eq(id_codes[None, :]), float("-inf"))
        values, indices = scores.topk(scan_k, dim=1)
        for offset in range(end - start):
            candidates = []
            seen_target_ids = set()
            for score, candidate_index in zip(values[offset].tolist(), indices[offset].tolist()):
                if score < min_similarity:
                    break
                target_id = rows[candidate_index]["id_set"]
                if target_id in seen_target_ids:
                    continue
                seen_target_ids.add(target_id)
                candidates.append((candidate_index, float(score)))
                if len(candidates) >= pool_size:
                    break
            pools[start + offset] = candidates
    del encoder, corpus
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return pools


def _negative_pair(source, target, similarity=None, sampling="random", id_scope=None):
    pair = {
        "segments_a": source["segments"], "segments_b": target["segments"], "correct": 0,
        "prompt_a": source["text"], "prompt_b": target["text"],
        "id_a": source["id_set"], "id_b": target["id_set"],
        "pair_index_a": source["pair_index"], "pair_index_b": target["pair_index"],
        "negative_sampling": sampling,
    }
    if id_scope is not None:
        pair["negative_id_scope"] = id_scope
    if similarity is not None:
        pair["mining_similarity"] = similarity
    return pair


def make_pairs(
    groups, negative_per_positive, max_pairs, rng, *, negative_sampling="random",
    hard_negative_pools=None, hard_negative_fallback="random",
    max_positive_pairs_per_idset=100, negative_anchor_sampling="balanced",
    negative_id_scope="overlap", independent_negative_per_positive=1.0,
):
    rows = [item for group in groups.values() for item in group]
    row_lookup = {(x["id_set"], str(x["pair_index"])): i for i, x in enumerate(rows)}
    positives = []
    for id_set, group in groups.items():
        total_combinations = len(group) * (len(group) - 1) // 2
        if max_positive_pairs_per_idset > 0 and total_combinations > max_positive_pairs_per_idset:
            # Sample pair indices directly, avoiding materializing O(n^2)
            # combinations for a very large ID_Set.
            sampled_indices = set()
            while len(sampled_indices) < max_positive_pairs_per_idset:
                left_index, right_index = sorted(rng.sample(range(len(group)), 2))
                sampled_indices.add((left_index, right_index))
            candidate_pairs = ((group[i], group[j]) for i, j in sampled_indices)
        else:
            candidate_pairs = combinations(group, 2)
        for left, right in candidate_pairs:
            positives.append({
                "segments_a": left["segments"], "segments_b": right["segments"], "correct": 1,
                "prompt_a": left["text"], "prompt_b": right["text"],
                "id_a": id_set, "id_b": id_set,
                "pair_index_a": left["pair_index"], "pair_index_b": right["pair_index"],
            })

    negatives = []
    hard_count = fallback_count = 0
    hard_pool_cursors = defaultdict(int)
    target_id_usage = defaultdict(int)
    source_id_usage = defaultdict(int)
    positive_id_sets = {pair["id_a"] for pair in positives}
    nonpositive_id_sets = set(groups) - positive_id_sets
    source_ids_by_scope = {
        "overlap": list(positive_id_sets),
        "positive": list(positive_id_sets),
        "independent": list(nonpositive_id_sets),
        "all": list(groups),
    }
    for values in source_ids_by_scope.values():
        rng.shuffle(values)
    row_positions = defaultdict(int)
    def paired_slots(scope, rate):
        """Create approximately ``rate`` negative slots per positive pair.

        Integer rates retain the old exact behavior. A fractional remainder
        samples that fraction of positives once, which permits balanced mixed
        recipes such as 0.5 overlap + 0.5 independent per positive.
        """
        rate = float(rate)
        whole = int(rate)
        fraction = rate - whole
        slots = [
            (scope, positive)
            for positive in positives
            for _ in range(whole)
        ]
        fractional_count = int(round(len(positives) * fraction))
        if fractional_count > 0:
            slots.extend(
                (scope, positive)
                for positive in rng.sample(positives, min(fractional_count, len(positives)))
            )
        return slots

    total_negative_slots = int(round(len(positives) * float(negative_per_positive)))
    if negative_id_scope == "mixed":
        # Every positive pair gets its own overlap negative(s), preserving the
        # original supervised relationship. Independent negatives are extra;
        # they do not replace any of the paired overlap negatives.
        slot_specs = paired_slots("overlap", negative_per_positive)
        independent_count = int(round(
            len(positives) * float(independent_negative_per_positive)
        ))
        slot_specs.extend(("independent", None) for _ in range(independent_count))
        rng.shuffle(slot_specs)
    elif negative_id_scope in {"overlap", "positive"}:
        # Keep a direct positive -> negative correspondence in these modes too.
        slot_specs = paired_slots(negative_id_scope, negative_per_positive)
        rng.shuffle(slot_specs)
    else:
        slot_specs = [(negative_id_scope, None)] * total_negative_slots
    requested_scope_counts = Counter(scope for scope, _ in slot_specs)
    generated_scope_counts = Counter()
    skipped_no_source = 0
    for slot, (slot_scope, paired_positive) in enumerate(slot_specs):
        eligible_id_sets = source_ids_by_scope[slot_scope]
        if not eligible_id_sets:
            skipped_no_source += 1
            continue
        if paired_positive is not None:
            anchor_pair_index = rng.choice([
                paired_positive["pair_index_a"], paired_positive["pair_index_b"]
            ])
            source_index = row_lookup[(paired_positive["id_a"], str(anchor_pair_index))]
            source = rows[source_index]
        elif negative_anchor_sampling == "balanced":
            source_id = eligible_id_sets[slot % len(eligible_id_sets)]
            source_group = groups[source_id]
            source = source_group[row_positions[source_id] % len(source_group)]
            row_positions[source_id] += 1
            source_index = row_lookup[(source_id, str(source["pair_index"]))]
        else:
            positive = positives[slot // negative_per_positive]
            anchor_pair_index = rng.choice([positive["pair_index_a"], positive["pair_index_b"]])
            source_index = row_lookup[(positive["id_a"], str(anchor_pair_index))]
            source = rows[source_index]
        source_id_usage[source["id_set"]] += 1
        used = set()
        if negative_sampling == "hard":
            pool = (hard_negative_pools or {}).get(source_index, [])
            cursor = hard_pool_cursors[source_index]
            ordered_pool = pool[cursor:] + pool[:cursor]
            # Every candidate already passes the similarity threshold. Prefer
            # under-used target ID_Sets, using cosine as the tie-breaker.
            ordered_pool.sort(
                key=lambda item: (target_id_usage[rows[item[0]]["id_set"]], -item[1])
            )
            for target_index, similarity in ordered_pool:
                target = rows[target_index]
                if slot_scope == "positive" and target["id_set"] not in positive_id_sets:
                    continue
                if slot_scope == "independent" and target["id_set"] in positive_id_sets:
                    continue
                target_key = (target["id_set"], str(target["pair_index"]))
                if target_key in used:
                    continue
                negatives.append(_negative_pair(source, target, similarity, "hard", slot_scope))
                used.add(target_key)
                target_id_usage[target["id_set"]] += 1
                generated_scope_counts[slot_scope] += 1
                hard_count += 1
                # Each loop iteration represents one negative slot.
                if len(used) >= 1:
                    break
            if pool:
                hard_pool_cursors[source_index] = (cursor + len(used)) % len(pool)

        missing = 1 - len(used)
        if missing > 0 and (negative_sampling == "random" or hard_negative_fallback == "random"):
            candidates = [
                x for x in rows
                if x["id_set"] != source["id_set"]
                and (slot_scope != "positive" or x["id_set"] in positive_id_sets)
                and (slot_scope != "independent" or x["id_set"] not in positive_id_sets)
                and (x["id_set"], str(x["pair_index"])) not in used
            ]
            rng.shuffle(candidates)
            candidates.sort(key=lambda item: target_id_usage[item["id_set"]])
            for target in candidates[:missing]:
                label = "random_fallback" if negative_sampling == "hard" else "random"
                negatives.append(_negative_pair(source, target, None, label, slot_scope))
                target_id_usage[target["id_set"]] += 1
                generated_scope_counts[slot_scope] += 1
                fallback_count += int(negative_sampling == "hard")

    all_pairs = positives + negatives
    rng.shuffle(all_pairs)
    if max_pairs > 0:
        all_pairs = all_pairs[:max_pairs]
    return all_pairs, {
        "positive_pairs": len(positives), "negative_pairs": len(negatives),
        "hard_negative_pairs": hard_count, "random_fallback_pairs": fallback_count,
        "negative_anchor_unique_id_sets": len(source_id_usage),
        "negative_target_unique_id_sets": len(target_id_usage),
        "max_negative_anchor_count_per_id_set": max(source_id_usage.values(), default=0),
        "positive_id_sets": len(positive_id_sets),
        "nonpositive_id_sets": len(nonpositive_id_sets),
        "negative_id_scope": negative_id_scope,
        "independent_negative_per_positive": (
            independent_negative_per_positive if negative_id_scope == "mixed" else 0
        ),
        "requested_overlap_negative_pairs": requested_scope_counts["overlap"],
        "requested_independent_negative_pairs": requested_scope_counts["independent"],
        "generated_overlap_negative_pairs": generated_scope_counts["overlap"],
        "generated_independent_negative_pairs": generated_scope_counts["independent"],
        "skipped_negative_slots_no_source": skipped_no_source,
    }


def write_jsonl(path, pairs):
    with path.open("w", encoding="utf-8") as dst:
        for pair in pairs:
            dst.write(json.dumps(pair, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(
        description=(
            "Split segmented CSV/Parquet rows and create selector pairs. "
            "ID_Set values may be shared across splits, but rows are disjoint."
        )
    )
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--segments-column", default="segments")
    p.add_argument("--id-column", default="ID_Set")
    p.add_argument("--text-column", default="prompt")
    p.add_argument("--train-ratio", type=float, default=.8)
    p.add_argument("--validation-ratio", type=float, default=.1)
    p.add_argument("--test-ratio", type=float, default=.1)
    p.add_argument(
        "--train-count", type=int,
        help=(
            "Fixed number of eligible source rows assigned to training. When "
            "used with --validation-count, all remaining rows become test data."
        ),
    )
    p.add_argument(
        "--validation-count", type=int,
        help="Fixed validation row count; the test split receives every remaining row.",
    )
    p.add_argument(
        "--deduplicate-prompts", action="store_true",
        help=(
            "Remove duplicate prompts using case-insensitive, whitespace-normalized "
            "text before splitting, preventing identical text across splits."
        ),
    )
    p.add_argument(
        "--negative-per-positive", type=float, default=1.0,
        help=(
            "Overlap/ordinary negatives per positive. Fractions are supported; "
            "for example 0.5 creates about one such negative per two positives "
            "(default: 1.0)."
        ),
    )
    p.add_argument(
        "--max-positive-pairs-per-idset", type=int, default=100,
        help="Cap positive combinations contributed by one ID_Set; 0 keeps all (default: 100).",
    )
    p.add_argument(
        "--negative-anchor-sampling", choices=["balanced", "positive"], default="balanced",
        help="Balance negative anchors across eligible ID_Sets (default: balanced).",
    )
    p.add_argument(
        "--negative-id-scope", choices=["mixed", "overlap", "positive", "all"], default="overlap",
        help=(
            "'mixed' combines overlap and fully independent negatives; 'overlap' anchors every "
            "negative with an ID_Set that has positives (default); 'positive' requires both sides "
            "to have positives; 'all' permits any ID_Set on both sides."
        ),
    )
    p.add_argument(
        "--independent-negative-per-positive", type=float, default=1.0,
        help=(
            "In mixed mode, add this many fully independent negatives per positive, on top of "
            "the paired overlap negatives controlled by --negative-per-positive. Fractions are "
            "supported; for example 0.5 adds about one independent negative per two positives "
            "(default: 1.0)."
        ),
    )
    p.add_argument("--max-pairs-per-split", type=int, default=0)
    p.add_argument("--negative-sampling", choices=["random", "hard"], default="random")
    p.add_argument("--hard-negative-embedding-model")
    p.add_argument("--hard-negative-device", default="cuda")
    p.add_argument("--hard-negative-min-similarity", type=float, default=0.65)
    p.add_argument("--hard-negative-pool-size", type=int, default=50)
    p.add_argument("--hard-negative-fallback", choices=["random", "skip"], default="random")
    p.add_argument(
        "--hard-negative-splits", choices=["train", "all"], default="train",
        help="Mine hard negatives only for training (default), or for every split.",
    )
    p.add_argument("--hard-negative-text-source", choices=["segments", "prompt"], default="segments")
    p.add_argument("--hard-negative-batch-size", type=int, default=64)
    p.add_argument("--hard-negative-search-batch-size", type=int, default=256)
    p.add_argument("--hard-negative-max-length", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoding", default="utf-8-sig")
    a = p.parse_args()
    count_mode = a.train_count is not None or a.validation_count is not None
    if count_mode:
        if a.train_count is None or a.validation_count is None:
            p.error("fixed-count mode requires both --train-count and --validation-count")
        if a.train_count < 0 or a.validation_count < 0:
            p.error("--train-count and --validation-count must be >= 0")
    elif abs(a.train_ratio + a.validation_ratio + a.test_ratio - 1) > 1e-6:
        p.error("ratios must sum to 1")
    if a.negative_per_positive < 0:
        p.error("--negative-per-positive must be >= 0")
    if a.max_positive_pairs_per_idset < 0:
        p.error("--max-positive-pairs-per-idset must be >= 0")
    if a.independent_negative_per_positive < 0:
        p.error("--independent-negative-per-positive must be >= 0")
    if a.negative_id_scope == "mixed" and a.negative_anchor_sampling != "balanced":
        p.error("--negative-id-scope mixed requires --negative-anchor-sampling balanced")
    if a.negative_sampling == "hard" and not a.hard_negative_embedding_model:
        p.error("--negative-sampling hard requires --hard-negative-embedding-model")
    if not -1.0 <= a.hard_negative_min_similarity <= 1.0:
        p.error("--hard-negative-min-similarity must be in [-1, 1]")
    if a.hard_negative_pool_size < 1:
        p.error("--hard-negative-pool-size must be >= 1")

    rng = random.Random(a.seed)
    groups = read_rows(a.input, a.segments_column, a.id_column, a.text_column, a.encoding)
    all_rows = [item for group in groups.values() for item in group]
    rows_before_deduplication = len(all_rows)
    if a.deduplicate_prompts:
        all_rows = deduplicate_rows(all_rows)
        # Rebuild groups because duplicate removal may change per-ID_Set sizes.
        groups = defaultdict(list)
        for item in all_rows:
            groups[item["id_set"]].append(item)
    rng.shuffle(all_rows)
    if count_mode:
        if a.train_count + a.validation_count > len(all_rows):
            p.error(
                "fixed train+validation counts exceed eligible rows: "
                f"{a.train_count}+{a.validation_count}>{len(all_rows)}"
            )
        n_train = a.train_count
        n_val = a.validation_count
    else:
        n_train = int(len(all_rows) * a.train_ratio)
        n_val = int(len(all_rows) * a.validation_ratio)
    split_rows_by_name = {
        "train": all_rows[:n_train],
        "validation": all_rows[n_train:n_train + n_val],
        "test": all_rows[n_train + n_val:],
    }
    # A source CSV row must never occur in more than one split.
    seen_source_rows = set()
    for name, split_rows in split_rows_by_name.items():
        source_rows = {item["source_row_number"] for item in split_rows}
        overlap = seen_source_rows.intersection(source_rows)
        if overlap:
            raise RuntimeError(
                f"Original rows leaked across splits ({name}): {sorted(overlap)[:5]}"
            )
        seen_source_rows.update(source_rows)
    if len(seen_source_rows) != len(all_rows):
        raise RuntimeError("Not every eligible source row was assigned exactly once")

    split_id_sets = {
        name: {item["id_set"] for item in split_rows}
        for name, split_rows in split_rows_by_name.items()
    }
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "id_sets": len(groups), "rows": len(all_rows), "seed": a.seed,
        "split_mode": "fixed_counts" if count_mode else "ratios",
        "requested_train_count": a.train_count,
        "requested_validation_count": a.validation_count,
        "test_receives_all_remaining_rows": bool(count_mode),
        "deduplicate_prompts": a.deduplicate_prompts,
        "rows_before_deduplication": rows_before_deduplication,
        "duplicate_rows_removed": rows_before_deduplication - len(all_rows),
        "split_unit": "source_row", "id_sets_may_overlap_across_splits": True,
        "source_rows_disjoint_across_splits": True,
        "shared_id_sets": {
            "train_validation": len(split_id_sets["train"] & split_id_sets["validation"]),
            "train_test": len(split_id_sets["train"] & split_id_sets["test"]),
            "validation_test": len(split_id_sets["validation"] & split_id_sets["test"]),
            "all_three": len(
                split_id_sets["train"]
                & split_id_sets["validation"]
                & split_id_sets["test"]
            ),
        },
        "negative_sampling": a.negative_sampling,
        "hard_negative_min_similarity": a.hard_negative_min_similarity if a.negative_sampling == "hard" else None,
        "hard_negative_text_source": a.hard_negative_text_source if a.negative_sampling == "hard" else None,
        "hard_negative_fallback": a.hard_negative_fallback if a.negative_sampling == "hard" else None,
        "hard_negative_splits": a.hard_negative_splits if a.negative_sampling == "hard" else None,
        "max_positive_pairs_per_idset": a.max_positive_pairs_per_idset,
        "negative_anchor_sampling": a.negative_anchor_sampling,
        "negative_id_scope": a.negative_id_scope,
        "independent_negative_per_positive": (
            a.independent_negative_per_positive if a.negative_id_scope == "mixed" else 0
        ),
    }
    for name, split_rows in split_rows_by_name.items():
        split_groups = defaultdict(list)
        for item in split_rows:
            split_groups[item["id_set"]].append(item)
        split_ids = set(split_groups)
        pools = None
        use_hard_negatives = (
            a.negative_sampling == "hard"
            and (name == "train" or a.hard_negative_splits == "all")
        )
        if use_hard_negatives and a.negative_per_positive > 0 and len(split_rows) > 1:
            print(f"[{name}] mining hard negatives from {len(split_rows)} rows / {len(split_ids)} ID_Sets")
            pools = mine_hard_negative_pools(
                split_rows, model_name=a.hard_negative_embedding_model,
                device=a.hard_negative_device, batch_size=a.hard_negative_batch_size,
                search_batch_size=a.hard_negative_search_batch_size,
                pool_size=a.hard_negative_pool_size,
                min_similarity=a.hard_negative_min_similarity,
                max_length=a.hard_negative_max_length,
                text_source=a.hard_negative_text_source,
            )
        pairs, pair_stats = make_pairs(
            split_groups, a.negative_per_positive, a.max_pairs_per_split, rng,
            negative_sampling="hard" if use_hard_negatives else "random", hard_negative_pools=pools,
            hard_negative_fallback=a.hard_negative_fallback,
            max_positive_pairs_per_idset=a.max_positive_pairs_per_idset,
            negative_anchor_sampling=a.negative_anchor_sampling,
            negative_id_scope=a.negative_id_scope,
            independent_negative_per_positive=a.independent_negative_per_positive,
        )
        write_jsonl(out / f"{name}.jsonl", pairs)
        report[name] = {
            "id_sets": len(split_ids), "rows": len(split_rows), "pairs": len(pairs),
            "negative_sampling": "hard" if use_hard_negatives else "random", **pair_stats,
        }
    (out / "split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
